"""noise_skills demo videos: policy alone | noise skill | fixed residual, re-run with the camera on.

    python -m experiments.multimodal_policies.noise_skills.video --name flow_s0_k2 --out runs/multimodal_policies/noise_skills/skills/videos

One video per row and direction, the first two test episodes of each (not selected). Labels state this run's outcome.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.multimodal_policies.avoiding.policy import Policy
from experiments.multimodal_policies.avoiding.sim import Pool
from experiments.multimodal_policies.avoiding.video import COL, FONT, FPS, HEAD, IMG, MAPH, TOP, top_view
from experiments.multimodal_policies.noise_skills.collect import SK, commands, ep, good
from experiments.multimodal_policies.noise_skills.rollout import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="runs/multimodal_policies/noise_skills/skills/data")
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--out", default="runs/multimodal_policies/noise_skills/skills/videos")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--workers", type=int, default=4, help="a worker with the camera on needs 0.5 GB of memory")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    J, z, seed = json.load(open(Path(a.data) / f"{a.name}.json")), np.load(Path(a.data) / f"{a.name}.npz"), int(a.name.split("_s")[1][0])
    pick = {k: [m["stream"] for m in J["arms"]["alone"] if (m["L"], m["S"]) == k][: a.n] for k in SK}
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers, img=IMG)
    cmd, _ = commands(pool, pol, sorted({s for v in pick.values() for s in v}), 999, "row")
    eps, key = [], []
    for k, streams in pick.items():
        for s in streams:
            c = next((c for c in cmd[k[0]] if c["stream"] == s and c["S"] == k[1]), None)
            if c is None:
                continue
            e = np.random.default_rng([seed, s, k[0], 11]).standard_normal(32)
            j = f"{k[0]}|{k[1]}"
            for kind, q in (("alone", ep(c, "alone")), ("noise", ep(c, "skill", z=z[f"mu_{j}"] + z[f"sd_{j}"] * e)), ("resid", ep(c, "res_hold", dx=c["S"] * J["settings"][f"res_hold|{j}"] / 100))):
                eps.append(q)
                key.append((k, s, kind, c))
    R = run(pool, pol, eps, render=True)
    pool.close()
    big, mid = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 15)
    for k in SK:
        G = {}
        for r, (kk, s, kind, c) in zip(R, key):
            if kk == k:
                G.setdefault(s, {})[kind] = (r, c)
        if not G:
            continue
        W, H = 3 * IMG + 40, TOP + len(G) * (HEAD + IMG + MAPH + 8) + 6
        W, H = W + W % 2, H + H % 2
        d0 = J["settings"][f"res_hold|{k[0]}|{k[1]}"]
        lab = dict(alone="原本的 policy（不 steer）", noise="noise skill（從存好的分布抽一組）", resid=f"固定 residual（每步 {d0:g} cm）")
        last, name = max(len(r["img"]) for g in G.values() for r, _ in g.values()), f"{a.name}_row{k[0] + 1}_{'down' if k[1] > 0 else 'up'}"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        F = []
        for step in list(range(last)) + [last - 1] * (2 * FPS):
            im = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(im)
            d.text((10, 9), f"指令：第 {k[0] + 1} 排往{'下' if k[1] > 0 else '上'}移一格（綠色）   剛通過上一排就開始   第 {step} 步", fill="black", font=big)
            for i, (s, g) in enumerate(G.items()):
                y = TOP + i * (HEAD + IMG + MAPH + 8)
                for j, kind in enumerate(("alone", "noise", "resid")):
                    r, c = g[kind]
                    x, ok = 10 + j * (IMG + 10), good(r, c)
                    res = "走它自己的路線" if kind == "alone" else "撞到障礙物" if r["collided"] else "走了指定缺口並到達終點" if ok else "到達終點，但不是指定缺口" if r["success"] else "沒到終點"
                    d.text((x, y + 3), lab[kind], fill=COL[kind], font=mid)
                    d.text((x, y + 24), f"回合 {s}：{res}", fill="#067a60" if (ok or kind == "alone") else "#b03030", font=mid)
                    t = min(step, len(r["img"]) - 1)
                    im.paste(Image.frombytes("RGB", (IMG, IMG), r["img"][t]), (x, y + HEAD))
                    im.paste(top_view(r, t + 1, c, kind), (x, y + HEAD + IMG + 2))
            ff.stdin.write(im.tobytes())
            F.append(im)
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
        q = [x.resize((W * 2 // 3, H * 2 // 3), Image.LANCZOS).quantize(96) for x in F[::2]]
        q[0].save(out / f"{name}.gif", save_all=True, append_images=q[1:], duration=2000 // FPS, loop=0)
        F[last - 1].save(out / f"{name}_frame.png")
        print(f"[noise_skills] {name}: " + "; ".join(f"{s}: " + ", ".join(f"{kind} {'ok' if good(*g[kind]) else 'collided' if g[kind][0]['collided'] else 'no'}" for kind in ("noise", "resid")) for s, g in G.items()), flush=True)
    print("===== VIDEOS DONE", flush=True)


if __name__ == "__main__":
    main()
