"""unreliable_commander demo videos: policy alone | Astra -> noise | Astra -> residual, re-run with the camera on and the values Astra chose in the test.

    python -m experiments.multimodal_policies.unreliable_commander.video --name flow_s0_k2

One video per row and level (exact, shift8), the first two test episodes of each row (not selected). Labels state this run's outcome.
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
from experiments.multimodal_policies.noise_skills.collect import commands, ep, good
from experiments.multimodal_policies.noise_skills.rollout import run
from experiments.multimodal_policies.unreliable_commander.card import NEW, steer

ZH = dict(exact="資訊正確", shift8="資訊錯誤：整個場景偏 8 cm")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="runs/multimodal_policies/unreliable_commander")
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--workers", type=int, default=4, help="a worker with the camera on needs 0.5 GB of memory")
    a = p.parse_args()
    out = Path(a.root) / "videos"
    out.mkdir(parents=True, exist_ok=True)
    J, w = json.load(open(Path(a.root) / "data" / f"{a.name}.json")), np.array(json.load(open(Path(a.root) / "card" / f"{a.name}.json"))["w"])
    M = {(m["arm"], m["level"], m["L"], m["stream"]): m for m in J["rows"]}
    pick = {L: [m["stream"] for m in J["rows"] if m["arm"] == "plain" and m["L"] == L][: a.n] for L in range(3)}
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers, img=IMG)
    cmd, _ = commands(pool, pol, sorted({s for v in pick.values() for s in v}), 999, "row")
    eps, key = [], []
    for L, streams in pick.items():
        for s in streams:
            c = dict(next(c for c in cmd[L] if c["stream"] == s), later=NEW + s)
            for lv in ZH:
                for kind, ch in (("alone", None), ("noise", "alpha"), ("resid", "dx")):
                    m = M[("astra_noise" if ch == "alpha" else "astra_resid", lv, L, s)] if ch else None
                    eps.append(steer(c, ch, m["v"], m["dur"], w) if m and m["v"] else ep(c, "alone"))
                    key.append((L, lv, s, kind, c, m))
    R = run(pool, pol, eps, render=True)
    pool.close()
    big, mid = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 15)
    for L in range(3):
        for lv in ZH:
            G = {}
            for r, (l, v, s, kind, c, m) in zip(R, key):
                if (l, v) == (L, lv):
                    G.setdefault(s, {})[kind] = (r, c, m)
            W, H = 3 * IMG + 40, TOP + len(G) * (HEAD + IMG + MAPH + 8) + 6
            W, H = W + W % 2, H + H % 2
            last, name = max(len(r["img"]) for g in G.values() for r, _, _ in g.values()), f"{a.name}_row{L + 1}_{lv}"
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
            F = []
            for step in list(range(last)) + [last - 1] * (2 * FPS):
                im = Image.new("RGB", (W, H), "white")
                d = ImageDraw.Draw(im)
                d.text((10, 9), f"第 {L + 1} 排，Astra 的{ZH[lv]}   綠色 = 真正指定的洞   第 {step} 步", fill="black", font=big)
                for i, (s, g) in enumerate(G.items()):
                    y = TOP + i * (HEAD + IMG + MAPH + 8)
                    for j, kind in enumerate(("alone", "noise", "resid")):
                        r, c, m = g[kind]
                        x, ok = 10 + j * (IMG + 10), good(r, c)
                        dur = "" if m is None else "，5 步" if m["dur"] == "once" else "，到通過那一排"
                        lab = "policy 自己做" if m is None else "Astra：不修正" if not m["v"] else f"Astra→noise：alpha {m['v']:+.2f}{dur}" if kind == "noise" else f"Astra→residual：{m['v']:+.2f} cm/步{dur}"
                        res = "撞到障礙物" if r["collided"] else "走了指定的洞並到達終點" if ok else "到達終點，走別的洞" if r["success"] else "沒到終點"
                        d.text((x, y + 3), lab, fill=COL[kind], font=mid)
                        d.text((x, y + 24), f"回合 {s}：{res}", fill="#067a60" if r["success"] else "#b03030", font=mid)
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
            print(f"[unreliable_commander] {name}: " + "; ".join(f"{s}: " + ", ".join(f"{k} {'followed' if good(*g[k][:2]) else 'completed' if g[k][0]['success'] else 'collided' if g[k][0]['collided'] else 'no'}" for k in g) for s, g in G.items()), flush=True)
    print("===== VIDEOS DONE", flush=True)


if __name__ == "__main__":
    main()
