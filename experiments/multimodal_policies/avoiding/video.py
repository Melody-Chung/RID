"""avoiding demo videos: policy alone | noise push | best residual, re-run in the simulator with the camera on.

    python -m experiments.multimodal_policies.avoiding.video --name flow_s0_k5 --out runs/multimodal_policies/avoiding/videos

One video per row and timing, the first --streams test streams of part B as rows. Top: the simulator's camera. Bottom: the same
scene from above (start left, goal line right) with the path so far; thick red = steps on which the command acted; green
band = the commanded gap. The episodes are re-run with part B's tuned settings, so a label states this run's outcome.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.multimodal_policies.avoiding.common import CELLS, command, obeyed
from experiments.multimodal_policies.avoiding.part_b import spec
from experiments.multimodal_policies.avoiding.policy import Policy
from experiments.multimodal_policies.avoiding.rollout import run
from experiments.multimodal_policies.avoiding.sim import EDGES, LEVEL_Y, OBST, Pool

FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
COL = {"alone": "#8a8a8a", "noise": "#f47230", "resid": "#257de0"}
IMG, MAPH, HEAD, TOP, FPS, SS = 320, 250, 50, 44, 12, 2
Y0, Y1, X0, X1 = -0.33, 0.41, 0.16, 0.84                        # world window of the map: y left -> right, x top -> bottom
NAME = dict(jump="jump", ramp="ramp", ctrl="controller")


def to_px(p):
    p = np.atleast_2d(p)
    return np.stack([(p[:, 1] - Y0) / (Y1 - Y0) * IMG * SS, (p[:, 0] - X0) / (X1 - X0) * MAPH * SS], -1)


def top_view(r, t, cmd, kind):
    im = Image.new("RGB", (IMG * SS, MAPH * SS), "#fbf3d5")
    d = ImageDraw.Draw(im)
    k = IMG * SS / (Y1 - Y0)
    e = [X0] + list(EDGES[cmd["L"]]) + [X1]
    a, b = to_px([[e[cmd["gap"]], LEVEL_Y[cmd["L"]] - 0.012]])[0], to_px([[e[cmd["gap"] + 1], LEVEL_Y[cmd["L"]] + 0.012]])[0]
    d.rectangle([a[0], a[1], b[0], b[1]], fill="#8fd6a6")
    g = to_px([[X0, 0.35], [X1, 0.35]])
    d.line([tuple(g[0]), tuple(g[1])], fill="#2ca25f", width=3 * SS)
    for x, y, rad in OBST:
        c = to_px([[x, y]])[0]
        d.ellipse([c[0] - rad * k, c[1] - rad * k, c[0] + rad * k, c[1] + rad * k], fill="#d63031")
    P, on = to_px(r["path"][: t + 1]), r["cmd"]
    if len(P) > 1:
        d.line([tuple(q) for q in P], fill=COL[kind], width=2 * SS, joint="curve")
        for i in range(min(t, len(on))):
            if on[i]:
                d.line([tuple(P[i]), tuple(P[i + 1])], fill="#b3001b", width=5 * SS)
    c = P[-1]
    d.ellipse([c[0] - 6 * SS, c[1] - 6 * SS, c[0] + 6 * SS, c[1] + 6 * SS], fill=COL[kind], outline="black", width=SS)
    return im.resize((IMG, MAPH), Image.LANCZOS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--part-b", default="runs/multimodal_policies/avoiding/part_b")
    p.add_argument("--out", default="runs/multimodal_policies/avoiding/videos")
    p.add_argument("--streams", type=int, default=2)
    p.add_argument("--one-jump", action="store_true", help="right column = the best one-time jump of the tuning table, and its rates over part B's test streams")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = json.load(open(Path(a.part_b) / f"{a.name}.json"))
    w = np.load(Path(a.part_b) / f"{a.name}.npz")["w"]
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(12, img=IMG)
    if a.one_jump:                                              # ties: the smaller jump
        for t in ("early", "late"):
            q = [(v, -float(k.split("|")[3])) for k, v in next(x for x in b.values() if isinstance(x, dict) and f"{t}|jump|first|0.1" in x).items() if k.startswith(f"{t}|jump|first|")]
            b["tuned"][t].update(jump=["first", -max(q)[1]], best_resid="jump")
    streams = list(dict.fromkeys(m["stream"] for m in b["arms"]["new"]))[: a.streams]
    base = run(pool, pol, [dict(stream=s) for s in streams], render=True)
    eps, key = [], []
    for L, t in CELLS:
        T = b["tuned"][t]
        for s, r0 in zip(streams, base):
            c = command(s, r0, L)
            eps += [spec(c, t, "noise", *T["noise"]), spec(c, t, T["best_resid"], *T[T["best_resid"]])]
            key += [(L, t, s, c, "noise"), (L, t, s, c, "resid")]
    R = run(pool, pol, eps, w, render=True)
    if a.one_jump:
        S = list(dict.fromkeys(m["stream"] for m in b["arms"]["new"]))
        B, rates = run(pool, pol, [dict(stream=s) for s in S]), {}
        for L, t in CELLS:
            C = [command(s, r, L) for s, r in zip(S, B)]
            Q = run(pool, pol, [spec(c, t, "jump", *b["tuned"][t]["jump"]) for c in C], w)
            rates[f"row{L + 1}_{t}"] = dict(jump_cm=100 * b["tuned"][t]["jump"][1], n=len(Q), gap_and_success=float(np.mean([obeyed(r, c) and r["success"] for r, c in zip(Q, C)])),
                                            collided=float(np.mean([r["collided"] for r in Q])), success_any_gap=float(np.mean([r["success"] for r in Q])))
            print(f"[avoiding] one jump row{L + 1}_{t}: {rates[f'row{L + 1}_{t}']}", flush=True)
        json.dump(rates, open(out / f"{a.name}_one_jump_rates.json", "w"), indent=1)
    pool.close()
    big, mid = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 15)
    W, H = 3 * IMG + 40, TOP + len(streams) * (HEAD + IMG + MAPH + 8) + 6
    W, H = W + W % 2, H + H % 2
    frame = lambda r, t: Image.frombytes("RGB", (IMG, IMG), r["img"][min(t, len(r["img"]) - 1)])
    for L, t in CELLS:
        T = b["tuned"][t]
        k = T["best_resid"]
        labs = dict(alone="原本的 policy（不 steer）", noise=f"noise push（{T['noise'][1]:g} sigma）",
                    resid=("一次大跳 residual" if a.one_jump else "best residual") + f"（{NAME[k]} {100 * T[k][1]:g} cm" + ("/步" if k == "ctrl" else "") + "）")
        rows = []
        for s, r0 in zip(streams, base):
            q = {kind: (r, c) for r, (l, tt, ss, c, kind) in zip(R, key) if (l, tt, ss) == (L, t, s)}
            rows.append((s, q["noise"][1], dict(alone=r0, noise=q["noise"][0], resid=q["resid"][0])))
        last = max(len(r["img"]) for _, _, q in rows for r in q.values())
        name = f"{a.name}_row{L + 1}_{t}"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        G = []
        for step in list(range(last)) + [last - 1] * (2 * FPS):
            im = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(im)
            d.text((10, 9), f"指令：第 {L + 1} 排改走隔壁的缺口（綠色）  下指令時機：{'早' if t == 'early' else '晚（離障礙物 ≤ 10 cm）'}    第 {step} 步", fill="black", font=big)
            for i, (s, c, q) in enumerate(rows):
                y = TOP + i * (HEAD + IMG + MAPH + 8)
                for j, kind in enumerate(("alone", "noise", "resid")):
                    r, x = q[kind], 10 + j * (IMG + 10)
                    ok = obeyed(r, c) and r["success"]
                    res = "撞到障礙物" if r["collided"] else ("走了指定缺口並到達終點" if ok else "到達終點，但不是指定缺口" if r["success"] else "沒到終點")
                    if kind == "alone":
                        res = "走它自己的路線" + ("" if r["success"] else "（失敗）")
                    d.text((x, y + 3), labs[kind], fill=COL[kind], font=mid)
                    d.text((x, y + 24), f"noise {s}：{res}", fill="#067a60" if (ok or kind == "alone") else "#b03030", font=mid)
                    tt = min(step, len(r["img"]) - 1)
                    im.paste(frame(r, tt), (x, y + HEAD))
                    im.paste(top_view(r, tt + 1, c, kind), (x, y + HEAD + IMG + 2))
            ff.stdin.write(im.tobytes())
            G.append(im)
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
        g = [x.resize((W * 2 // 3, H * 2 // 3), Image.LANCZOS).quantize(96) for x in G[::2]]
        g[0].save(out / f"{name}.gif", save_all=True, append_images=g[1:], duration=2000 // FPS, loop=0)
        G[min(last - 1, 45)].save(out / f"{name}_frame.png")
        print(f"[avoiding] {name}: {len(G) / FPS:.0f} s; " + "; ".join(
            f"noise {s}: " + ", ".join(f"{kind} {'ok' if obeyed(q[kind], c) and q[kind]['success'] else 'collided' if q[kind]['collided'] else 'no'}"
                                       for kind in ("noise", "resid")) for s, c, q in rows), flush=True)
    print("===== VIDEOS DONE", flush=True)


if __name__ == "__main__":
    main()
