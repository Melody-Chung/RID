"""pusht videos from the saved part B states (no simulation): policy alone | noise push | best residual, one row per episode.

    python -m experiments.multimodal_policies.pusht.video --name flow_both_s1_k2 --episodes 0,1 --out runs/multimodal_policies/pusht/videos

Steps 0-40 at half speed, the rest at double speed. Red trail = the first 8 steps, the only ones the command acts on (both
tuned arms are `first`). Dashed arc = commanded way around the block. The policy's target positions were not saved.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely.geometry as sg

from experiments.multimodal_policies.pusht.sim import cog

V = (np.array([(-60, 30), (60, 30), (60, 0), (-60, 0)]), np.array([(-15, 30), (-15, 120), (15, 120), (15, 30)]))
GOAL, SLOW, FPS = (256, 256, np.pi / 4), 40, 10
P, SS, HEAD, TOP = 380, 2, 56, 46                       # panel px, supersampling, panel header, title bar
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
COL = {"alone": "#8a8a8a", "noise": "#f47230", "resid": "#257de0"}


def tee(x, y, t):
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    return [v @ R + [x, y] for v in V]


def coverage(s):
    f = lambda q: sg.MultiPolygon([sg.Polygon(v) for v in tee(*q)]).buffer(0)
    return f(s[2:5]).intersection(f(GOAL)).area / f(GOAL).area


def panel(S, t, side, kind, cov, done):
    k = P * SS / 512
    im = Image.new("RGB", (P * SS, P * SS), "white")
    d = ImageDraw.Draw(im)
    xy = lambda p: [tuple(q) for q in np.asarray(p) * k]
    for v in tee(*GOAL):
        d.polygon(xy(v), fill="#cdebd9")
    for v in tee(*S[t, 2:5]):
        d.polygon(xy(v), fill="#9a9a9a")
    if t <= SLOW:                                       # commanded way: dashed arc with an arrow head, from the start position
        c = cog(S[0])
        r0, r = S[0, :2] - c, 190.0
        a = np.arctan2(r0[1], r0[0]) + side * np.linspace(.15, 2.3, 24)
        q = c + r * np.stack([np.cos(a), np.sin(a)], -1)
        for i in range(0, 22, 2):
            d.line(xy(q[i:i + 2]), fill="#067a60", width=2 * SS)
        u = (q[-1] - q[-3]) / np.linalg.norm(q[-1] - q[-3])
        n = np.array([-u[1], u[0]])
        d.polygon(xy([q[-1] + 10 * u, q[-1] + 7 * n, q[-1] - 7 * n]), fill="#067a60")
    if t > 8:
        d.line(xy(S[8:t + 1, :2]), fill=COL[kind], width=2 * SS, joint="curve")
    if t > 0:
        d.line(xy(S[:min(t, 8) + 1, :2]), fill="#d63031", width=4 * SS, joint="curve")
        for p in xy(S[:min(t, 8) + 1, :2]):
            d.ellipse([p[0] - 3 * SS, p[1] - 3 * SS, p[0] + 3 * SS, p[1] + 3 * SS], fill="#d63031")
    x, y = xy([S[t, :2]])[0]
    d.ellipse([x - 15 * k, y - 15 * k, x + 15 * k, y + 15 * k], fill=COL[kind], outline="black", width=SS)
    d.rectangle([0, 0, P * SS - 1, P * SS - 1], outline="#bbbbbb", width=SS)
    im = im.resize((P, P), Image.LANCZOS)
    ImageDraw.Draw(im).text((8, P - 24), f"覆蓋率 {cov:.2f}" + ("  完成" if done else ""), fill="black", font=ImageFont.truetype(FONT, 16))
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--episodes", default="0,1")
    p.add_argument("--root", default="runs/multimodal_policies/pusht/part_b")
    p.add_argument("--out", default="runs/multimodal_policies/pusht/videos")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b, z = json.load(open(Path(a.root) / f"{a.name}.json")), np.load(Path(a.root) / f"{a.name}.npz")
    (nu, nc), (ru, rq) = b["tuned"]["noise"], b["tuned"]["resid"]
    if (nu, ru) != ("first", "first"):
        raise SystemExit("the red trail assumes a first-chunk command")
    arms = (("alone", "alone", "alone", "原本的 policy（不 steer）"), ("noise", f"noise|{nu}", f"noise__{nu}", f"noise push（{nc:g} sigma）"),
            ("resid", f"resid_best|{ru}", f"resid_best__{ru}", f"best residual（{rq:g} px）"))
    eps = [int(x) for x in a.episodes.split(",")]
    S = {(e, k): z[f][e].astype(float) for e in eps for k, _, f, _ in arms}
    end = {q: int(np.flatnonzero(np.abs(np.diff(s, axis=0)).max(1) > 0)[-1]) + 1 for q, s in S.items()}
    last = max(end.values())
    steps = [t for t in range(SLOW + 1) for _ in (0, 1)] + list(range(SLOW + 2, last + 1, 2)) + [last] * 2 * FPS
    cov = {q: [coverage(x) for x in s] for q, s in S.items()}
    W, H = 3 * P + 40, TOP + len(eps) * (P + HEAD) + 10
    W, H = W + W % 2, H + H % 2
    big, mid = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 17)
    raw = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out / f"{a.name}.mp4")], stdin=subprocess.PIPE)
    G, memo = [], {}
    for t in steps:
        if t not in memo:
            im = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(im)
            d.text((10, 10), f"{a.title or a.name}    第 {t} 步    " + ("慢動作 0.5×" if t <= SLOW else "快轉 2×"), fill="black", font=big)
            for i, e in enumerate(eps):
                for j, (k, key, _, lab) in enumerate(arms):
                    x, y, r = 10 + j * (P + 10), TOP + i * (P + HEAD), b["arms"][key]
                    ok = r["side_ok"][e]
                    d.text((x, y + 4), lab, fill=COL[k], font=mid)
                    d.text((x, y + 27), f"回合 {e}：" + ("照指令繞" if ok else "沒照指令（指令 = 走它原本不走的那邊）" if k == "alone" else "沒照指令繞"),
                           fill="#067a60" if ok else "#b03030", font=mid)
                    im.paste(panel(S[e, k], t, b["command"][e], k, cov[e, k][t], t >= end[e, k]), (x, y + HEAD - 4))
            memo[t] = im
        raw.stdin.write(memo[t].tobytes())
        G.append(memo[t])
    raw.stdin.close()
    if raw.wait():
        raise SystemExit("ffmpeg failed")
    g = [x.resize((W * 3 // 4, H * 3 // 4), Image.LANCZOS).quantize(64) for x in G]
    g[0].save(out / f"{a.name}.gif", save_all=True, append_images=g[1:], duration=1000 // FPS, loop=0)
    memo[8].save(out / f"{a.name}_step8.png")
    memo[SLOW].save(out / f"{a.name}_step40.png")
    print(a.name, {str(q): (n, round(max(cov[q]), 2)) for q, n in end.items()}, f"{len(steps) / FPS:.0f} s", flush=True)


if __name__ == "__main__":
    main()
