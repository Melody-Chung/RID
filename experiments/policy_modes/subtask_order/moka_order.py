"""Demo check: in LIBERO-10 task 8 ("put both moka pots on the stove", KITCHEN_SCENE8), which pot do the 50 human
demonstrations pick up first? moka_pot_1 starts in the right init region, moka_pot_2 in the left one (bddl).

    python -m experiments.policy_modes.subtask_order.moka_order \
        --hdf5 .local/data/libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_demo.hdf5 --out runs/policy_modes/subtask_order/moka_order

Pot positions come from the saved MuJoCo states (free-joint qpos, located from the model xml of each demo); "first
picked" = the first pot lifted > 3 cm above its start. Cross-check: which pot the hand is nearest at the first gripper
close (actions[:, -1] > 0).
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

LIFT = 0.03


def free_joint_qpos_addr(xml):
    """Order of joints in the model xml -> qpos address of each free joint, by body name."""
    addr, out = 0, {}
    for m in re.finditer(r"<body[^>]*name=\"([^\"]+)\"[^>]*>|<joint([^>]*)/?>|<freejoint([^>]*)/?>", xml):
        if m.group(1):
            body = m.group(1)
            continue
        attrs = m.group(2) or m.group(3) or ""
        free = m.group(3) is not None or 'type="free"' in attrs
        name = re.search(r'name="([^"]+)"', attrs)
        jname = name.group(1) if name else body
        if free:
            out[jname] = addr
            addr += 7
        else:
            addr += 1
    return out


def main(argv=None):
    import h5py
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = h5py.File(a.hdf5, "r")
    demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
    rows, frames = [], {}
    for dk in demos:
        g = f["data"][dk]
        xml = g.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode()
        fj = free_joint_qpos_addr(xml)
        k1 = next(k for k in fj if "moka_pot_1" in k)
        k2 = next(k for k in fj if "moka_pot_2" in k)
        S = g["states"][()]
        # states = [time, qpos, qvel]
        p1 = S[:, 1 + fj[k1]:1 + fj[k1] + 3]
        p2 = S[:, 1 + fj[k2]:1 + fj[k2] + 3]
        ee = g["obs"]["ee_pos"][()]
        act = g["actions"][()]
        T = len(S)
        lift1 = np.flatnonzero(p1[:, 2] > p1[0, 2] + LIFT)
        lift2 = np.flatnonzero(p2[:, 2] > p2[0, 2] + LIFT)
        t1 = int(lift1[0]) if len(lift1) else None
        t2 = int(lift2[0]) if len(lift2) else None
        first = None
        if t1 is not None and (t2 is None or t1 < t2):
            first = "right (moka_pot_1)"
        elif t2 is not None:
            first = "left (moka_pot_2)"
        close = np.flatnonzero(act[:, -1] > 0)
        tc = int(close[0]) if len(close) else None
        # ee_pos may be in another frame than the world pot positions; the constant offset is estimated below
        rows.append(dict(demo=dk, T=T, first=first, t_lift_right=t1, t_lift_left=t2, t_first_close=tc,
                         right0=p1[0].tolist(), left0=p2[0].tolist(), ee_close=(ee[tc].tolist() if tc is not None else None),
                         _p1=p1, _p2=p2, _ee=ee))
        frames[dk] = (t1, t2)
    # base offset world - base frame from the first grasp of every demo: at the first lift the hand holds that pot
    offs = []
    for r in rows:
        if r["first"] is None:
            continue
        t = r["t_lift_right"] if r["first"].startswith("right") else r["t_lift_left"]
        pot = r["_p1"][t] if r["first"].startswith("right") else r["_p2"][t]
        offs.append(pot - r["_ee"][t])
    off = np.median(offs, axis=0) if offs else np.zeros(3)
    for r in rows:
        if r["t_first_close"] is None:
            continue
        tc = r["t_first_close"]
        hw = r["_ee"][tc] + off
        d1 = float(np.linalg.norm(hw[:2] - r["_p1"][tc, :2]))
        d2 = float(np.linalg.norm(hw[:2] - r["_p2"][tc, :2]))
        r["near_at_first_close"] = "right (moka_pot_1)" if d1 < d2 else "left (moka_pot_2)"
        r["dist_right_left_cm"] = [round(d1 * 100, 1), round(d2 * 100, 1)]
    n = len(rows)
    nr = sum(r["first"] and r["first"].startswith("right") for r in rows)
    nl = sum(r["first"] and r["first"].startswith("left") for r in rows)
    agree = [r.get("near_at_first_close") == r["first"] for r in rows if r["first"] and r.get("near_at_first_close")]
    p0r = np.array([r["right0"] for r in rows])
    p0l = np.array([r["left0"] for r in rows])
    md = ["# LIBERO-10 task 8 (put both moka pots on the stove): which pot do the demonstrations pick first?", "",
          f"{n} demonstrations from `{Path(a.hdf5).name}`. 'first' = the first pot lifted > {LIFT * 100:.0f} cm (MuJoCo "
          "states). moka_pot_1 starts in the bddl's right init region, moka_pot_2 in the left one.", "",
          f"- **right pot first: {nr} / {n}; left pot first: {nl} / {n}; neither lifted: {n - nr - nl}**",
          f"- cross-check (pot nearest the hand at the first gripper close, base offset estimated from the lifts): agrees "
          f"with the lift order in {sum(agree)} / {len(agree)}",
          f"- start positions (world, m): right pot x {p0r[:, 0].min():.3f}-{p0r[:, 0].max():.3f}, y {p0r[:, 1].min():.3f}-"
          f"{p0r[:, 1].max():.3f}; left pot x {p0l[:, 0].min():.3f}-{p0l[:, 0].max():.3f}, y {p0l[:, 1].min():.3f}-"
          f"{p0l[:, 1].max():.3f}",
          f"- demo length (steps): median {int(np.median([r['T'] for r in rows]))}", "",
          "| demo | steps | first | lift right at | lift left at | first close at | nearest at first close (cm right / left) |",
          "|---|---:|---|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['demo']} | {r['T']} | {r['first']} | {r['t_lift_right']} | {r['t_lift_left']} | {r['t_first_close']} | "
                  f"{r.get('near_at_first_close')} {r.get('dist_right_left_cm')} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(dict(n=n, right_first=nr, left_first=nl, cross_check_agree=[sum(agree), len(agree)],
                   demos=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]),
              open(out / "summary.json", "w"), indent=1)
    figure(out, rows, f)
    print("\n".join(md[:9]))


def figure(out, rows, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in rows:
        col = "#257de0" if r["first"] and r["first"].startswith("right") else "#f47230"
        ax[0].plot(r["_p1"][:, 2] - r["_p1"][0, 2], color=col, lw=0.6, alpha=0.6)
        ax[0].plot(r["_p2"][:, 2] - r["_p2"][0, 2], color=col, lw=0.6, alpha=0.6, ls="--")
        if r["t_lift_right"] is not None and r["t_lift_left"] is not None:
            ax[1].scatter(r["t_lift_right"], r["t_lift_left"], color=col, s=14)
    ax[0].set_xlabel("step"); ax[0].set_ylabel("pot height above start (m); solid right pot, dashed left pot")
    ax[0].set_title("pot heights (blue: right first, orange: left first)", loc="left", fontsize=9)
    m = max(r["T"] for r in rows)
    ax[1].plot([0, m], [0, m], "k--", lw=0.8)
    ax[1].set_xlabel("step the right pot is lifted"); ax[1].set_ylabel("step the left pot is lifted")
    ax[1].set_title("lift times per demo", loc="left", fontsize=9)
    for x in ax:
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_order.png", dpi=130)
    # agentview frames at the first lift for up to 3 demos of each order
    sel = [r for r in rows if r["first"] and r["first"].startswith("right")][:3] + \
          [r for r in rows if r["first"] and r["first"].startswith("left")][:3]
    if sel:
        fig, ax = plt.subplots(2, len(sel), figsize=(2.6 * len(sel), 5.4))
        ax = np.atleast_2d(ax).reshape(2, -1)
        for j, r in enumerate(sel):
            g = f["data"][r["demo"]]["obs"]["agentview_rgb"]
            t = r["t_lift_right"] if r["first"].startswith("right") else r["t_lift_left"]
            ax[0, j].imshow(g[0][::-1, ::-1]); ax[0, j].set_title(f"{r['demo']} start", fontsize=8); ax[0, j].axis("off")
            ax[1, j].imshow(g[t][::-1, ::-1]); ax[1, j].set_title(f"first lift t={t}: {r['first'].split()[0]}", fontsize=8)
            ax[1, j].axis("off")
        fig.tight_layout()
        fig.savefig(out / "frames_first_lift.png", dpi=130)


if __name__ == "__main__":
    main()
