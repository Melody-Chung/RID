"""Re-run the CPU analyses on the raw data under runs/ and compare every number with the reports in results/.

    source scripts/common.sh && python3 scripts/check_reports.py [--jobs 6] [--only mapper_vs_frs] [--out runs/check]

Nothing under results/ or next to the raw data is written: every report goes to --out. An experiment without raw data is skipped."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPER = "rid/assets/pi0_libero_mapper.json"
NA, PM, LA, PS = "noise_action_map", "policy_modes", "language", "planner_steering"
MF, GC, MP = "mapper_vs_frs", "gripper_commands", "multimodal_policies"
EL = f"runs/{NA}/direction_templates/elements"


# name -> (python, module, arguments, {new file: file in results/}); {o} is the job's own output folder
def jobs():
    j = {}

    def add(name, module, args, files, py="model"):
        j[name] = (py, "experiments." + module, args.split(), files)

    fi, dt = f"{NA}.flow_inversion.analyze", f"{NA}.direction_templates"
    for d, p in (("1a", "runs/noise_action_map/flow_inversion/1a_probe/probe.npz"), ("1b", "runs/noise_action_map/flow_inversion/1a_probe/probe.npz")):
        f = dict([("1a", "action_roundtrip.json"), ("1b", "noise_roundtrip.json")])[d]
        add(f"flow_inversion_{d}", fi, f"{d} --probe {p} --out {{o}}", {f: f"{NA}/flow_inversion/{d}_analysis/{f}"})
        for m, e in (("pi05", "elements_pi05"), ("pi0", "elements")):
            add(f"flow_inversion_{m}_{d}", fi, f"{d} --probe runs/{NA}/direction_templates/{e}/probe/probe.npz --out {{o}}",
                {f: f"{NA}/flow_inversion/pi05_vs_pi0/{m}_{d}/{f}"})
    for m in ("elements", "elements_pi05"):
        add(f"direction_templates_{m}", f"{dt}.analyze_elements", f"runs/{NA}/direction_templates/{m}/probe/probe.npz --out {{o}}",
            {"elements.json": f"{NA}/direction_templates/{m}/analysis/elements.json"})
    add("direction_templates_composites", f"{dt}.analyze_composites", f"runs/{NA}/direction_templates/composites/probe/probe.npz --out {{o}}",
        {"composites.json": f"{NA}/direction_templates/composites/analysis/composites.json"})
    ev = " ".join(f"runs/{NA}/chunk_horizon/eval_k{k}" for k in (1, 5, 10, 25, 50))
    add("chunk_horizon", f"{NA}.chunk_horizon.analyze", f"runs/{NA}/chunk_horizon/probe/probe.npz --out {{o}} --eval {ev}",
        {"chunk_horizon.json": f"{NA}/chunk_horizon/analysis/chunk_horizon.json"})
    add("jacobian", f"{NA}.jacobian.analyze", f"--root runs/{NA}/jacobian/collect --probe {MAPPER} --out {{o}}",
        {"jacobian_summary.md": f"{NA}/jacobian/collect/jacobian_summary.md"})
    for t, r in (("jacobian", f"{NA}/jacobian/collect"), ("primitives", f"{PM}/primitives/collect")):
        add(f"jacobian_trigger_{t}", f"{NA}.jacobian.trigger", f"--root runs/{r} --probe {MAPPER} --out {{o}}",
            {"summary.json": f"{NA}/jacobian/trigger_{t}/summary.json"})
    add("droid_inversion", f"{NA}.droid_inversion.analyze", f"--run pi05_droid=runs/{NA}/droid_inversion/pi05_droid "
        f"--run pi0_droid=runs/{NA}/droid_inversion/pi0_droid --out {{o}}", {"summary.json": f"{NA}/droid_inversion/summary.json"})
    add("scene_change", f"{NA}.scene_change.analyze", f"--run runs/{NA}/scene_change/full --out {{o}}",
        {"scene_change.json": f"{NA}/scene_change/scene_change.json"})
    add("primitives", f"{PM}.primitives.analyze", f"runs/{PM}/primitives/collect --probe {MAPPER} --out {{o}}",
        {"analysis.json": f"{PM}/primitives/summary.json"})
    add("noise_diversity_base", f"{PM}.noise_diversity.compare_base", f"--base runs/{PM}/noise_diversity/base/pi05_base.npz "
        f"--droid-root runs/{PM}/noise_diversity/finetuned --out {{o}}", {"summary.json": f"{PM}/noise_diversity/base/summary.json"})
    add("variance_share", f"{PM}.variance_share.analyze", f"--run runs/{PM}/variance_share/full --out {{o}}",
        {"summary.json": f"{PM}/variance_share/summary.json"})
    add("subtask_order", f"{PM}.subtask_order.analyze", f"--runs runs/{PM}/subtask_order/order/pi0,runs/{PM}/subtask_order/order/pi05 --out {{o}}",
        {"summary.json": f"{PM}/subtask_order/order/summary.json"})
    add("noun_routing", f"{LA}.noun_routing.analyze", f"--run pi0=runs/{LA}/noun_routing/pi0 --run pi05=runs/{LA}/noun_routing/pi05 --out {{o}}",
        {"summary.json": f"{LA}/noun_routing/summary.json"})
    add("grasp_words", f"{LA}.grasp_words.analyze_prompt", f"runs/{LA}/grasp_words/phase1/pi05 runs/{LA}/grasp_words/phase1/pi0 --out {{o}}",
        {"summary.json": f"{LA}/grasp_words/phase1/report/summary.json"})
    for n, m in (("n50", "analyze_n50"), ("four_tasks", "analyze_tasks4")):
        add(f"vlm_planner_{n}", f"{PS}.vlm_planner.{m}", "--out {o}", {"summary.json": f"{PS}/vlm_planner/{n}/summary.json"})
    add("truncated_noise", f"{PS}.truncated_noise.analyze", f"--closed runs/{PS}/truncated_noise/closed --calib runs/{PS}/truncated_noise/calib --out {{o}}",
        {"summary.json": f"{PS}/truncated_noise/summary.json"})
    add("oracle_selection", f"{PS}.oracle_selection.analyze", f"--run runs/{PS}/oracle_selection/full --out {{o}}",
        {"summary.json": f"{PS}/oracle_selection/summary.json"})
    r = f"runs/{MF}/frs_vs_residual"
    add("frs_vs_residual_steering", f"{MF}.frs_vs_residual.analyze_steering", f"--run {r}/stage1 --stage0 {r}/stage0 --calib {r}/calib/calib.json --out {{o}}",
        {"summary.json": f"{MF}/frs_vs_residual/steering/summary.json"})
    add("frs_vs_residual_distill", f"{MF}.frs_vs_residual.analyze_distill",
        f"--eval {r}/s2eval --data {r}/s2data --learners {r}/learners --stage1 {r}/stage1 --out {{o}}", {"summary.json": f"{MF}/frs_vs_residual/distill/summary.json"})
    add("frs_vs_residual_bowl", f"{MF}.frs_vs_residual.analyze_bowl_confirm", f"--run {r}/bowl_confirm --old {r}/stage1 --out {{o}}/summary.json",
        {"summary.json": f"{MF}/frs_vs_residual/bowl_confirm/summary.json"})
    r = f"runs/{MF}/retarget_rl"
    add("retarget_rl_dsrl", f"{MF}.retarget_rl.analyze_dsrl", f"--run {r}/dsrl,{r}/dsrl_res013,{r}/dsrl_frs --out {{o}}", {"summary.json": f"{MF}/retarget_rl/dsrl/summary.json"})
    add("retarget_rl_transfer", f"{MF}.retarget_rl.analyze_transfer", f"--run {r}/transfer --out {{o}}", {"summary.json": f"{MF}/retarget_rl/transfer/summary.json"})
    add("retarget_rl_directions", f"{MF}.retarget_rl.analyze_direction_commands", "--out {o}", {"panel_b.json": f"{MF}/retarget_rl/direction_commands/panel_b.json"})
    add("retarget_rl_place", f"{MF}.retarget_rl.analyze_place", "--out {o}", {"summary.json": f"{MF}/retarget_rl/placement/summary.json"})
    for n in ("hybrid_gripper", "direction_only"):
        add(n, f"{MF}.{n}.analyze", f"--run runs/{MF}/{n}/full --out {{o}}", {"summary.json": f"{MF}/{n}/summary.json"})
    add("decision_points", f"{GC}.decision_points.analyze", f"--run runs/{GC}/decision_points/full --out {{o}}", {"summary.json": f"{GC}/decision_points/summary.json"})
    add("decision_points_timing", f"{GC}.decision_points.timing_analyze", f"--raw runs/{GC}/decision_points/timing/raw.npz --out {{o}}",
        {"summary.json": f"{GC}/decision_points/timing/summary.json"})
    add("scripted_command", f"{GC}.scripted_command.analyze", f"--run runs/{GC}/scripted_command/full --out {{o}}", {"summary.json": f"{GC}/scripted_command/summary.json"})
    r = f"runs/{GC}/vlm_command"
    add("vlm_command_every_chunk", f"{GC}.vlm_command.analyze", f"--grip {r}/grip/b* --out {{o}}", {"summary.json": f"{GC}/vlm_command/every_chunk/summary.json"})
    add("vlm_command_once", f"{GC}.vlm_command.analyze_once", f"--run {r}/once/all --out {{o}}", {"summary.json": f"{GC}/vlm_command/once/summary.json"})
    add("vlm_command_weak", f"{GC}.vlm_command.analyze_weak", f"--weak {r}/once_weak/full --astra {r}/once/full --out {{o}}", {"summary.json": f"{GC}/vlm_command/once_weak/summary.json"})
    add("vlm_command_confirm", f"{GC}.vlm_command.analyze_confirm", f"--run {r}/once_weak_confirm/full --out {{o}}", {"summary.json": f"{GC}/vlm_command/once_weak_confirm/summary.json"})
    r = f"runs/{MP}/avoiding_pi05"
    add("avoiding_pi05_routes", f"{MP}.avoiding_pi05.analyze_routes", f"--run {r}/routes/fixed50 --openloop {r}/routes/openloop --out {{o}}", {"summary.json": f"{MP}/avoiding_pi05/routes/summary.json"})
    add("avoiding_pi05_inversion", f"{MP}.avoiding_pi05.analyze_inversion", f"--run {r}/inversion/full --out {{o}}", {"inversion.json": f"{MP}/avoiding_pi05/inversion/inversion.json"})
    for n, a, d in (("pusht", "analyze", "pusht"), ("avoiding", "analyze", "avoiding"), ("noise_skills", "analyze_map", "noise_skills/map"),
                    ("noise_skills", "analyze", "noise_skills/skills"), ("unreliable_commander", "analyze", "unreliable_commander"),
                    ("unreliable_commander", "analyze_shift", "unreliable_commander/shift_only")):
        add(f"{d.replace('/', '_')}", f"{MP}.{n}.{a}", "--out {o}", {"summary.json": f"{MP}/{d}/summary.json"}, "small")
    return j


def numbers(path):
    """Every number of a report with the place it stands in; folder names and other text are not compared."""
    if path.suffix == ".json":
        out = {}

        def walk(x, k=""):
            if isinstance(x, dict):
                for a, b in x.items():
                    if a not in ("args", "seconds", "time", "date"):
                        walk(b, f"{k}/{a}")
            elif isinstance(x, list):
                for i, b in enumerate(x):
                    walk(b, f"{k}/{i}")
            elif isinstance(x, (int, float)):
                out[k] = float(x)
        walk(json.loads(path.read_text()))
        return out
    return {i: float(v) for i, v in enumerate(re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", path.read_text()))}


def compare(new, old):
    a, b = numbers(new), numbers(old)
    bad = [k for k in a.keys() & b.keys() if not (math.isclose(a[k], b[k], rel_tol=1e-6, abs_tol=1e-9) or (math.isnan(a[k]) and math.isnan(b[k])))]
    return len(a.keys() & b.keys()), bad, sorted(map(str, a.keys() ^ b.keys())), a, b


def run(name, job, out, python):
    py, module, args, files = job
    o = out / name
    shutil.rmtree(o, ignore_errors=True)
    raw = [re.sub(r"^\w+=", "", x).split("*")[0] for a in args for x in a.split(",") if re.match(r"(\w+=)?runs/", x)]
    if any(not (ROOT / x).parent.exists() if x.endswith("/b") else not (ROOT / x).exists() for x in raw):
        return name, "no raw data", 0
    if "--out {o}" not in " ".join(args) or module.endswith(("bowl_confirm",)):
        o.mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MPLBACKEND="Agg")
    t = time.time()
    p = subprocess.run([python[py], "-m", module, *[a.format(o=o) for a in args]], cwd=ROOT, env=env, capture_output=True, text=True)
    s = time.time() - t
    if p.returncode:
        return name, "FAILED: " + (p.stderr.strip().split("\n") or ["?"])[-1][:300], s
    msg = []
    for f, ref in files.items():
        old = ROOT / "results" / ref
        if not (o / f).exists() or not old.exists():
            msg.append(f"missing {f if old.exists() else old}")
            continue
        n, bad, only, a, b = compare(o / f, old)
        msg.append(f"{'same' if not bad and not only else 'DIFFERENT'}: {n} numbers" + (f", {len(bad)} differ, e.g. {[(k, a[k], b[k]) for k in bad[:3]]}" if bad else "")
                   + (f", {len(only)} only on one side, e.g. {only[:3]}" if only else ""))
    return name, "; ".join(msg), s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs/check")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--only", default="", help="part of a name or module")
    a = p.parse_args()
    python = dict(model=os.environ.get("OPENPI_PYTHON") or os.environ["OPENPI_ROOT"] + "/.venv/bin/python", small=os.environ["SMALL_POLICY_PYTHON"])
    todo = {k: v for k, v in jobs().items() if a.only in k or a.only in v[1]}
    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, msg, s in ex.map(lambda k: run(k, todo[k], a.out.resolve(), python), todo):
            bad += not msg.startswith(("same", "no raw"))
            print(f"{name:34s} {s:5.0f} s  {msg}", flush=True)
    raise SystemExit(f"{bad} of {len(todo)} reports need a look" if bad else None)


if __name__ == "__main__":
    main()
