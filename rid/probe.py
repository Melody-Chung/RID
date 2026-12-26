"""Directional action -> noise inversion with the existing local pi0-LIBERO.

Launched by scripts/launch.sh (default module); see the experiment run*.sh files. Outputs probe.npz, read by
rid/analyze_probe.py.
"""

import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rid.directions import CANONICAL, NONE, action_vector, segments
from rid.metrics import motion
from rid.action_execution import ACTION_EXECUTION, libero_action
from rid.editors import InversionEditor, Request, build_editors
from rid.pi0_libero import Pi0LiberoBackend
from rid.recording import Store, _small_image, _write_video


def policy_obs(obs, prompt):
    q = np.asarray(obs["robot0_eef_quat"], np.float64)
    angle = 2 * np.arccos(np.clip(q[3], -1, 1))
    denom = np.sqrt(max(0, 1 - q[3] ** 2))
    rot = q[:3] * angle / denom if denom > 1e-8 else np.zeros(3)
    return {"observation/state": np.concatenate([
        obs["robot0_eef_pos"], rot, obs["robot0_gripper_qpos"]]).astype(np.float32),
        "observation/image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        "observation/wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
        "prompt": prompt}


def snapshot(env):
    if isinstance(env, Simulator):
        return env.call("snapshot")
    import mujoco
    sim, raw = env.sim, env.env
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.model._model, spec))
    mujoco.mj_getState(sim.model._model, sim.data._data, state, spec)
    # Preserve references to the live simulator while copying Python caches.
    memo = {id(x): x for x in (sim, sim.model, sim.data, sim.model._model, sim.data._data)}
    return dict(mj=state, data=copy.copy(sim.data._data),
                env=copy.deepcopy({k: getattr(raw, k) for k in
                                   ("timestep", "cur_time", "done", "_obs_cache", "_observables")}, memo),
                controllers=[copy.deepcopy(r.controller.__dict__, memo) for r in raw.robots],
                grippers=[r.gripper.current_action.copy() for r in raw.robots])


def restore(env, snap):
    if isinstance(env, Simulator):
        return env.call("restore", snap)
    sim, raw = env.sim, env.env
    memo = {id(x): x for x in (sim, sim.model, sim.data, sim.model._model, sim.data._data)}
    for key, val in copy.deepcopy(snap["env"], memo).items():
        setattr(raw, key, val)
    for robot, state in zip(raw.robots, snap["controllers"]):
        robot.controller.__dict__.clear()
        robot.controller.__dict__.update(copy.deepcopy(state, memo))
    for robot, action in zip(raw.robots, snap["grippers"]):
        robot.gripper.current_action = action.copy()
    # Preserve solver caches and derived quantities as well as integration
    # state. Calling forward() here would recompute them before the first step.
    sim.data._data = copy.copy(snap["data"])


def execute(env, actions, frames=False):
    if isinstance(env, Simulator):
        return env.call("execute", actions, frames)
    obs = None
    images = []
    for action in actions:
        # Match examples/libero/main.py: postprocessed pi0 output is already
        # in LIBERO action units, including gripper (-1 open, +1 close).
        a = libero_action(action)
        obs, _, done, _ = env.step(a.tolist())
        if frames:
            images.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        if done:
            break
    return obs, images


def _state_row(obs):
    """[eef pos (3), eef quat xyzw (4), gripper width (1)] for one step."""
    q = np.asarray(obs["robot0_gripper_qpos"], np.float64)
    width = q[0] - q[1] if q.size >= 2 else q[0]
    return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], [width]]).astype(np.float32)


def execute_traj(env, actions, frames=False):
    """execute() that also returns the per-step (steps, 8) end-effector/gripper trajectory."""
    if isinstance(env, Simulator):
        return env.call("execute_traj", actions, frames)
    rows, images, obs = [], [], None
    # LIBERO's step() reports only task success as done; the robosuite horizon end is visible only as env.env.done,
    # and stepping past it raises. Stop there and hold the last pose.
    inner = getattr(env, "env", env)
    for action in actions:
        if getattr(inner, "done", False):
            obs = obs if obs is not None else inner._get_observations()
            if not rows:
                rows.append(_state_row(obs))
            break
        obs, _, done, _ = env.step(libero_action(action).tolist())
        rows.append(_state_row(obs))
        if frames:
            images.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        if done:
            break
    while len(rows) < len(actions):   # episode ended early: hold the last pose
        rows.append(rows[-1])
    return obs, images, np.stack(rows)


def verify_branching(env):
    snap = snapshot(env)
    acts = np.random.default_rng(123).uniform(-0.3, 0.3, (5, 7)).astype(np.float32)
    execute(env, acts)
    ref = snapshot(env)["mj"]
    execute(env, -acts)
    restore(env, snap)
    execute(env, acts)
    err = float(np.max(np.abs(snapshot(env)["mj"] - ref)))
    restore(env, snap)
    if not np.isfinite(err) or err > 1e-6:
        raise RuntimeError(f"LIBERO snapshot/replay failed: max integration-state error={err}")
    print(f"[sim] deterministic branch replay max error={err:.3g}")
    return err


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sim-python", required=True, help="Existing LIBERO Python, separate from OpenPI Python")
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--max-states", type=int, default=50)
    p.add_argument("--states-per-episode", type=int, default=4)
    p.add_argument("--max-t", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--fp-per-step", type=int, default=5, help="FlowDAgger refinements per step")
    p.add_argument("--unisteer-iters", type=int, default=16, help="UniSteer fixed-point iterations per step")
    p.add_argument("--exec-steps", type=int, default=10, help="steps each branch executes (open loop)")
    p.add_argument("--advance-steps", type=int, default=None,
                   help="steps the rollout advances between probed states (default: --exec-steps)")
    p.add_argument("--directions", default=",".join(CANONICAL))
    p.add_argument("--alphas", default="0.25,0.5")
    p.add_argument("--editors", default="direct,inv:frs,inv:flowdagger,inv:unisteer")
    p.add_argument("--edit-mode", choices=["offset", "replace"], default="offset")
    p.add_argument("--segment-steps", type=int, default=5,
                   help="chunk steps per segment for segmented directions such as '+x>+z'")
    p.add_argument("--pad-mode", choices=["keep_base", "zero"], default="keep_base")
    p.add_argument("--save-videos", type=int, default=2)
    p.add_argument("--no-exec", action="store_true", help="Only invert and reconstruct; omit branch displacement")
    args = p.parse_args(argv)
    for name in ("episodes", "max_states", "states_per_episode", "max_t", "batch",
                 "num_steps", "fp_per_step", "exec_steps"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.task_id < 0 or args.seed < 0 or args.save_videos < 0:
        p.error("task-id, seed and save-videos must be nonnegative")
    return args


def wire_pack(value):
    # NumPy 1.x and 2.x pickle array reconstruction through different module
    # paths. Send plain dtype/shape/bytes so either existing env can read them.
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not supported by the simulator protocol")
        return (b"pi0.ndarray.v1", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: wire_pack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(wire_pack(v) for v in value)
    return value


def wire_unpack(value):
    if isinstance(value, tuple) and len(value) == 4 and value[0] == b"pi0.ndarray.v1":
        return np.frombuffer(value[3], dtype=value[1]).reshape(value[2]).copy()
    if isinstance(value, dict):
        return {k: wire_unpack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(wire_unpack(v) for v in value)
    return value


def send(stream, obj):
    import pickle
    data = pickle.dumps(wire_pack(obj), protocol=5)
    stream.write(len(data).to_bytes(8, "little") + data)
    stream.flush()


def receive(stream):
    import pickle
    size = stream.read(8)
    if len(size) != 8:
        raise RuntimeError("Simulator process closed its pipe; inspect simulator.log")
    left = int.from_bytes(size, "little")
    data = bytearray()
    while left:
        part = stream.read(left)
        if not part:
            raise RuntimeError("Simulator response was truncated; inspect simulator.log")
        data.extend(part)
        left -= len(part)
    return wire_unpack(pickle.loads(data))  # Trusted private pipes to our own child only.


class Simulator:
    """Keep the existing NumPy 1.x LIBERO and NumPy 2.x OpenPI envs separate."""

    def __init__(self, args, out):
        import subprocess
        self.log = open(out / "simulator.log", "w")
        self.proc = subprocess.Popen(
            [args.sim_python, "-u", "-m", "rid.probe", "--sim-worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        try:
            self.info = self.call("setup", vars(args))
        except BaseException:
            self.close()
            raise

    def call(self, command, *args):
        send(self.proc.stdin, (command, args))
        ok, result = receive(self.proc.stdout)
        if not ok:
            raise RuntimeError(f"Simulator failed:\n{result}")
        return result

    def check_success(self):
        return self.call("success")

    def close(self):
        from contextlib import suppress
        try:
            if self.proc.poll() is None:
                with suppress(BrokenPipeError, OSError, RuntimeError):
                    self.call("close")
                    self.proc.wait(timeout=10)
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except __import__("subprocess").TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            with suppress(BrokenPipeError, OSError):
                self.proc.stdin.close()
            self.proc.stdout.close()
            self.log.close()


def simulator_worker():
    import sys
    import traceback
    channel = sys.stdout.buffer
    sys.stdout = sys.stderr
    env = None
    snapshots = {}
    try:
        while True:
            command, args = receive(sys.stdin.buffer)
            try:
                if command == "setup":
                    from libero.libero import benchmark
                    from libero.libero.envs import OffScreenRenderEnv
                    cfg = SimpleNamespace(**args[0])
                    suite = benchmark.get_benchmark_dict()[cfg.suite]()
                    task = suite.get_task(cfg.task_id)
                    initial = suite.get_task_init_states(cfg.task_id)
                    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(cfg.task_id),
                                             camera_heights=224, camera_widths=224,
                                             horizon=cfg.max_t + 100)
                    result = {"name": task.name, "language": task.language,
                              "init_count": len(initial), "action_execution": ACTION_EXECUTION}
                elif command == "episode":
                    seed = args[0]
                    env.seed(seed)
                    env.reset()
                    result = env.set_init_state(np.asarray(initial[seed % len(initial)]))
                    for _ in range(10):
                        result, _, _, _ = env.step([0.] * 6 + [-1.])
                    snapshots.clear()
                elif command == "snapshot":
                    result = len(snapshots)
                    snapshots[result] = snapshot(env)
                elif command == "restore":
                    restore(env, snapshots[args[0]])
                    result = None
                elif command == "release":
                    snapshots.pop(args[0])
                    result = None
                elif command == "verify":
                    result = verify_branching(env)
                elif command == "execute":
                    result = execute(env, *args)
                elif command == "execute_traj":
                    result = execute_traj(env, *args)
                elif command == "inspect_action":
                    robot = env.env.robots[0]
                    controller = robot.controller
                    site = env.sim.model.site_name2id(controller.eef_name)
                    result = dict(position=env.sim.data.site_xpos[site].copy(),
                                  rotation=env.sim.data.site_xmat[site].reshape(3, 3).copy(),
                                  gripper_qpos=env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes].copy(),
                                  input_min=controller.input_min, input_max=controller.input_max,
                                  output_min=controller.output_min, output_max=controller.output_max,
                                  control_delta=controller.use_delta,
                                  control_freq=env.env.control_freq)
                elif command == "preview_action":
                    controller = env.env.robots[0].controller
                    action = libero_action(args[0])
                    controller.update(force=True)
                    before_pos, before_ori = controller.ee_pos.copy(), controller.ee_ori_mat.copy()
                    controller.set_goal(action[:6])
                    result = dict(position=before_pos, rotation=before_ori,
                                  goal_position=controller.goal_pos.copy(),
                                  goal_rotation=controller.goal_ori.copy(),
                                  scaled_action=controller.scale_action(action[:6]))
                elif command == "scene":
                    # Read-only world-frame positions (m) for an LLM planner (vlm_planner).
                    raw, model, data = env.env, env.sim.model, env.sim.data
                    bodies = {name: data.body_xpos[bid].copy() for name, bid in raw.obj_body_id.items()}
                    sites = {}
                    for i in range(model.nsite):
                        name = model.site_id2name(i)
                        if name and "handle" in name.lower():
                            sites[name] = data.site_xpos[i].copy()
                    interest = list(getattr(raw, "obj_of_interest", []))
                    # Sub-bodies of the objects of interest (e.g. wooden_cabinet_1_cabinet_top = the top
                    # drawer, which moves as the drawer slides).
                    for i in range(model.nbody):
                        name = model.body_id2name(i)
                        if name and name not in bodies and any(name.startswith(o + "_") for o in interest) \
                                and not name.endswith(("_main", "_base", "_object")):
                            sites[name] = data.body_xpos[i].copy()
                    # Articulated joints of the objects of interest (drawer slides, door hinges, knobs).
                    joints = {}
                    for j in range(model.njnt):
                        name = model.joint_id2name(j)
                        if not name or not any(name.startswith(o + "_") for o in interest):
                            continue
                        body = model.body_id2name(int(model.jnt_bodyid[j]))
                        adr = int(model.jnt_qposadr[j])
                        joints[name] = dict(type=int(model.jnt_type[j]), qpos=float(data.qpos[adr]),
                                            range=model.jnt_range[j].copy(), axis=data.xaxis[j].copy(),
                                            anchor=data.xanchor[j].copy(), body=body,
                                            body_pos=data.body_xpos[int(model.jnt_bodyid[j])].copy())
                    result = dict(bodies=bodies, handle_sites=sites, objects_of_interest=interest,
                                  joints=joints)
                elif command == "geoms":
                    # Read-only: geoms of the bodies whose name starts with one of args[0] (world frame, m).
                    model, data = env.sim.model, env.sim.data
                    result = []
                    for g in range(model.ngeom):
                        body = model.body_id2name(int(model.geom_bodyid[g])) or ""
                        if any(body.startswith(p) for p in args[0]):
                            result.append(dict(body=body, name=model.geom_id2name(g) or "",
                                               type=int(model.geom_type[g]), pos=data.geom_xpos[g].copy(),
                                               mat=data.geom_xmat[g].reshape(3, 3).copy(),
                                               size=model.geom_size[g].copy(), rbound=float(model.geom_rbound[g]),
                                               collide=int(model.geom_contype[g]) | int(model.geom_conaffinity[g])))
                elif command == "robot_joints":
                    # Read-only: arm joint positions and limits (grasp_words scripted grasps).
                    robot, model = env.env.robots[0], env.sim.model
                    ids = [model.joint_name2id(n) for n in robot.robot_joints]
                    result = dict(names=list(robot.robot_joints),
                                  qpos=env.sim.data.qpos[robot._ref_joint_pos_indexes].copy(),
                                  range=np.array([model.jnt_range[i] for i in ids]))
                elif command == "project":
                    # Read-only: world points (m, [..., 3]) -> (row, col) in camera args[1] at args[2]x args[2] px,
                    # in robosuite's image convention (noun_routing grounding).
                    from robosuite.utils.camera_utils import (get_camera_transform_matrix,
                                                              project_points_from_world_to_camera)
                    size = int(args[2])
                    mat = get_camera_transform_matrix(env.sim, args[1], size, size)
                    result = project_points_from_world_to_camera(np.asarray(args[0], np.float64), mat, size, size)
                elif command == "contained":
                    # Read-only: LIBERO's In(object, region) for each object name in args[0], region args[1]
                    # (retarget_rl placement: "named object in basket_1_contain_region").
                    states = env.env.object_states_dict
                    region = states[args[1]]
                    result = {o: bool(region.check_contact(states[o]) and region.check_contain(states[o]))
                              for o in args[0]}
                elif command == "success":
                    result = bool(env.check_success())
                elif command == "close":
                    send(channel, (True, None))
                    return
                else:
                    raise ValueError(command)
                send(channel, (True, result))
            except Exception:
                send(channel, (False, traceback.format_exc()))
    finally:
        if env is not None:
            env.close()


def main(argv=None):
    args = parse_args(argv)
    requests = [Request(d, float(a)) for d in args.directions.split(",") for a in args.alphas.split(",")]
    if not requests or any(not np.isfinite(r.alpha) or r.alpha <= 0 for r in requests):
        raise ValueError("alphas must contain positive finite strengths")
    for r in requests:
        for part in segments(r.direction):
            action_vector(part)
    editors = build_editors(args.editors, args.edit_mode, args.pad_mode, seed=args.seed,
                            segment_steps=args.segment_steps)
    if not any(isinstance(e, InversionEditor) for e in editors):
        raise ValueError("Specify at least one inv:* editor for a noise inversion experiment")
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "probe.npz").exists():
        raise FileExistsError(f"Existing results: {out / 'probe.npz'}; use a new --out")

    env = Simulator(args, out)
    task = SimpleNamespace(**env.info)
    store = Store()
    meta = dict(args=vars(args), task=task.name, prompt=task.language, env_dim=7,
                action_execution=ACTION_EXECUTION,
                directions=list(dict.fromkeys(r.direction for r in requests)),
                alphas=sorted({r.alpha for r in requests}), editors=[e.name for e in editors],
                # OSC delta is a target offset; gain per physics step is not a
                # calibrated displacement. Leave that metric undefined.
                action_scale=None, branch_check=None)
    count = 0
    try:
        backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps, args.fp_per_step,
                                   args.unisteer_iters)
        steps = min(args.exec_steps, backend.H)
        advance = min(args.advance_steps or steps, backend.H)
        meta.update(exec_steps=steps, advance_steps=advance)
        meta.update(H=backend.H, exec_steps=steps)
        for ep in range(args.episodes):
            if count >= args.max_states:
                break
            seed = args.seed + ep
            obs = env.call("episode", seed)
            if ep == 0:
                if not args.no_exec:
                    meta["branch_check"] = env.call("verify")
                backend.check_sampler(backend.context(policy_obs(obs, task.language)))
            rng = np.random.default_rng(seed)
            t, taken = 0, 0
            while t < args.max_t and taken < args.states_per_episode and count < args.max_states:
                ctx = backend.context(policy_obs(obs, task.language))
                z = backend.sample_noise(rng)[0]
                internal = backend.denoise(ctx, z[None])[0]
                base = backend.to_env(internal, ctx.state)
                snap = snapshot(env) if not args.no_exec else None
                base_obs, base_traj = None, np.full((steps, 8), np.nan, np.float32)
                if snap is not None:
                    base_obs, _, base_traj = execute_traj(env, base[:steps])
                    restore(env, snap)
                si = store.state(episode_seed=seed, t=t, phase="rollout", z_index=0,
                                 hand=np.asarray(obs["robot0_eef_pos"]), robot_state=ctx.state,
                                 z_base=z, base_env=base, base_internal=internal,
                                 base_hand_end=(base_obs["robot0_eef_pos"] if base_obs else np.full(3, np.nan)),
                                 base_traj=base_traj,
                                 image=_small_image(ctx.obs["observation/image"]))
                # flow_inversion 1b: noise -> action -> noise. Invert the policy's own full
                # internal chunk (no padding edits), then decode the result again.
                for editor in editors:
                    if not isinstance(editor, InversionEditor):
                        continue
                    t0 = time.perf_counter()
                    z_rt = backend.invert(ctx, internal[None], editor.method)[0]
                    latency = 1e3 * (time.perf_counter() - t0)
                    a_rt = backend.to_env(backend.denoise(ctx, z_rt[None])[0], ctx.state)
                    d = backend.env_dim
                    store.roundtrip(state_idx=si, editor=editor.name, method=editor.method, z_rt=z_rt,
                                    z_mse=float(np.mean((z_rt - z) ** 2)),
                                    z_mse_act=float(np.mean((z_rt[:, :d] - z[:, :d]) ** 2)),
                                    z_mse_pad=float(np.mean((z_rt[:, d:] - z[:, d:]) ** 2)),
                                    z_cos=float(z_rt.ravel() @ z.ravel()
                                                / (np.linalg.norm(z_rt) * np.linalg.norm(z) + 1e-12)),
                                    action_mse=float(np.mean((a_rt - base) ** 2)),
                                    latency_ms=latency)
                for editor in editors:
                    reqs = requests + ([Request(NONE, 0.)] if isinstance(editor, InversionEditor) else [])
                    results = editor(backend, ctx, z, internal, base, reqs)
                    for req, result in zip(reqs, results):
                        disp, rot_disp, grip_disp = np.full(3, np.nan), np.full(3, np.nan), np.nan
                        traj = np.full((steps, 8), np.nan, np.float32)
                        if not np.isfinite(result["actions"]).all() or (
                                result["z"] is not None and not np.isfinite(result["z"]).all()):
                            raise FloatingPointError(f"Nonfinite inversion: state={si}, editor={editor.name}")
                        if snap is not None:
                            restore(env, snap)
                            video = count < args.save_videos and req.alpha == max(meta["alphas"])
                            edited, frames, traj = execute_traj(env, result["actions"][:steps], video)
                            disp, rot_disp, grip_disp = motion(edited, base_obs)
                            if video:
                                tag = editor.name.replace(":", "_")
                                _write_video(str(out / f"state{si:03d}_{tag}_{req.direction}.gif"), [frames])
                        noise = result["z"]
                        if noise is None:
                            noise = np.full_like(z, np.nan)
                        store.case(state_idx=si, editor=editor.name, direction=req.direction,
                                   alpha=req.alpha, z=noise, ref=result["ref"], actions=result["actions"],
                                   recon_mse=result["recon_mse"], clip_frac=result["clip_frac"],
                                   latency_ms=result["latency_ms"], disp=disp,
                                   rot_disp=rot_disp, grip_disp=float(grip_disp), traj=traj,
                                   grip_change=float(np.mean(np.abs(result["actions"][:, -1] - base[:, -1]))))
                    if isinstance(editor, InversionEditor):
                        floor = results[-1]
                        print(f"[round-trip state={si} {editor.name}] action_mse={floor['recon_mse']:.3g} "
                              f"noise_rms={np.sqrt(np.mean((floor['z'] - z)**2)):.3g}")
                if snap is not None:
                    restore(env, snap)
                    env.call("release", snap)
                obs, _ = execute(env, base[:advance])
                count, taken, t = count + 1, taken + 1, t + advance
                meta["n_states"] = count
                store.save(str(out / "probe.npz"), meta)
                print(f"[probe] {count}/{args.max_states} states, episode={ep}, t={t}", flush=True)
                if env.check_success():
                    break
        if count == 0:
            raise RuntimeError("No probe states collected")
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Saved {out / 'probe.npz'} ({count} states)")
    finally:
        env.close()


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--sim-worker"]:
        simulator_worker()
    else:
        main()
