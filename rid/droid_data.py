"""noise_diversity S1: read RLDS droid_100 without TensorFlow, pick states, calibrate joint velocity and check Panda FK.

Usage: python -m rid.droid_data --rlds .local/data/droid_100_rlds --out runs/policy_modes/noise_diversity/finetuned
Outputs: frames.npz (front, wrist 224x224 uint8, joint (7), gripper (1), prompt, episode, t, logged joint velocity
(8 steps), logged cartesian (9 steps)), calib.json (per-joint velocity->delta scale, FK error).
"""

import argparse
import glob
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

H_EXEC = 8


def _example_cls():
    fdp = descriptor_pb2.FileDescriptorProto(name="ex15.proto", package="ex15", syntax="proto3")
    T = descriptor_pb2.FieldDescriptorProto
    def msg(name, fields, nested=None, map_entry=False):
        m = fdp.message_type.add() if nested is None else nested.nested_type.add()
        m.name = name
        if map_entry:
            m.options.map_entry = True
        for num, (fname, ftype, label, tname) in enumerate(fields, 1):
            f = m.field.add(name=fname, number=num, type=ftype, label=label)
            if tname:
                f.type_name = tname
        return m
    R, O = T.LABEL_REPEATED, T.LABEL_OPTIONAL
    msg("BytesList", [("value", T.TYPE_BYTES, R, None)])
    msg("FloatList", [("value", T.TYPE_FLOAT, R, None)])
    msg("Int64List", [("value", T.TYPE_INT64, R, None)])
    feat = msg("Feature", [("bytes_list", T.TYPE_MESSAGE, O, ".ex15.BytesList"),
                           ("float_list", T.TYPE_MESSAGE, O, ".ex15.FloatList"),
                           ("int64_list", T.TYPE_MESSAGE, O, ".ex15.Int64List")])
    feats = msg("Features", [("feature", T.TYPE_MESSAGE, R, ".ex15.Features.FeatureEntry")])
    msg("FeatureEntry", [("key", T.TYPE_STRING, O, None), ("value", T.TYPE_MESSAGE, O, ".ex15.Feature")],
        nested=feats, map_entry=True)
    msg("Example", [("features", T.TYPE_MESSAGE, O, ".ex15.Features")])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("ex15.Example"))


Example = _example_cls()


def records(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            n = struct.unpack("<Q", head[:8])[0]
            data = f.read(n)
            f.read(4)
            yield data


def episode(raw):
    ex = Example.FromString(raw)
    out = {}
    for k, v in ex.features.feature.items():
        if v.HasField("float_list"):
            out[k] = np.asarray(v.float_list.value, np.float64)
        elif v.HasField("int64_list"):
            out[k] = np.asarray(v.int64_list.value)
        else:
            out[k] = list(v.bytes_list.value)
    return out


# Franka Panda, modified DH (Craig); flange + tool offset along the last z axis is fitted.
DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]


def fk(q, tool=0.107 + 0.1034):
    """q (..., 7) -> end-effector position (..., 3) in m."""
    q = np.asarray(q, np.float64)
    shp = q.shape[:-1]
    q = q.reshape(-1, 7)
    T = np.tile(np.eye(4), (len(q), 1, 1))
    for i, (a, d, al) in enumerate(DH):
        ct, st = np.cos(q[:, i]), np.sin(q[:, i])
        ca, sa = np.cos(al), np.sin(al)
        A = np.zeros((len(q), 4, 4))
        A[:, 0, 0], A[:, 0, 1], A[:, 0, 3] = ct, -st, a
        A[:, 1, 0], A[:, 1, 1], A[:, 1, 2], A[:, 1, 3] = st * ca, ct * ca, -sa, -sa * d
        A[:, 2, 0], A[:, 2, 1], A[:, 2, 2], A[:, 2, 3] = st * sa, ct * sa, ca, ca * d
        A[:, 3, 3] = 1
        T = T @ A
    p = T[:, :3, 3] + tool * T[:, :3, 2]
    return p.reshape(shp + (3,))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rlds", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-episode", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from openpi_client import image_tools
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ("front", "wrist", "joint", "gripper", "prompt", "episode", "t", "logged_jv", "logged_cart",
                            "logged_jpos")}
    dq_all, jv_all, cart_all, q_all = [], [], [], []
    ep_i = 0
    for f in sorted(glob.glob(f"{a.rlds}/*.tfrecord*")):
        for raw in records(f):
            e = episode(raw)
            T = len(e["steps/is_first"])
            q = e["steps/observation/joint_position"].reshape(T, 7)
            jv = e["steps/action_dict/joint_velocity"].reshape(T, 7)
            g = e["steps/observation/gripper_position"].reshape(T, 1)
            cart = e["steps/observation/cartesian_position"].reshape(T, 6)
            dq_all.append(q[1:] - q[:-1]); jv_all.append(jv[:-1]); cart_all.append(cart); q_all.append(q)
            prompts = [e.get(f"steps/language_instruction{s}", [b""])[0].decode() for s in ("", "_2", "_3")]
            prompt = next((s for s in prompts if s.strip()), "")
            if prompt and T > 2 * H_EXEC + 10:
                lo, hi = int(0.05 * T), T - H_EXEC - 1
                for t in sorted(rng.choice(np.arange(lo, hi), a.per_episode, replace=False)):
                    imgs = []
                    for key in ("steps/observation/exterior_image_1_left", "steps/observation/wrist_image_left"):
                        im = cv2.imdecode(np.frombuffer(e[key][t], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                        imgs.append(image_tools.resize_with_pad(im, 224, 224))
                    rows["front"].append(imgs[0]); rows["wrist"].append(imgs[1])
                    rows["joint"].append(q[t]); rows["gripper"].append(g[t]); rows["prompt"].append(prompt)
                    rows["episode"].append(ep_i); rows["t"].append(t)
                    rows["logged_jv"].append(jv[t:t + H_EXEC]); rows["logged_cart"].append(cart[t:t + H_EXEC + 1, :3])
                    rows["logged_jpos"].append(q[t:t + H_EXEC + 1])
            ep_i += 1
        print(f"[droid_data] {f.split('/')[-1]}: episodes so far {ep_i}, states {len(rows['t'])}", flush=True)
    dq, jv = np.concatenate(dq_all), np.concatenate(jv_all)
    # per-joint scale: joint delta per step = scale * commanded velocity (least squares through 0)
    scale = (dq * jv).sum(0) / (jv * jv).sum(0)
    r2 = 1 - ((dq - jv * scale) ** 2).sum(0) / ((dq - dq.mean(0)) ** 2).sum(0)
    # FK check against the logged cartesian position; fit the tool length
    Q, C = np.concatenate(q_all)[::5], np.concatenate(cart_all)[::5, :3]
    best = min(((np.linalg.norm(fk(Q, tl) - C, axis=1).mean(), tl) for tl in np.arange(0.10, 0.30, 0.001)))
    calib = dict(jv_scale=scale.tolist(), jv_r2=r2.tolist(), fk_tool=float(best[1]), fk_mean_err_cm=float(best[0] * 100),
                 n_episodes=ep_i, n_states=len(rows["t"]))
    json.dump(calib, open(out / "calib.json", "w"), indent=2)
    np.savez_compressed(out / "frames.npz", **{k: np.stack(v) if k != "prompt" else np.array(v) for k, v in rows.items()})
    print(json.dumps(calib, indent=2))


if __name__ == "__main__":
    main()
