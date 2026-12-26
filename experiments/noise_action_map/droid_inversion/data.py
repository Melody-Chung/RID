"""droid_inversion S0: for the 184 noise_diversity frames, the logged action chunk (H=15: joint velocity 7 + gripper position 1, from the
RLDS action_dict) and the observation 8 steps later (same episode), read with the protobuf-only reader of noise_diversity.

    python -m experiments.noise_action_map.droid_inversion.data --rlds .local/data/droid_100_rlds \
        --frames runs/policy_modes/noise_diversity/finetuned/frames.npz --out runs/noise_action_map/droid_inversion/chunks.npz
"""

import argparse
import glob

import numpy as np

from rid.droid_data import episode, records

H, NEXT = 15, 8


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rlds", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import cv2
    from openpi_client import image_tools
    F = np.load(a.frames)
    want = {}
    for i, (ep, t) in enumerate(zip(F["episode"], F["t"])):
        want.setdefault(int(ep), []).append((i, int(t)))
    N = len(F["t"])
    act = np.zeros((N, H, 8)); act_len = np.zeros(N, int)
    nfront = np.zeros((N, 224, 224, 3), np.uint8); nwrist = np.zeros_like(nfront)
    njoint = np.zeros((N, 7)); ngrip = np.zeros((N, 1)); nvalid = np.zeros(N, bool)
    check = []
    ep_i = 0
    for f in sorted(glob.glob(f"{a.rlds}/*.tfrecord*")):
        for raw in records(f):
            if ep_i in want:
                e = episode(raw)
                T = len(e["steps/is_first"])
                q = e["steps/observation/joint_position"].reshape(T, 7)
                g = e["steps/observation/gripper_position"].reshape(T, 1)
                jv = e["steps/action_dict/joint_velocity"].reshape(T, 7)
                ga = e["steps/action_dict/gripper_position"].reshape(T, 1)
                for i, t in want[ep_i]:
                    check.append(float(np.abs(q[t] - F["joint"][i]).max()))     # same frame as noise_diversity?
                    n = min(H, T - t)
                    act[i, :n] = np.concatenate([jv[t:t + n], ga[t:t + n]], 1)
                    act_len[i] = n
                    if t + NEXT < T:
                        u = t + NEXT
                        imgs = [image_tools.resize_with_pad(cv2.imdecode(np.frombuffer(e[k][u], np.uint8),
                                                                         cv2.IMREAD_COLOR)[:, :, ::-1], 224, 224)
                                for k in ("steps/observation/exterior_image_1_left", "steps/observation/wrist_image_left")]
                        nfront[i], nwrist[i] = imgs
                        njoint[i], ngrip[i], nvalid[i] = q[u], g[u], True
            ep_i += 1
    print(f"[droid_inversion] frames {N}, full chunks {(act_len == H).sum()}, next frames {nvalid.sum()}, "
          f"max joint mismatch vs noise_diversity {max(check):.2e} (n={len(check)})")
    assert len(check) == N and max(check) < 1e-6, "episode indexing does not match noise_diversity"
    # the logged velocity of the first 8 steps must equal noise_diversity's logged_jv
    print(f"[droid_inversion] logged_jv agreement {np.abs(act[:, :8, :7] - F['logged_jv']).max():.2e}")
    np.savez_compressed(a.out, act=act, act_len=act_len, next_front=nfront, next_wrist=nwrist, next_joint=njoint,
                        next_gripper=ngrip, next_valid=nvalid)


if __name__ == "__main__":
    main()
