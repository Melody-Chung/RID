#!/usr/bin/env bash
# flow_inversion end to end: 1a (collect + analyze), 1b (analyze the same probe), 1c (transfer).
# Options are passed to every step, e.g. --gpu 0 or --suite libero_goal --task-id 3.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/run_1a_action_roundtrip.sh" "$@"
bash "$HERE/run_1b_noise_roundtrip.sh" "$@"
bash "$HERE/run_1c_unseen_state.sh" "$@"
