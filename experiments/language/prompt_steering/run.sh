#!/usr/bin/env bash
# A: does changing the prompt change the primitive?  B: a VLM's correction, executed directly or through inverted noise.
# C: what is needed to reproduce the correction?  D: swap the object noun.  E: reuse of an inverted correction.
# B needs a VLM login (docs/INSTALL.md).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../../scripts/common.sh"
R=runs/language/prompt_steering; M=experiments.language.prompt_steering; S="--suite libero_90"
launch $M.prompt_prims --out $R/A_prompt_words_pilot --probe "$MAPPER" $S --task-ids 58 --max-t 24 --batch 8 --train-seeds 100 --test-seeds 101
B=(--probe "$MAPPER" $S --task-ids 58 --batch 8 --max-t 400 --max-llm-calls 60)
launch $M.invert_demo --out $R/B_direct  --arm direct "${B[@]}" --seed 100 --episodes 1
launch $M.invert_demo --out $R/B_direct3 --arm direct "${B[@]}" --seed 101 --episodes 2
launch $M.invert_demo --out $R/B_inv --arm inv --sigma-exec 0.3 "${B[@]}" --seed 100 --episodes 3
CHUNKS=$R/B_direct,$R/B_direct3,$R/B_inv
launch $M.compare --out $R/C_compare --probe "$MAPPER" --chunks $CHUNKS --max-chunks 200
D=(--probe "$MAPPER" $S --task-ids 58,46 --batch 8)
launch $M.noun_swap --out $R/D_noun "${D[@]}" --max-t 200
launch $M.noun_swap --out $R/D_noun_pi0_aim "${D[@]}" --skip-closed
launch $M.noun_swap --checkpoint "$PI05_CHECKPOINT" --out $R/D_noun_pi05b "${D[@]}" --max-t 200
launch $M.reuse --out $R/E_reuse --probe "$MAPPER" --chunks $CHUNKS
