#!/usr/bin/env bash
# Copy the shareable part of a run (summary*.md, PNG, JSON) from the gitignored runs/ into the committed results/.
# Raw data (*.npz), GIFs, logs and simulator caches stay local. Machine paths are removed from the text files.
#   bash scripts/export_results.sh runs/mapper_vs_frs/hybrid_gripper/report results/mapper_vs_frs/hybrid_gripper
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# -eq 2 && "$1" != -h && "$1" != --help ]] || { sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }
src="${1%/}"; dst="${2%/}"; count=0
[[ -d "$src" ]] || { echo "No such run: $src" >&2; exit 1; }
while IFS= read -r -d '' f; do
  rel="${f#"$src"/}"
  case "$rel" in *numba-cache/*|*matplotlib-cache/*|*libero-config/*) continue ;; esac
  mkdir -p "$dst/$(dirname "$rel")"; cp -p "$f" "$dst/$rel"; count=$((count + 1))
done < <(find "$src/" -type f \( -name '*.md' -o -name '*.png' -o -name '*.json' \) -print0)
find "$dst" -type f \( -name '*.md' -o -name '*.json' \) -print0 | xargs -0 -r sed -i -e "s|$ROOT/||g" -e "s|$ROOT|.|g" -e "s|$HOME|~|g"
echo "Copied $count files to $dst ($(du -sh "$dst" | cut -f1))"
