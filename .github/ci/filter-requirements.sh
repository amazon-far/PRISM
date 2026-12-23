#!/usr/bin/env bash
# Derive CPU-only, Isaac-free install inputs for the smoke workflow from the
# same manifests install.sh (and Dependabot) use. The committed files are not
# edited; the derived ones go to the output directory given as $1.
#
#   torch-cpu.txt               torch/torchvision/torchaudio at the lock's versions,
#                               with the +cu128 local tag swapped for +cpu.
#   simulation-lock-cpu.txt     simulation-lock.txt without isaacsim*/isaaclab*/
#                               omniverse* pins, and torch* rewritten to +cpu.
#   no-isaac-overrides.txt      a uv override that drops simulation.txt's
#                               `isaacsim[all,extscache]` requirement (uv removes
#                               a requirement whose override marker is never true).
#
# Isaac Sim / Isaac Lab need an NVIDIA RTX GPU and tens of GB of wheels, so
# GitHub-hosted runners can't install them; install.sh's `-e IsaacLab` is
# omitted for the same reason.
set -euo pipefail
out=${1:?usage: filter-requirements.sh OUTPUT_DIR}
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$out"
sed -E \
  -e '/^(isaacsim|isaaclab|omniverse)/d' \
  -e 's/^(torch|torchvision|torchaudio)==([^+]+)\+cu128$/\1==\2+cpu/' \
  "$root/requirements/simulation-lock.txt" >"$out/simulation-lock-cpu.txt"
grep -E '^(torch|torchvision|torchaudio)==[^+]+\+cpu$' "$out/simulation-lock-cpu.txt" >"$out/torch-cpu.txt"
if [[ $(wc -l <"$out/torch-cpu.txt") -ne 3 ]]; then
  echo "expected torch, torchvision and torchaudio +cu128 pins in simulation-lock.txt" >&2
  exit 1
fi
echo 'isaacsim ; sys_platform == "never"' >"$out/no-isaac-overrides.txt"
if grep -qiE '^(isaacsim|isaaclab|omniverse)' "$out/simulation-lock-cpu.txt"; then
  echo "Isaac packages left in the filtered lock" >&2
  exit 1
fi
echo "Filtered lock: $(grep -c '==' "$out/simulation-lock-cpu.txt") pins"
cat "$out/torch-cpu.txt"
