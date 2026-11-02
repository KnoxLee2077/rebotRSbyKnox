#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(uname -s)" != Linux ]]; then
  echo 'Build on Linux / Jetson Linux / Ubuntu WSL.' >&2
  exit 1
fi
for tool in python3 cargo cmake c++; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Missing $tool. See docs/Linux-Jetson.md." >&2
    exit 1
  fi
done

python3 "$project_root/scripts/verify_sources.py"
# Default to 2 jobs to limit memory consumption on smaller Jetson devices.
build_jobs="${REBOTDM_BUILD_JOBS:-2}"
if ! [[ "$build_jobs" =~ ^[1-9][0-9]*$ ]]; then
  echo 'REBOTDM_BUILD_JOBS must be a positive integer.' >&2
  exit 1
fi
cargo build --manifest-path "$project_root/third_party/motorbridge/Cargo.toml" \
  --target-dir "$project_root/build/rust" --release --locked -p motor_abi -j "$build_jobs"
cmake -S "$project_root" -B "$project_root/build/cpp" \
  -DCMAKE_BUILD_TYPE=Release \
  -DMOTORBRIDGE_ABI_LIBRARY="$project_root/build/rust/release/libmotor_abi.so" \
  -DMOTORBRIDGE_CPP_BUILD_EXAMPLES=OFF
cmake --build "$project_root/build/cpp" --parallel "$build_jobs"
(cd "$project_root/build/cpp" && ctest --output-on-failure)
echo "Built: $project_root/build/cpp/bin/rebotdm_sdk_info"
