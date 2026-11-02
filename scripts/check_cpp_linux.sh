#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$project_root/scripts/verify_sources.py"
cmake -S "$project_root" -B "$project_root/build/rs-check" \
  -DCMAKE_BUILD_TYPE=Release -DREBOTRS_CHECK_ONLY=ON \
  -DMOTORBRIDGE_CPP_BUILD_EXAMPLES=OFF
cmake --build "$project_root/build/rs-check" --parallel 2
echo 'C++ objects compiled. ABI linkage and robot/Jetson operation have NOT been tested.'
