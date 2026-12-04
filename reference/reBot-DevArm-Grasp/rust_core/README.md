# rust_core — L1 Rust numeric kernels (task book 20261129-03)

Cargo workspace with two crates:

- `crates/rebot_rust_core` — PyO3/maturin extension `_rebot_rust_core`
  (`0.3.0`, ABI 1): scene_3d voxel/ESDF + RGB-D mesh packer, temporal median,
  neighbor support filter, backprojection, place_plan surface grid kernels,
  20261130-03 T4 kernels (`build_planning_tristate_grid_core`,
  `obb_grid_counts_batch`, `place_evaluate_yaws_batch`, `trimmed_icp_rigid`,
  `nbv_visibility_gain_batch`), and 2026-12-02 Batch 3 kernels
  (`container_rim`: `inspect_in_hand_object_core`/`fit_cylinder_rim_core`/
  `fit_rim_locked_radius_core`; `scene3d`: `symmetric_nn_stats_core`/
  `occ_connected_components_stats_core`; `tristate_voxel`:
  `PersistentWorldMapCore`).
- `crates/rebot_estop_guard` — `rebot-estop-guard` offline binary prototype
  (evdev Ctrl+Space -> UDP forward + heartbeat diagnostics). L2: only ever
  launched by L5 check scripts, never a system service.

Build (toolchain pinned by `rust-toolchain.toml`, Rust 1.100.1):

```bash
export RUSTUP_HOME=/mnt/rebot/.rust/rustup CARGO_HOME=/mnt/rebot/.rust/cargo
export PATH="$CARGO_HOME/bin:$PATH"
cargo test --locked --workspace   # .cargo/config.toml [env] points PYO3_PYTHON
                                  # at the rebot env interpreter + LD_LIBRARY_PATH
cargo build --locked --release -p rebot_estop_guard
maturin build --locked --release --interpreter <python> \
  --manifest-path crates/rebot_rust_core/Cargo.toml \
  --features pyo3/extension-module --out <wheel-dir>
```

Python side imports go through the lazy facade `rust_core/__init__.py`
(`require_rust_core()` validates ABI/API version and required exports).
Defaults are OFF everywhere; production dispatch is gated per task book §0.2
(T1/T2 offline prototype first — the 20261129-02 mesh contract does not yet
meet the two-week stability rule).
