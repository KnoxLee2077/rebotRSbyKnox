# Geometrically Constrained VLA Pick-and-Insert (`papers/vla_pick_insert/`)

Isolated research and experiment package for the IEEE manuscript:
*Geometrically Constrained Vision-Language-Action Manipulation with Partial-Retreat Recovery for Robotic Pick-and-Insert*.

## Architectural Boundaries

1. **Unidirectional dependency (`papers -> main repo`)**: Code under `papers/vla_pick_insert/` calls the shared control, planning, perception, and calibration primitives in `reference/reBot-DevArm-Grasp/` and `tools/`. The main repository (`reference/`, `tools/`, `scripts/`) MUST NEVER import `papers` (enforced via AST in `tests/test_layering.py::LayeringTests::test_main_repo_never_imports_papers`).
2. **No modification of `default.yaml`**: All paper-specific overrides (`control_hz: 30.0`, `horizon_steps: 16`, `exec_steps: 8`, `replan_steps: 4`, Stage-1 whole-chunk rejection) live in `papers/vla_pick_insert/configs/*.yaml` and are merged in memory via `configs/loader.py`.
3. **Strict dual-environment isolation**:
   - Control-side modules (`configs/`, `policies/`, `runners/`, `eval/`) run in `/home/knox/miniforge3/envs/rebot/bin/python` and MUST NEVER import `torch`, `lerobot`, or `transformers`.
   - Neural policy inference (`SmolVLA` and `ACT`) runs in `/home/knox/miniforge3/envs/rebot-vla/bin/python` via `tools/smolvla_server.py --policy-type {smolvla,act}` over loopback HTTP (`127.0.0.1`).
4. **Large artifacts stay outside `papers/`**:
   - Datasets & checkpoints: `/mnt/rebot/datasets/paper_vla_pick_insert/`
   - Rollout logs & traces: `/mnt/rebot/rebotRS/Log/paper_vla_pick_insert/`
   - Manuscript (`manuscript/`, gitignored via `/papers/*/manuscript/`)

## Roadmap (P0–P3)

- **P0 (Done)**: Directory skeleton, unidirectional AST & pytest collection gates, `30 Hz / H=16 / H_exec=8` config overrides, manuscript migration & whole-chunk rejection terminology sync.
- **P1 (Done)**: L3 `plan_optical_axis_retreat_pose` (`azimuth_blend=0.0`) in `base_frame_grasp.py`, `PartialRetreatController`, `BlindRollbackController`, and Algorithm 1 `PickAndInsertOrchestrator`.
- **P2 (Done)**: `--policy-type {smolvla,act}` in `tools/smolvla_server.py`, Task 1/2/Ablation runners (`--dry-run-sim` offline verified), `eval/` metrics aggregator, LaTeX table exporter (refuses synthetic tables unless `--allow-synthetic`), vector figure generator, and offline unit tests.
- **P3 (Pending Hardware)**: Leader-follower data collection, Colab training, and real-robot evaluation on ReBot-Arm RS.

## Key Commands

```bash
# 1. Offline verification (control env)
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q papers/vla_pick_insert/tests/test_pick_insert_paper.py

# 2. Policy microservice (rebot-vla env)
/home/knox/miniforge3/envs/rebot-vla/bin/python tools/smolvla_server.py --selftest
/home/knox/miniforge3/envs/rebot-vla/bin/python tools/smolvla_server.py --policy-type act --checkpoint <path>

# 3. Synthetic dry-run pipeline (for offline code verification only; never submit synthetic tables)
/home/knox/miniforge3/envs/rebot/bin/python papers/vla_pick_insert/runners/run_task1_pen_grid.py --dry-run-sim --out-dir /tmp/vla_dry
/home/knox/miniforge3/envs/rebot/bin/python papers/vla_pick_insert/runners/run_task2_peg_ladder.py --dry-run-sim --out-dir /tmp/vla_dry
/home/knox/miniforge3/envs/rebot/bin/python papers/vla_pick_insert/runners/run_ablation_suite.py --dry-run-sim --out-dir /tmp/vla_dry
/home/knox/miniforge3/envs/rebot/bin/python papers/vla_pick_insert/eval/aggregate_metrics.py --trials-dir /tmp/vla_dry --out-dir /tmp/vla_dry_summary
/home/knox/miniforge3/envs/rebot/bin/python papers/vla_pick_insert/eval/plot_figures.py --out-dir papers/vla_pick_insert/manuscript/figs
```
