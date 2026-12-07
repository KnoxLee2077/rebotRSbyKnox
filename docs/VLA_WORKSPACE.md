# rebotRS VLA / ACT 可观测闭环与干净空间领航（20261207-02 Rev.1）

## 1. 现役文件速查（零新增 C++ / 零新增 Rust）

| 层级 | 文件 | 职责 |
|---|---|---|
| L1 | `utils/ik_geometry.py` | `FingerGeom` + `extract_required_gripper_geom`（缺键或非法值上电前 fail-closed） |
| L2 | `utils/rt_backend.py` & `cpp_core/` | 500 Hz `RtLoopCore`、`lookup_q_meas`、`schedule_swap`、`swap_stats()`（零改动复用） |
| L3 | `utils/smolvla_client.py` | 7D 契约、`compute_grid_aligned_shift`、原字节 JPEG 透传/直发、`horizon_divergence_rad`、可选 Keep-Alive |
| L4 | `utils/smolvla_hybrid_flow.py` | 四阶段编排、安全盾、`SmolVlaLiveOrchestrator`、`_AsyncChunkLogger` 后台异步日志 |
| L5 | `tools/init_vla_workspace.py` | 初始化 `ext4` 热工作区与 `ntfs3` 冷区、安全打包旧 `Log/`（遇错中止不删原目录） |
| L5 | `scripts/analysis/generate_placement_plan.py` | 两轮轮转 45+35 计划表（7 格×(9 `train` + 1 `val_in_dist`) + G5/G9 `val_holdout` + 四方向恢复） |
| L5 | `scripts/analysis/export_lerobot_dataset.py` | 导出 `train` / `val_in_dist` / `val_holdout` LeRobot v3.0（单腕部 `320x240 center` 30 Hz） |
| L5 | `tools/teleop_collect.py` | 主从遥操作采集（`--workspace-dir` 热区覆写、缺夹爪键 fail-closed） |
| L5 | `tools/train_smolvla.py` & `tools/colab_smolvla_kit.py` | `act` / `smolvla` 统一 `16-8-4` 训练（严格 `split_filter=="train"` 白名单）与自包含 `.tar` |
| L5 | `tools/eval_vla_offline.py` | `eval-episodes`（相对静止基线 `step1/8/16` 误差 + 闭爪帧差）与 `replay-chunks`（原字节 JPEG 校验重放） |
| L5 | `tools/smolvla_server.py` & `tools/smolvla_live.py` | 服务端（`hold`/`drift` mock、ACT FP32、SmolVLA bf16）与真机客户端（`--empty-grasp-margin-rad`、`--chunk-log`） |

---

## 2. 热冷双层干净空间与 NTFS `chkdsk` 操作顺序

| 区域 | 路径 | 文件系统 | 用途与硬红线 |
|---|---|---|---|
| **热工作区** | `/home/knox/vla_workspace/` | 原生 **`ext4`** | `episodes_hot/`、`lerobot_v3/{train,val_in_dist,val_holdout}/`、`checkpoints/`、`eval_logs/`、`plans/`；统一可用空间下限 **`>= 8.0 GB`** |
| **冷归档区** | `/mnt/rebot/vla_archive/{bundles,legacy_logs}/` | `ntfs3` | 仅顺序写单个大 `.tar`（避免 MFT 碎片） |
| **模型大缓存** | `/mnt/rebot/vla_cache/{hf,torch}/` | `ntfs3` | 只读缓存（`HF_HOME` / `TORCH_HOME`） |

> **⚠️ Windows `chkdsk` 顺序提醒**：`DevArm/Log/handeye` 存在过 NTFS MFT `EINVAL` 坏块记录。
> 1. 日常开发、Git 推送与热区采集**完全不依赖**旧 `Log/` 清理，直接用 `/home/knox/vla_workspace/` 即可；
> 2. 只有需要释放 `DevArm/Log/` 的 `3.6 GB` 时，**先在 Windows 下对 `/mnt/rebot` 跑完 `chkdsk /f`**，再回 Ubuntu 运行 `--archive-legacy-devarm-log`；遇任何读错会立即中止并删除 `.tar.tmp`，绝不删原目录。

---

## 3. `16-8-4` 同尺时间锚定时序与逐块日志字段字典

```text
t_exp 拍帧 ──[推理 T_inf]──► t_swap = perf + 0.018s
                           ──► grid_idx = round((t_swap - t_grid0) * 30), s_obs = round((t_exp - t_grid0) * 30)
                           ──► k_shift = max(0, grid_idx - s_obs)
                           ──► avail_cap = chunk_len - horizon_steps (16 - 8 = 8), shift_cap = min(4, avail_cap) = 4
                           ──► 若 k_shift > 4 → 整块拒批 (latency_shift_exceeded)，绝不静默截断
                           ──► 否则 add_chunk(grid_idx, actions[k_shift:]) → 安全盾 → schedule_swap → 异步写盘 → 补睡 max(0, 133.3ms - work_ms)
```

- **`chunk_trace.jsonl` 每拍关键字段**（无论过盾或拒批都会落盘，JPEG 原字节保存在 `<stem>_frames/ep<E>_cyc<C>.jpg`）：
  - `wrist_jpeg_filename` / `wrist_jpeg_relpath` / `wrist_jpeg_sha256`（实际发往服务端的质量 88 JPEG 原字节与校验哈希）
  - `t_exp_mono`、`t_swap_mono`、`grid_idx`、`s_obs`、`k_shift`
  - `q_meas`（6 轴曝光反查关节）、`grip_pos`（`J7`）、`raw_actions`（`16x7` 原始输出）、`exec_horizon`（`8x7` 送盾轨迹）
  - `ensemble_divergence_max_rad`（只读块间分歧统计）、`shield_accepted`、`shield_reason`、`shield_details`、`swap_gen`
  - `timing_ms`（10 项）：`frame_ms`、`infer_client_ms`、`infer_server_ms`、`traj_ms`、`shield_ms`、`swap_ms`、`log_enqueue_ms`、`cycle_work_ms`、`sleep_ms`、`cycle_total_ms`

---

## 4. 阶段 0 ~ 阶段 6 复制即跑命令单

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
VLA_PY=/home/knox/miniforge3/envs/rebot-vla/bin/python
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp
WS=/home/knox/vla_workspace
```

### 阶段 0：初始化工作区、预下载 ResNet18、生成两轮计划表
```bash
# 1. 初始化 ext4 热区 & 冷区（先不归档旧 Log）
"$PY" "$ROOT/tools/init_vla_workspace.py"

# 2. 预下载 ACT ResNet18 ImageNet 权重到冷缓存（仅需联网一次）
TORCH_HOME=/mnt/rebot/vla_cache/torch "$VLA_PY" -c \
  "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1); print('RESNET18_CACHED_OK')"

# 3. 生成两轮轮转 45+35 采集计划（7 训练格×(9 train + 1 val_in_dist) + G5/G9×5 val_holdout）
"$PY" "$DEV/scripts/analysis/generate_placement_plan.py" \
  --in-dist-per-train-cell 1 --schedule-order two_round \
  --out "$WS/plans/plan_80_two_round.json"
```

### 阶段 1：两轮轮转遥操作采集与分段导出
```bash
# 采集（先采第一轮 45 条过阶段 2~3，再补第二轮 35 条；示教纪律：直下-居中-闭爪-保持 0.5s 再按 Y）
"$PY" "$ROOT/tools/teleop_collect.py" --live \
  --workspace-dir "$WS" --plan "$WS/plans/plan_80_two_round.json"

# 分别导出 train / val_in_dist / val_holdout（注意 --no-global --wrist-size 320x240 --fps 30）
for SP in train val_in_dist val_holdout; do
  "$VLA_PY" "$DEV/scripts/analysis/export_lerobot_dataset.py" \
    --input "$WS/episodes_hot" --out "$WS/lerobot_v3/$SP" \
    --split "$SP" --no-global --wrist-size 320x240 --fps 30 --overwrite
done
```

### 阶段 2：本机 4060 训 ACT（先冒烟，后正式训练；按阶段 3 留出集选 ckpt）
```bash
# 冒烟（仅冒烟可加 --act-scratch-backbone）
"$VLA_PY" "$ROOT/tools/train_smolvla.py" \
  --policy-type act --profile local_smoke --chunk-size 16 --no-global \
  --act-scratch-backbone --dataset-dir "$WS/lerobot_v3/train" --output-dir "$WS/checkpoints/act_smoke"

# 正式训练（不用 --act-scratch-backbone，用预下载 ResNet18 权重；每 2000 步保存 ckpt）
"$VLA_PY" "$ROOT/tools/train_smolvla.py" \
  --policy-type act --profile local_act --chunk-size 16 --no-global \
  --torch-home /mnt/rebot/vla_cache/torch \
  --dataset-dir "$WS/lerobot_v3/train" --output-dir "$WS/checkpoints/act_r1_16_8_4"
```

### 阶段 3：上真机前四项离线把关
```bash
# 开推理服务端（指定待选 checkpoint）
"$VLA_PY" "$ROOT/tools/smolvla_server.py" \
  --policy-type act --checkpoint "$WS/checkpoints/act_r1_16_8_4/checkpoints/012000/pretrained_model"

# 另开终端跑 3 项离线评估 + 1 项示教过盾回放
"$PY" "$ROOT/tools/eval_vla_offline.py" eval-episodes --input "$WS/episodes_hot" --split train --no-global
"$PY" "$ROOT/tools/eval_vla_offline.py" eval-episodes --input "$WS/episodes_hot" --split val_in_dist --no-global
"$PY" "$ROOT/tools/eval_vla_offline.py" eval-episodes --input "$WS/episodes_hot" --split val_holdout --no-global
"$PY" "$ROOT/tools/smolvla_live.py" --replay-episode <某条train或val_in_dist示教目录>
```

### 阶段 4：真机分级灰度（A 原地 `hold` → B 单格 5 把 → C 7 格×3 → D G5/G9×5）
```bash
# Stage 4A（有支撑纯验时序：hold mock 原地不动，确认 swap_missed==0 && latency_shift_rejects==0）
"$VLA_PY" "$ROOT/tools/smolvla_server.py" --mock-policy --mock-mode hold --mock-chunk-size 16
"$PY" "$ROOT/tools/smolvla_live.py" --live --vel-scale 0.35 \
  --empty-grasp-margin-rad <阶段0实测值> --workspace-dir "$WS" --max-episodes 1

# Stage 4B~4D（切真 ACT ckpt）
"$VLA_PY" "$ROOT/tools/smolvla_server.py" --policy-type act --checkpoint <阶段3选出的最优ckpt>
"$PY" "$ROOT/tools/smolvla_live.py" --live --vel-scale 0.35 \
  --empty-grasp-margin-rad <阶段0实测值> --workspace-dir "$WS" --max-episodes 5

# 事后原字节逐块重放对齐（复现真机现场任何异常拍）
"$PY" "$ROOT/tools/eval_vla_offline.py" replay-chunks --chunk-log "$WS/eval_logs/chunk_trace_<stamp>.jsonl"
```

---

## 5. 失败归因速查表（阶段 5 单变量迭代）

| 现象 | 首查证据 | 典型根因与对策 |
|---|---|---|
| `pipeline_mismatch_suspected == true`（训练集不明显优于静止基线） | `eval-episodes --split train` | 图像 BGR/RGB 或 crop/ROI 契约不一致，先修链路，严禁盲目加数据 |
| `val_in_dist` 误差大、抓手进近偏心 | `step1/8/16` 与 `eval_logs/` 帧图 | 检查示教轨迹一致性、Stage 0 交接偏差，或补该格恢复样本 |
| 闭早 / 闭晚 / 不闭 | `grip_close_frame_err`、`empty_grasp_margin_rad` | 核对 `--empty-grasp-margin-rad` 阶段 0 实测值与示教闭爪后保持 0.5 s 纪律 |
| 离线好但真机差 / 顿挫 | `chunk_trace.jsonl` `timing_ms` + `swap_missed` + `replay-chunks` | 用 `replay-chunks` 复现原字节输出；看 `k_shift` / `latency_shift_rejects` / 灯光变化 |
| `val_in_dist` 好但 `val_holdout` 差 | `val_holdout` 误差对比 | ACT 跨格泛化不足：补中间格或打包 `.tar` 赴 Colab 训 SmolVLA |
