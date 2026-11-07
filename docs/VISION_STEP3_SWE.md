# Vision Step 3 — SWE 任务书（双轨：可立即代码 + 实采补强）

**仓库**：`/mnt/rebot/rebotRS`（`~/rebotRS`；Windows `D:\rebotRS`）  
**分支**：`codex/rebot-dm`  
**基线 HEAD**：`94216d2`（工作区另有未提交改动，见下）  
**核对日**：2026-11-03 21:10 CST（卷已挂 `/mnt/rebot`，`mnt-rebot.mount` active+enabled，Options 含 `force`）  
**前置文档**：`docs/VISION_STEP2_SWE.md` §12（Phase B 评估 + MISSING）、`docs/VISION_SELECT.md`、`AGENTS.md`

### 现状快照（已核，勿假设已变）

| 项 | 状态 |
|---|---|
| 干净 HEAD `./rs test` | 90 + 252 绿；corpus **21/21** |
| **工作区 S1 半成品** | `scripts/vision/table_segmentation.py` 已改 far-relax 判定顺序（未 commit）；此时 corpus **`synth_far_thin` FAIL**（`below_thin_area=0`、`thin_recovered=1`）——正是 tripwire 翻转信号 |
| `config/vision_objects.yaml` 数值 | Step2 起**未改** |
| 合成覆盖 | empty/thin/small/far/held/self/sam_mock 等有 SYNTH |
| 实机 9×`objs-*` | **2** 个 replay `plane=True` 但 `inst=0`（ghosts）；**7** 个 `plane=False`；**没有**好平面多物体正例 |
| `config/roi/wrist_self.npz` | **不存在**（仅有 wrist/global.json） |
| `rebot-sam` + `sam2` | env 在，**`import sam2` 失败**；权重 `~/models/sam2/sam2.1_hiera_tiny.pt`，sha256=`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` |
| 其余代码债 | `_ProcSam._rpc` 无超时；`_fill` 静默丢未知 yaml key |

**硬规则**：遵守 `AGENTS.md`；无新实机证据不拧 deferred **数值**；不开 CAN；不碰 `scripts/bringup/**` / 未请求的 automount 大改；提交勿卷进无关脏文件时可只带本任务白名单。  
**勿提交进视觉 PR**：`docs/MOUNT_RECOVERY.md`、`tools/rebot-automount/**`、`tools/install_rebot_automount.sh`（挂载另轨）。

---

## 为什么要双轨

Step2 已把「没回归集不许改门控」做实。当前 **阻塞真调参的是语料**（缺好平面正例），但有一批 **不依赖新采** 的缺陷/质量债可以立刻修。  
→ **轨 S（Software）** 可并行开干；**轨 H（Human capture）** 产出后做 **轨 I（Ingest + 有证据调参）**。

---

# 轨 S — 可立即开干（不等人采）

### S1. 修复 thin far-relax 排序死分支（必做 — 代码已半就位）

**证据**：`docs/VISION_STEP2_SWE.md` §12.1-2；case `synth_far_thin`（`strict` tripwire）。  
**位置**：`scripts/vision/table_segmentation.py` 打捞环。

**已在工作区（未 commit）**：先算 `eff_min = thin_min * (far_f if med_z > far_d else 1.0)`，再 `area < eff_min` → `below_thin_area`；否则 `lost_by_open` 后 salvage。实测 replay：`thin_recovered=1`、`below_thin_area=0`。

**SWE 还须做**：

1. **Review** 该 diff，确认与设计一致、注释清楚。  
2. 翻转 `tests/vision_corpus/cases/synth_far_thin/expect.yaml`：  
   - 应出现 **`depth-thin`**（或文档写明的成功态）；`instances.min_count≥1`；  
   - `rejects.below_thin_area` 不再 hard min1；允许/期望 `thin_recovered≥1`；  
   - 更新文件头注释（去掉「dead code today」）。  
3. 全 corpus + `./rs test` 绿（此时应从 20/21 回到 21/21+）。  
4. **默认不改 yaml 数值**；若合成边界需微调，单独 commit + 报告。  
5. 本项单独 commit 消息建议：`Vision S1: apply far-relax floor before thin_min drop`

### S2. `_ProcSam._rpc` 超时（必做）

**问题**：worker 挂死会永久堵 infer（`instance_segmenter.py` `_ProcSam._rpc` 现无超时；`close` 仅 `wait(timeout=2)`）。  
**做**：给 `_rpc`（及必要时 `close`/未响应 infer）加超时；超时杀/回收进程；`tests/test_vision_offline.py` 增 mock「不响应」用例；既有 14 个 SAM mock 仍绿。

### S3. `_fill` 未知 yaml key 警告（必做，轻量）

**元因**：Step2 `speckle_margin_mm` 死旋钮。  
**做**：`scripts/vision/config.py` `_fill` 对**落在已知节但非字段**的 key 打 `warnings.warn`（不要默认硬失败）；单测：故意多写一个假 key → 有警告；现行 `config/vision_objects.yaml` 无警告。

### S4. C2 安装真 SAM（必做尝试；失败可 BLOCKED）

**只动** `/home/knox/miniforge3/envs/rebot-sam`，**禁止**往 `rebot` 塞 torch/sam。

1. 安装与 `sam2.1_hiera_tiny` + `configs/sam2.1/sam2.1_hiera_t.yaml` 匹配的 `sam2` 及依赖。  
2. 验证：该 env `import sam2`；worker `init` 成功（可复用 C1 夹具）。  
3. 核对 checkpoint **sha256** = `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`（已核），写入 `docs/` 或 corpus README。  
4. Smoke：`./rs view --sam --replay` 至少一个合成/现有 case，或最小脚本跑通 infer；报告 `sam_accepted`/`sam_fallback`。  
5. 装不上：交付 BLOCKED + 命令/日志；S1–S3 仍须绿。  
6. **无真 sam_smoke 语料前不调** `mask_acceptable` 四门数值。

### S5. 文档（随轨 S 提交）

- 更新 `docs/PROJECT_STATUS.md` SAM/corpus 一行（含 S1 翻转、C2 结果）。  
- 本文件末追加「§轨 S 交付记录」（改了什么、报告路径、expect 前后）。

### 轨 S 验收清单

- [ ] `synth_far_thin` 按新语义 PASS（tripwire 翻转已文档化）；工作区 S1 diff 已 review+commit  
- [ ] rpc 超时测试绿；未知 key 警告测试绿  
- [ ] C2：`import sam2` OK + smoke，或正式 BLOCKED  
- [ ] `./rs test` 全绿；yaml 数值无「拍脑袋」改动  

---

# 轨 H — 人类实采（你 / 现场；SWE 可旁观指导）

观察位、腕部俯视桌面；平面应能拟合。UI：`./rs view`，存盘 `s`；标定 **`K`**（self）、**`B`**（空桌参考，若流程需要）。

| 优先级 | 采什么 | 入库标签 | 解锁 |
|:---:|---|---|---|
| P0 | 空桌或 3+ 物体，**plane 成功且有实例** | `empty_desk` / `multi_object` **real** | 主回归 |
| P0 | **`K`** → 确认生成 `config/roi/wrist_self.npz`；再采含夹爪入画一帧 | `k_self_mask` real | self 通道 |
| P1 | 细长件（笔/尺） | `thin` real | thin/speckle |
| P1 | 远小件 z≈420–500mm | `far`+`small` real | far 组 + 验证 S1 |
| P1 | 夹持/手持入画 | `held_or_edge` real | held/support/sparse |
| P2 | 飞点多的桌面；C2 后 `--sam` 再存 | fly / `sam_smoke` real | fly / mask 门 |

产物目录：`~/Pictures/rebot-cameras/objs-*`。记下是否观察位、是否已 K/B。

**最低**：≥1 个 replay 后 `plane.ok=true` **且有可解释实例（或明确 empty）** 的 real bundle；理想含 `wrist_self.npz`。  
（现有 2 个 `plane=True`+`inst=0`+ghosts 不够当正例。）

---

# 轨 I — 入库 + 有证据调参（依赖轨 H；可与 S 后半重叠）

### I1. 入库（复用 Step2 harness，禁止平行实现）

1. manifest 条目 + 每文件 **sha256**（`rgb.png`/`depth_mm.npy`/`valid.png`/`result.json`）。  
2. `cases/<id>/expect.yaml`——以 **`--replay` 确定性输出**为准（勿照搬直播 instances 数）。  
3. 更新 README 覆盖表 HAVE/SYNTH/MISSING；**去重**同 rgb+depth sha。  
4. `REBOT_CORPUS_REAL=1` 下缺文件应 FAIL。

### I2. 有证据才动的旋钮（每组一 commit + 前后报告）

| 条件 | 允许动 |
|---|---|
| 真 far-thin 或 S1 后合成仍不合理 | `thin_area_px` / `far_area_factor` / `far_depth_mm`（慎） |
| 真细长误杀/漏打捞 | `speckle_margin_mm` / `thin_max_add` / `open_px` |
| 真 held 误杀 | `held_*` / `support_*` / `sparse_ratio` / `off_table_frac` |
| 真 `--sam` smoke 有系统偏差 | `mask_acceptable` 四门 / manual 放宽 |
| 无对应 case | **KEEP**，更新 MISSING |

### I3. 可选可观测

rgb `edge_band` 丢弃增加 rejects 计数（纯加性）。

---

## 建议执行顺序（给 SWE）

```
S1 收尾（review 工作区 diff → 翻转 expect → 绿测 → commit）
  → S2 rpc timeout → S3 yaml unknown-key warn
  → S4 C2 sam2 install（可与 S2/S3 并行若环境允许）
  → S5 文档
轨 H 由用户采（SWE 可写简短采集检查单到 README）
有 bundle 后 → I1 ingest → I2 仅对触达旋钮
```

若用户迟迟未采：轨 S 单独收工合法；交付中 MISSING 表保持红灯项。

---

## 白名单路径

```
scripts/vision/table_segmentation.py      # S1（已有工作区 diff）
scripts/vision/instance_segmenter.py      # S2
scripts/vision/config.py                  # S3
scripts/vision/sam_worker.py              # 仅 C2 需要时
scripts/rs_object_view.py                 # 仅挂载 self/replay 需要时
config/vision_objects.yaml                # 仅 I2 有证据
config/roi/**                             # 引用/测试 fixture；勿删用户 ROI
tests/test_vision_offline.py
tests/test_vision_corpus.py
tests/vision_corpus/**
docs/PROJECT_STATUS.md
docs/VISION_SELECT.md
docs/VISION_STEP2_SWE.md                  # 可追加 §13
docs/VISION_STEP3_SWE.md
environments/** 或 docs 下 sam 安装笔记   # 若项目已有 env 记录习惯
```

`rs` / `.gitignore`：仅当新模块/产物规则必需。  
**不要**把 `tools/rebot-automount/**` / `MOUNT_RECOVERY` 塞进本视觉 PR。

---

## 验证命令

```bash
cd /mnt/rebot/rebotRS   # 或 ~/rebotRS
findmnt /mnt/rebot      # 应存在；Options 含 force
./rs test

python -m unittest tests.test_vision_corpus
# 报告：/tmp/vision_corpus_report.json

/home/knox/miniforge3/envs/rebot-sam/bin/python -c "import sam2; print('ok')"
./rs view --sam --replay tests/vision_corpus/cases/synth_sam_mock  # 或生成后的可回放目录

python scripts/rs_bringup.py damp --allow-motion --joint 1  # 仍 [motion-locked]
```

---

## 交付物

1. 轨 S：diff + 测试 +（C2 smoke 或 BLOCKED）+ checkpoint sha256（若有）。  
2. `synth_far_thin` 行为变化说明（前后 expect）。  
3. 若轨 I 发生：新 case 列表、覆盖表、旋钮前后报告。  
4. `./rs test` 末行；`AGENTS.md` 复用清单。  
5. 未做项留在 MISSING，勿假装齐。

---

## 成功标准（一句话）

**软件债（far-relax / rpc 超时 / yaml 警告 / 真装 SAM）不等人采；门控数值仍只认新实机 corpus；没有 plane.ok 的真语料正例，就不宣称 Step3 调参完成。**

---

## §轨 S 交付记录

（SWE 完成后填写）

| 项 | 结果 | commit / 路径 |
|---|---|---|
| S1 far-relax + expect 翻转 | | |
| S2 rpc timeout | | |
| S3 unknown-key warn | | |
| S4 C2 sam2 | OK / BLOCKED | sha256: |
| `./rs test` | | |
