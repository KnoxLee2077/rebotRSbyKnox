# Vision Step 2 — SWE / Devin 任务书（完整版）

**仓库**：`/mnt/rebot/rebotRS`（`~/rebotRS` → `/mnt/rebot/rebotRS`；Windows 双系统下为 `D:\rebotRS`）  
**分支**：`codex/rebot-dm`  
**基线 HEAD（写任务书时）**：`4260c42`（bringup 拆分）叠在 `b1a499a`（Vision Step 1）之上  
**作者意图**：数据驱动的分割/门控/SAM 推进；**禁止凭感觉改阈值**；禁止碰电机与并行 agent 的挂载文件。  
**协作规则**：严格遵守仓库根目录 `AGENTS.md`（复用优先、列复用点、离线测试全绿）。

---

## 0. 背景（必读，勿跳过）

### 0.1 产品语义
- 入口：`./rs view`（实现主文件 `scripts/rs_object_view.py` + `scripts/vision/*`）。
- **视觉结果永远不是运动指令**（`execution_permitted=false` 恒成立）。本任务**不开 CAN、不使能电机、不绕过 motion lock**。
- 操作与字段契约：`docs/VISION_SELECT.md`；总状态：`docs/PROJECT_STATUS.md`。

### 0.2 Step 1 已交付（`b1a499a`，勿重复造轮）
文件：`scripts/rs_object_view.py`、`scripts/vision/depth_metrics.py`、`scripts/vision/instance_segmenter.py`、`tests/test_vision_offline.py`。

| ID | 行为 | 关键符号 |
|---|---|---|
| A | 无 `static_self` 且无 `self_zones` → 每帧 warnings：`自身掩膜未标定 — …` | `InferWorker.process` |
| B | eroded interior `< min_interior_px` 但 mask 够大 → 用**未腐蚀 mask**测一次，`InstanceMetrics.status='degraded'`；**`skip_measure` 永不回退** | `measure_instance(..., degraded=)` |
| C | `source=='depth-thin'` 画标签加 `~`；通道/计数本已存在 | `draw_wrist` |
| D | `ctx["rejects"]` 传入 refiner；`sam_accepted` / `sam_fallback` 计数；`refiner.state=='failed'` 持久警告 | `Sam2Refiner.refine` |
| E | 离线用例已钉 A–D；`./rs test` → **90 kinematics + 234 project** 全绿（写书时实测） |

**Step 1 明确未做**：未装 `sam2`、未改任何生产门控默认值、未建真实 bundle 回归集。

### 0.3 已知事实（以仓库/本机为准，勿假设已修复）
- `sam2` **未安装**于任何 conda env；`rebot-sam` env **存在但是空的可用面**（路径已写在 yaml，包没有）。
- 权重文件在本机：`~/models/sam2/sam2.1_hiera_tiny.pt`（存在）。
- `config/vision_objects.yaml` → `sam.python: /home/knox/miniforge3/envs/rebot-sam/bin/python`，`checkpoint` / `model_cfg` 已填，`enabled: false`；CLI `--sam` 会把 `cfg.sam.enabled=True`。
- `wrist_self.npz` 静态自身掩膜：**历史上常为 ABSENT**（标定备份亦标 ABSENT）；`self_flood` 默认 `false`。
- 主路径实质是纯几何 +（可选）`GeometryRefiner`；SAM 精修在生产路径上**从未端到端跑通**。
- 现有 `~/Pictures/rebot-cameras/objs-*` 约 9 个 bundle：**多数 `plane.ok=false`（内点占比过低）**；保存时的 `instances` 往往来自**直播会话态**（pending_add 等），**纯 `--replay` 可能得到 0 实例**——这不是回归，是语料缺陷。Step 2 必须正视并修复语料，而不是“调参让回放碰巧出 8 个框”。

### 0.4 并行工作红线（提交时）
**不要**暂存/提交：
- `docs/MOUNT_RECOVERY.md` 的本地改动
- `tools/install_rebot_automount.sh`、`tools/rebot-automount/`（未跟踪的挂载工具）
- 任何 bringup 再拆或与本任务无关的脏文件

只提交本任务相关路径（见 §8）。

### 0.5 环境
```bash
cd /mnt/rebot/rebotRS   # 或 ~/rebotRS
./rs check             # 可选：环境体检
./rs test              # 必跑：90 + project suite；必须全绿
./rs view --help
./rs view --replay DIR # 不开相机
```
Linux 用户 `knox`；数据盘 systemd 挂载 `/mnt/rebot`（不要用空的 `/media/knox/新加卷`）。

---

## 1. 目标（Step 2 成功长什么样）

1. **有一套可复现的腕部 RGB-D 回放回归集（corpus）**：每个样本带机器可读的期望（expect），`./rs view --replay` 与离线 harness 都能跑，并产出稳定的通过/失败报告。
2. **任何门控 / `vision_objects.yaml` 数值改动**必须附带：改前改后在 corpus 上的 diff 表 + 理由；禁止“看着更顺眼”的单点调参。
3. **SAM subprocess 协议在离线回放中被验证**（mock worker 或真实 worker 二选一，见 Phase C）；`--sam` 在包缺失时的行为保持 Step 1 的诚实警告，不得假装精修。
4. **可选（仅当 C1 协议绿且用户/任务允许装包）**：在 `rebot-sam` 装好 `sam2` + 依赖，使 `--sam` 在至少 1 个 corpus 样本上出现非零 `sam_accepted` 或可解释的全量 `sam_fallback`（带 reason），并把该结果写入回归报告。
5. 文档：更新 `docs/VISION_SELECT.md` 或新增短文，说明 corpus 布局、如何加样本、如何解读报告；`docs/PROJECT_STATUS.md` 一行更新 SAM/回归状态。

---

## 2. 非目标（明确不做）

- 不改 bringup / `scripts/bringup/**` / motion lock / `rs_prepare` 运动路径。
- 不重写全局 Lab 通道语义（`GlobalObject` 无深度、不共享腕部身份）——最多修明显 bug + 测试，不改产品语义。
- 不把 SAM 设为默认开启；不删 `GeometryRefiner`。
- 不把 `degraded` 改回冒充 `ok`；不让 `skip_measure` 回退桌面深度。
- 不在空挂载点重建项目；不提交 automount 工具。
- 不接电机、不实机扫桌（语料采集若缺关键场景，在交付里**列出缺失场景清单**交给人类补采，而不是伪造深度）。

---

## 3. 架构锚点（改之前先读）

| 主题 | 路径 |
|---|---|
| 主循环 / process / 绘制 / bundle IO | `scripts/rs_object_view.py`（`InferWorker.process`、`draw_wrist`、`save_bundle`、`_run_replay`） |
| 配置 dataclass + yaml 装载 | `scripts/vision/config.py`、`config/vision_objects.yaml` |
| 桌面 / 开运算 / thin salvage / flying | `scripts/vision/table_segmentation.py` |
| 测量 / degraded | `scripts/vision/depth_metrics.py` |
| SAM / mask_acceptable / RefinerHandle | `scripts/vision/instance_segmenter.py`、`scripts/vision/sam_worker.py` |
| 自身标定 | `scripts/vision/selfref.py`；产物期望 `config/roi/wrist_self.npz` |
| 场景结构体 | `scripts/vision/scene.py`（`Candidate`：`mask`/`interior`/`source`/`uncertain`/`skip_measure`/…） |
| 锁定 | `scripts/vision/selection.py`（锁只认可靠度量；`status!='ok'` 不得当 lock-quality） |
| 离线测试 | `tests/test_vision_offline.py`（`TestViewPipeline._run` 已支持 `static_self`、`refiner`） |
| 操作说明 | `docs/VISION_SELECT.md` |

### 3.1 现行门控与 rejects 键（调参前先会数这些）

**形态学 / 面积（`table_segmentation.extract_*`）**  
`above_height_mask`、`lost_by_open`、`below_min_area`、`below_min_area_far`、`thin_recovered`、`ref_unchanged`

**帧级（`InferWorker.process`）**  
`flying_px`、`off_table`、`not_on_table`、`sparse`、`too_small_mm`、`tall_at_edge`、`rgb_overflow`、`shadow`、`rgb_merged`、`rgb_added`、以及 `obj_filter` 隐藏原因（如 `cable` / `too_large` 等，经 `c.hidden`）

**SAM（Step 1）**  
`sam_accepted`、`sam_fallback`

### 3.2 关键默认值（生产，来自 `config.py` / yaml；改必须留痕）

```
candidates.open_px=3  close_px=5  min_area_px=250
candidates.erode_px=2  erode_iter=1
candidates.far_depth_mm=420  far_area_factor=0.35
candidates.thin_area_px=60  thin_max_add=8  speckle_margin_mm=3.0
candidates.support_min=0.4  support_ring_px=8  off_table_frac=0.30
candidates.fly_abs_mm=15  fly_rel=0.04  sparse_ratio=0.5
candidates.min_area_mm2=200  self_flood=false
measure.min_interior_px=8  min_valid_ratio=0.6  min_valid_px=50
inference.scale=1.0
sam.min_iou_vs_depth=0.35  max_table_coverage=0.6
sam.max_area_growth=6.0  max_neighbor_overlap=0.30
```

### 3.3 Bundle 现状布局（单目录示例 `objs-20261101-193011`）

```
rgb.png  depth_mm.npy  valid.png
annotated_*.png  mask_W0x.png  result.json
（回放后）replay_rgb.png  replay_depth.png
```

`result.json` 常见键：`instances[]`（含 `source/uncertain/sam_failed/z_mm/height_mm_p90/interior_px/...`）、`plane`、`warnings`、`intrinsics`、`table_roi`、`global_*`、`model_versions`…  
**注意**：今日多数样本 `plane.ok=false`，纯回放实例数不稳定；corpus 必须自带可拟合平面的帧或显式期望 `plane_ok: false`。

---

## 4. 工作分期（按顺序；每期可单独提交）

---

### Phase A — 回归语料与 harness（**先做，阻塞一切调参**）

#### A1. Corpus 目录约定（新建，建议）

```
tests/vision_corpus/
  README.md                 # 如何采集、命名、期望字段
  manifest.yaml             # 样本索引 + 标签 + expect 路径
  cases/
    <case_id>/
      rgb.png               # 或约定软链到 Pictures 下只读原件
      depth_mm.npy
      valid.png             # 若原 bundle 有则纳入
      meta.json             # 可选：intrinsics、ROI、采集说明
      expect.yaml           # 机器可读期望（见下）
```

也允许 manifest 指向 `~/Pictures/rebot-cameras/objs-*` 的绝对/家目录相对路径（**不要把巨大 npy 无必要地复制进 git**；若必须进库，用 Git LFS 并在交付说明写明）。优先：**小合成 case 进 git** + **大实机 case 外置路径 + sha256**。

#### A2. `expect.yaml` 最低字段（可扩展，勿含糊）

```yaml
case_id: thin_black_far_01
tags: [thin, far, real]          # 受控枚举，见 A3
notes: "人类可读一句"

# 平面
plane:
  ok: true                       # 或 false（负例）
  # 若 ok:true，允许 reason 为空；若 false，reason_contains: "内点"

# 警告（子串匹配即可）
warnings:
  must_include: []               # 例如 "自身掩膜未标定"
  must_not_include: []

# 实例级（回放稳定后断言）
instances:
  min_count: 1
  max_count: 6
  require:                       # 可选，按标签匹配
    - match: { source: depth-thin }   # 或 depth / rgb / ...
      min: 1
      uncertain: true                 # 可选
  forbid_sources: []             # 可选

# 度量质量
metrics:
  forbid_status: [empty_interior]    # Step1 后小物体不应再静默 empty_interior（在应检出时）
  allow_degraded: true

# rejects（可选软断言：范围或存在性）
rejects:
  # 例：thin_recovered: { min: 1 }
  # 例：sam_fallback: { max: 0 }   # 仅 SAM 开启的 case

# self-mask
self:
  static_self: absent            # absent | present_fixture | path
  expect_warning: true           # 与 Step1 A 对齐

sam:
  mode: off                      # off | mock | real
  expect_refiner_state: off      # off|ready|failed|...
```

#### A3. 标签枚举（manifest 必须覆盖；缺的标 `MISSING` 留人类补采）

| 标签 | 含义 | 最低数量目标 |
|---|---|---|
| `empty_desk` | 空桌，平面应 ok，实例 ~0（允许 rgb 噪声上限） | ≥1 |
| `k_self_mask` | 含可用 `wrist_self` / fixture static_self，夹爪区域不应成候选 | ≥1 |
| `no_self_mask` | 无 static_self，必现 Step1 警告 | ≥1（可合成） |
| `multi_object` | ≥3 分离物体 | ≥1 |
| `thin` | 细长件，期望走或可走 `depth-thin` / 不丢光 | ≥1 |
| `small` | 小面积，期望 `degraded` 或有效深度，禁止静默僵尸 | ≥1（可合成） |
| `near` / `far` | 近距 / 中值深度近 `far_depth_mm` | 各 ≥1 理想 |
| `plane_fail` | 诚实平面失败负例 | 现有 Pictures 里已有，收录并 expect `ok:false` |
| `held_or_edge` | 近缘/夹持豁免相关（若无实机则 MISSING） | 尽力 |
| `sam_smoke` | 专供 SAM 协议/真推理（可与上列重叠） | ≥1 |

写书时 Pictures 库存粗评：多数 `plane_ok=false` 且 `source=depth`；**thin / k_self / empty_desk 很可能 MISSING**——交付时用表格标明 `HAVE` / `SYNTH` / `MISSING`，不要假装齐了。

#### A4. Harness（复用，禁止平行宇宙）

- 扩展 `tests/test_vision_offline.py` **或** 新增 `tests/test_vision_corpus.py`（推荐后者以免单文件过大），但**必须复用** `_run` / `save_bundle` / `_run_replay` / `VisionConfig` 装载路径，遵守 `AGENTS.md`。
- 提供 CLI 或 unittest 入口，例如：
  - `./rs test` 自动跑 **git 内合成 corpus**（快）
  - `python -m tests.test_vision_corpus --real` 跑外置实机路径（无外置时 skip，不 fail）
- 每个 case：装 cfg →（可选注入 static_self fixture）→ process/replay → 对 expect 断言 → 打印一行 `PASS/FAIL case_id reasons`。
- 产出机器可读报告（建议）：`/tmp/vision_corpus_report.json` 或 `tests/vision_corpus/last_report.json`（若写仓库则 gitignore 报告本体）。

#### A5. Phase A 验收

- [ ] manifest + 至少 **4** 个可 soft-fail 的合成 case 进库（`no_self_mask` / `small_degraded` / `thin_channel` / `empty_or_plane`）
- [ ] 实机 Pictures 中可复用的样本挂进 manifest（哪怕 expect 很松）
- [ ] `./rs test` 全绿；合成 corpus 全绿
- [ ] README 写清：人类如何用 `./rs view` + `s` 存 bundle、如何填 expect、如何声明 MISSING
- [ ] **本阶段零阈值改动**（yaml 数值 hash 与 HEAD 一致，或 diff 为空）

---

### Phase B — 数据驱动门控调参（**仅 A 完成后**）

#### B1. 原则
- 每次只动**一组相关旋钮**（例如只动 thin 组，或只动 `min_area_mm2`），单独 commit。
- Commit message / 交付说明必须含：**改前报告摘要、改后报告摘要、哪些 case 由 FAIL→PASS、哪些回归、为何可接受**。
- 禁止同时大面积改 `open_px` + SAM 门 + obj_filter。

#### B2. 优先旋钮顺序（与产品优先级一致；可因 corpus 证据调整，但需写明）

1. **可观测性补强（若 A 发现不够）**：rejects / warnings 是否覆盖调参决策；缺则先补日志字段，再改数。  
2. **thin 组**：`thin_area_px` / `thin_max_add` / `speckle_margin_mm` /（慎）`open_px`——目标：细长件有稳定 `depth-thin` 或等价检出，speckle 不爆炸。  
3. **小物体度量交互**：优先**不改** `erode_*`；若 corpus 证明 `degraded` 过多或过少，再考虑 `min_interior_px` 或文档化预期，而不是悄悄改 erosion 语义。  
4. **物理面积门**：`min_area_mm2`、`far_area_factor`、`far_depth_mm`——必须有 near/far 对照 case。  
5. **支撑 / 飞点 / 稀疏**：`support_*`、`fly_*`、`sparse_ratio`、`off_table_frac`——易误杀持握与边缘；无 `held_*` case 时只许收紧不准放松，或标实验性。  
6. **`mask_acceptable` 四门**（`min_iou_vs_depth` 等）：**留给 Phase C 有 SAM 计数之后**；无 SAM 时改这些等于盲调。

#### B3. 回归保护
- 任何 yaml 改动：`tests/test_vision_offline.py` 全绿 + corpus 报告无**意外** FAIL。  
- 若故意牺牲某负例，expect 与 README 同步改，并在交付写 **behavior change**。

#### B4. Phase B 验收
- [ ] ≥1 个有证据的参数 commit（若 corpus 显示当前默认已满足目标，允许 **0 改参** + 书面论证）
- [ ] 前后报告附在 PR/交付说明
- [ ] 未开启的 SAM 门保持不动（除非 C 已完成）

---

### Phase C — SAM：协议 →（可选）真装

#### C1. 离线协议验证（**先于 pip install**）

复用 `scripts/vision/sam_worker.py` 的 length-prefixed pickle 协议：

- Parent → worker：`{"op":"init", checkpoint, model_cfg, device}` → `{"ok":true,"device":...}`
- Parent → worker：`{"op":"infer", seq, jpg, shape, prompts:[{box,points,labels}]}` → `{"ok":true,"masks":[(packed,shape),...]}` 或 `{"ok":false,"error":...}`

交付：
- 一个 **mock worker** 脚本或 unittest（假 masks：与 box 近似的椭圆），经真实 `_ProcSam` / `Sam2Refiner` 路径跑通；
- 断言 Step1 计数：接受 → `rejects['sam_accepted']`；故意坏 mask → `sam_fallback` + warnings 含 reason；
- `RefinerHandle`：`loading/ready/failed/off` 与 UI 警告契约保持。

**不要求**本步安装 sam2。

#### C2. 真装（可选，单独 commit；失败可 abort 且不影响 A/B）

仅当任务执行环境允许改 conda env `rebot-sam`：
- 安装与权重匹配的 `sam2`（2.1 hiera tiny + `configs/sam2.1/sam2.1_hiera_t.yaml`）及文档依赖；
- `cfg.sam.python` 指向该 env；`./rs check` 或最小脚本 `init` 成功；
- 在 `sam_smoke` case 上：`--sam` 回放，报告 `sam_accepted`/`sam_fallback` 分布；
- 若 CUDA 不可用，允许 `device: cpu` 并在文档注明性能不作为验收指标；
- **哈希记录**：checkpoint sha256 写入 `docs/` 或 `config/` 旁注，避免“有文件但不知哪版”。

若安装受阻（网络/权限）：交付 **blocked 原因** + 保留 C1 mock 绿，**不要**半装弄脏 `rebot` 主 env。

#### C3. Phase C 验收
- [ ] C1 mock 路径测试进 `./rs test`
- [ ] C2 要么：真 SAM smoke 报告；要么：明确 BLOCKED + 复现命令

---

## 5. 实现约束与坑（踩过的）

1. **`import *` / bringup**：本任务不碰；若误改 `rs_bringup.py` 立刻还原。  
2. **直播 vs 回放**：bundle 内 `instances` 可能含会话补选；期望必须以 **replay 确定性输出**为准，或 expect 写 `live_only` 并跳过严格 count。  
3. **中文 UI**：`cv2.putText` 不能画中文；warnings 可中文（侧栏/日志），画质标签保持 ASCII（`~` `nd` `?` `*`）。  
4. **`inference.scale≠1`**：面积门在推理分辨率；改 scale 必须重跑 corpus。当前默认 1.0。  
5. **Metal 夹爪是合法候选**（持握防误杀）——self-mask 警告是产品行为，不要改成“无 mask 就狂删近景”。  
6. **全局相机**默认检测关；本任务以腕部为主。  
7. Git LFS hook 警告可能预存在——提交成功即可，勿借机大改钩子。

---

## 6. 测试与命令清单

```bash
cd /mnt/rebot/rebotRS
./rs test
# 预期：rs_kinematics 90 OK；project suite（bringup/prepare/vision）全 OK

# 回放单 bundle（示例）
./rs view --replay "$HOME/Pictures/rebot-cameras/objs-20261101-193011"

# 合成/corpus（实现后）
python -m unittest tests.test_vision_corpus
# 或 ./rs test 已包含

# 运动锁冒烟（不应被本任务破坏；可随手确认）
python scripts/rs_bringup.py damp --allow-motion --joint 1
# 期望：exit≠0，stdout/err 含 [motion-locked]，无 CAN 打开
```

新增测试命名建议：`test_corpus_*`、`test_sam_protocol_mock_*`。

---

## 7. 交付物（PR / 交付说明必含）

1. 文件树 diff（仅本任务路径）。  
2. `tests/vision_corpus/**` + harness + README。  
3. Corpus 覆盖表：`HAVE / SYNTH / MISSING`。  
4. 若有 yaml 改动：前后报告 + 旋钮清单 + 行为变化说明。  
5. SAM：C1 必有；C2 有或 BLOCKED。  
6. `./rs test` 粘贴末行汇总。  
7. **复用清单**（`AGENTS.md`）：点名复用的函数/类/路径。  
8. 明确未改：门控默认（若未改）、bringup、automount、主 env 包列表。

---

## 8. 允许修改的路径（白名单）

```
scripts/rs_object_view.py          # 仅 corpus/replay/报告需要时
scripts/vision/**                  # 门控逻辑、SAM、度量、必要可观测性
config/vision_objects.yaml         # 仅 Phase B/C 有证据时
config/roi/**                      # 仅 fixture（如测试用假 self mask），勿删用户实机 ROI
tests/test_vision_offline.py       # 扩展
tests/test_vision_corpus.py        # 新建（推荐）
tests/vision_corpus/**             # 新建
docs/VISION_SELECT.md              # 增量
docs/PROJECT_STATUS.md             # 状态一行
docs/VISION_STEP2_SWE.md           # 本任务书（可微调）
```

白名单外文件默认 **禁止**；若发现必须改，交付里单列“越界申请”与理由，等待人工确认后再改（SWE 自主执行时：先最小证明，再动）。

---

## 9. 建议 commit 切片

1. `test(vision): corpus harness + synth cases`（Phase A）  
2. `docs(vision): corpus README + PROJECT_STATUS`  
3. `fix(vision): <single knob group> based on corpus`（可多枚，每枚一组）  
4. `test(vision): SAM subprocess mock protocol`（C1）  
5. `chore(sam): install notes / optional env`（C2，可缺）

---

## 10. 给执行者的决策自由（非绑死实现）

- Corpus 放 `tests/vision_corpus` 还是 `data/vision_corpus`：可自选，但必须文档化且默认 `./rs test` 不依赖大文件网络下载。  
- expect 用 yaml 或 json：可自选，字段语义跟 A2。  
- 真 SAM 装包失败时 **以 C1 绿为底线**，不要为了 C2 破坏 `rebot` env。  
- 若发现 Step 1 的 `degraded` / 警告有 bug：允许在本任务中**小修 + 测试**，算 bugfix，不算门控调参。

---

## 11. 一句话成功标准

**没有回归集，不许改门控；没有协议测试，不许宣称 SAM 可用；所有声称必须用 `./rs test` + corpus 报告证明。**


---

## 12. Phase B 评估记录（2026-11-03，`codex/rebot-dm`）

**方法**：21 例 corpus（12 合成 + 9 实机）全 PASS 基线上，按 §B2 顺序逐组扫参（复用 corpus harness 同构路径），只认 FAIL↔PASS 翻转与"当前默认值产生错误输出"的证据。
**报告**：`/tmp/vision_corpus_report.json`（21/21 PASS）。

### 12.0 本 slice 实际改动

| 项 | 性质 | 证据 |
|---|---|---|
| `speckle_margin_mm` 死旋钮接线（字段 FilterCfg→CandidateCfg） | **bugfix**（门控逻辑，非 yaml 数值） | `synth_thin_speckle` 修复前幻影实例→修复后丢弃 |
| `rejects['below_thin_area']` 新增 | 可观测性（**纯加性**，无行为变化） | `synth_far_thin`/`synth_small_lost` 报告计数 |
| `_ProcSam` init 失败回收子进程 + `close()` wait/kill 兜底 | bugfix（C1 测试暴露的进程泄漏） | `TestSamProtocolMock` |
| `sam.mode='mock'` corpus seam + `synth_sam_mock` case | harness（仅测试代码） | 3×'sam' 实例、`sam_accepted=3` |
| **yaml 数值** | **零改动** | 下文逐旋钮论证 |

### 12.1 逐旋钮结论（§B2 顺序）

**1. 可观测性 — CHANGE（加性一处）。** §3.1 键表与代码实际键全部对上（`below_min_area_far` 是独立键、`rgb_added` 计 ghost、无 `ref_accepted`——README 已注）。唯一盲区：**open 擦除后 < `thin_area_px` 的组分**在 `below_min_area`/`lost_by_open`/`thin_recovered` 三个计数器里均不可见——而这正是调 `thin_area_px` 需要的量。补 `below_thin_area`：synth_small_lost 报 4、synth_far_thin 报 1、synth_sam_mock 报 12（此前全部静默）。未修项：`extent_fail` 已由 warning 覆盖；rgb 通道内部 edge_band 丢弃无计数（spec 未列，记缺口清单）；SAM 跳过 suspected_multi 无计数（Phase C 后评估）。

**2. thin 组 — 修死旋钮 + 其余 KEEP。**
- `speckle_margin_mm`：**三层死链**，baseline 起从未生效——(a) yaml 写在 `candidates:` 节而字段声明在 `FilterCfg`；(b) `_fill` 对非字段静默丢弃，yaml 值从未进对象；(c) `extract_candidates` 在 CandidateCfg 工作副本上 `getattr(...,0.0)` 恒得 0 → `margin>0` 永假。证据：`synth_thin_speckle`（2×140px lift 10mm，P90=10.2mm ∈ [thr=8, thr+3=11) 的 speckle 带）修复前产出**幻影 `depth-thin` 实例**（cable-hidden, degraded, h=10.2mm）；修复后 `lost_by_open=1`、`thin_recovered=0`、0 实例。`synth_thin_bar` 余量 P90−thr=4.16mm > 3.0，不受影响。
- `thin_area_px=60` — KEEP。synth_thin_bar 擦除块 260px：60→260 全等效、261 才丢；60 未捞噪（synth 噪点由 speckle margin 管）。
- `thin_max_add=8` — KEEP。corpus 每帧最多捞 1，无反证。
- `open_px=3` — KEEP（§B2 标"慎"）。3/5/7 对 thin_bar 结果一致；无证据。
- **far-relax 排序死分支 — defer-needs-field-capture**。`area<thin_min` 先于 `eff_min=thin_min×far_f` 判定 → far 擦除块的放宽是死代码（代码注释与实现矛盾）。synth_far_thin（50px @ z≈473）今被丢；已用 `below_thin_area` 使其可见并以 `strict:true`+注释钉住当前行为（修复排序后该 case 应翻转为 `depth-thin` 实例，expect 写明届时更新）。真实 far-thin 采到前**不放宽**（§B2-5 精神）。

**3. `min_interior_px` / degraded — KEEP。** `synth_small_degraded`：interior 0<8 → mask 596 回落 `degraded`（z=375.6），禁态 `empty_interior` 未触发；旋钮 597 才翻转成 empty_interior → 默认 8 在正确区。`synth_thin_bar` 同样 degraded。无 case 显示 degraded 过多/过少；`erode_*` 未碰（spec 优先不改）。

**4. `min_area_mm2` / far 组 — KEEP（余量留档）。** `far_depth_mm`：synth_far_small z=468.6 存活到 468、469 丢 → 默认合理。`far_area_factor=0.35`：翻转点 0.78→0.79（有效 orig_area≈197 vs floor 87.5）≈2.2× 余量。`min_area_mm2=200`：最紧的是 thin_bar ≈221mm²（~10% 余量）；far_small≈258、small_degraded≈510、multi≥800——无误杀证据。`min_area_px=250`：synth_small_lost 放到 100 也救不回（extent/fly 修剪后 <100）→ 诚实 miss 被 `below_min_area` 计数，默认正确。

**5. support/fly/sparse — KEEP/DEFER。** 扫参 `sparse_ratio` 0.1–0.9、`support_min` 0/0.9、`off_table_frac` 0.05/0.9、`held_z_frac` 0.5/0.95 在 synth 上零差别——**corpus 没有触及这些门的证据**。`flying_px` 门在实机上大量工作（60k–449k px/bundle）但不触阈值。真实 held/edge/off_table 场景 MISSING → 不松不紧。

**6. `mask_acceptable` 四门 — DEFER（spec：SAM 未开不调）。** C1 mock 已逐门钉住逻辑断言；真值调参等 C2。

### 12.2 MISSING 真实证据（请人类实采清单）

| 场景 | 会触及的旋钮 |
|---|---|
| 真细长件（线/直尺/笔） | `thin_area_px` `thin_max_add` `speckle_margin_mm` `open_px` |
| 真远处小件 z≈420–500mm | `far_depth_mm` `far_area_factor` `min_area_mm2` |
| 真夹持/手持物体 | `held_z_frac` `held_min_h_mm` `support_min` `off_table_frac` `sparse_ratio` `min_object_z_mm` |
| 真实 `K` 标定 wrist_self bundle（非 PNG fixture） | `self_dilate_px`、self 通道 |
| 噪声重的真实深度（边缘 fly/speckle 富集） | `fly_abs_mm` `fly_rel`、`speckle_margin_mm` 真值验证 |
| 真实 SAM 推理（`sam_smoke` real） | `min_iou_vs_depth` `max_table_coverage` `max_area_growth` `max_neighbor_overlap` `manual_min_iou` `manual_max_area_growth` |
| RGB 通道边缘带色差块 | `rgb_scan.edge_band_px` `edge_touch_frac`（内部分支无 rejects 计数） |

### 12.3 spec↔code 不符清单

1. **`speckle_margin_mm` 死旋钮**（三层断链，见 12.1-2）→ 已修。
2. **thin-salvage far-relax 排序死分支** → defer + `below_thin_area` 观测 + tripwire case。
3. **`_fill` 静默丢弃未知 yaml key**——死旋钮的元因；forward-compat 设计有意宽松，未改。已全量扫描：当前 yaml 唯一孤儿 key 就是 `speckle_margin_mm`。
4. **`_ProcSam._rpc` 无超时**——挂死的 worker 会永久阻塞 infer；crash/EOF 已有正确兜底（测试已钉）。spec 所谓 "timeout" 项：代码**没有**超时机制 → 记录在案，不在本任务改。
5. **`_ProcSam` init 失败泄漏子进程**（worker 应答 not-ok 后继续循环，父方异常路径无人回收）→ 已修。
6. spec §3.1 键表 vs 实际键：全部对上（除 `below_thin_area` 为本 slice 新增，README 已登记）。

### 12.4 Phase C1 摘要（mock worker 协议测试）

- 真 `_ProcSam`/`Sam2Refiner` + mock worker（同协议、ellipse mask）：accept→`sam_accepted`+`source='sam'`；`min_iou_vs_depth`/`max_table_coverage`/`max_area_growth`/`max_neighbor_overlap` 各自 `sam_fallback`+reason+几何掩膜保留；`suspected_multi` 不发 prompt；worker init 失败/应答失败/中途崩溃→`sam_failed`+warning，无 crash；`RefinerHandle` off/loading/ready/failed 与 close 回收；manual 拾取走 `manual_min_iou`/`manual_max_area_growth` 放宽；pipeline 端到端 `sam_accepted` 入 `res.rejects`。共 14 测试（`tests/test_vision_offline.py::TestSamProtocolMock`）+ `synth_sam_mock` corpus case。
- **C2 BLOCKED**：`rebot-sam` env 为空、本任务环境无装包路径 → 以 C1 mock 绿为底线；真 `--sam` 行为仍是 Step-1 的诚实 `SAM 不可用` 警告（已有真 worker 失败路径测试钉住）。
