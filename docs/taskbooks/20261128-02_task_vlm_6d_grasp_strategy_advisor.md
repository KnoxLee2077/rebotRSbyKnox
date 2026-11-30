# 任务书 20261128-02：D 盘双模式本地轻量 VLM 6 维抓取策略顾问与智能多选 IK 软偏置接入

> 状态：`🟡 已定稿待执行`（2026-11-28）
> 依赖实测基线：已完成 D 盘 Phase 0 部署与 RTX 4060 8 GB 同卡共存压测（`/mnt/rebot/vlm/`）

---

## 0. 前置信息、架构与语言边界裁决及硬红线

### 0.1 仓库与环境信息
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **D 盘独立 VLM 运行目录**：`/mnt/rebot/vlm/`（不入 Git，Linux `/` 零写入）
- **基线 commit**：`b50dbd2`（叠加工作区现行放置与融合改动；执行本任务书时**严禁回滚或混改放置端文件**）
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作规范链接**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)

### 0.2 架构与语言边界裁决
- **0 新增/改动 C++ 代码**：VLM 推理独立运行于 D 盘 Ollama 进程（`127.0.0.1:11434`），Python 侧复用环境已安装的 `httpx 0.28.1`（强制 `trust_env=False`）通过异步/短超时 HTTP 通信；毫米级 3D 定位、IK 限位、奇异度与桌面净空裁判仍 100% 复用既有 C++ `IkPlannerCore`（`solve_ik_checked`、`check_points_batch`、`plan_phase_sync_ptp`、`plan_blended_lift_return`）与 `RtLoopCore`（500 Hz 实时环），严格满足 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3「C++ 准入六条」。
- **L0~L5 架构分层与登记三件套**：
  - **新增 L3 模块**：`reference/reBot-DevArm-Grasp/utils/grasp_vlm_advisor.py`（仅依赖 stdlib、`cv2`、`numpy`、`httpx` 与同层 L3 `attitude_candidates`，严禁 import L4，严禁新增 `FROZEN_EXCEPTIONS`），须同步登记 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) 与 [tests/test_layering.py#L23-L26](file:///mnt/rebot/rebotRS/tests/test_layering.py#L23-L26)；
  - **新增 L5 离线试考脚本**：`reference/reBot-DevArm-Grasp/scripts/analysis/vlm_grasp_advisor_eval.py`，须同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L39-L57) 与 [tests/test_scripts_layout.py#L30-L36](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L36)；
  - **轻改配置与入口**：修改 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 与 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 须在 [scripts/verify_sources.py#L230](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L230) 与 `L491` `ALLOWED_LOCAL_MODS` 补齐变更注释。

### 0.3 严禁触碰清单与默认回退边界
1. **严禁触碰清单**：
   - 严禁修改 `cpp_core/`、`utils/grasp_flow.py`、`utils/place_flow.py`、`utils/place_plan.py`、`drivers/robot/grasp_driver.py`、`utils/rt_backend.py`、`utils/estop.py`、[test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py) 及 `provenance/upstream-lock.json` 锁定的 10 个上游快照；
   - 严禁修改既有 `yolo.custom_classes` 及既有抓取/放置生产默认参数（不改 `attitude_select.mode`、`presets.*` 既有数值与 `pick_and_place.*`）。
2. **默认关闭与 Fail-Closed 边界**：
   - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 中 `vlm_advisor.enabled: false`，仅显式传入 `--vlm` 开启；未传 `--vlm` 时全流程与 [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py) 打分逐位不变；
   - `--vlm-mode` 未同时传入 `--vlm`、`--vlm` 与 `--IK` / `--teach` 互斥组合、或 `vlm_advisor` 配置字段越界/非法类型时，**上电前 `exit 2` / `ValueError` fail-closed**；
   - 运行期 Ollama 未启动、超时、JSON 非法或置信度 `< min_confidence` 时，零报错无缝退回原 `att_cfg` 纯几何选解，绝不卡死或半空松爪。
3. **物理与显存安全护栏**：
   - VLM 绝不直接输出 3D 坐标或 6D 绝对角、绝不进入 60 Hz 伺服环或 500 Hz 实时控制环；
   - 机械臂进入任何运动阶段（含 `continuous_obs`）时，必须比照 [`_LiveInferWorker.quiesce()`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L96-L107) 调用 `vlm_worker.quiesce()` 冻结后台 VLM 线程，严禁与实时抓取抢 RTX 4060 显存；
   - Ollama 服务强制锁死 `OLLAMA_MAX_LOADED_MODELS=1`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=q8_0`、`num_ctx=2048`，严防双 4B 模型同时驻留挤爆 8 GB 显存。

---

## 一、现状痛点、Phase 0 实测基线与双系统架构

### 1.1 现状痛点与 Phase 0 实测证据

| 编号 | 状态 | 痛点 / 实测结论 | 源码位置与实测量化依据 | 对应任务 |
|---|---|---|---|---|
| **P1** | 🔴 痛点 | 现有多选 IK 对物体语义、形态比例与邻域环境“近视” | [attitude_candidates.py#L1323-L1395](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1323-L1395) 9 项分中 8 项为机械臂运动学量，无法按水瓶/杯/手柄/薄片/侧邻遮挡主动切换策略 | **T2, T3** |
| **P2** | 🔴 痛点 | `top` / `side` 二选一不足以表达复杂角度与部位策略 | 复杂物体需同时决定倾角区间 `tilt_band`、切入方位 `approach_dir`、目标部位 `target_part`、开合轴 `open_axis_pref`、直立锁 `keep_upright` 与力度 `force_level` | **T2, T3** |
| **P3** | 🟢 基线 | D 盘双模型零污染部署与 RTX 4060 8 GB 共存压测已打通 | `/mnt/rebot/vlm/` 占 D 盘 `8.8 GB`（剩 `184 GB`），Linux `/` 保持 `72G/118G`（`~/.ollama` 不存在）；`qwen3-vl:4b-instruct` 冷加载 `4.30 s`、热推理 **`1.44~2.27 s`**、显存 `4281 MiB`，与 `yoloe-26l-seg.pt` (`640+1280`, `0.076 s`) 同卡共存峰值 **`4967 / 8188 MiB`**（余量 **`2.8 GB`**，零 OOM） | **T1, T2** |
| **P4** | 🟡 坑点 | `qwen3-vl:4b` Thinking 版长草稿耗时高，且双模型并驻显存飙升 | 实测原生 `qwen3-vl:4b` Thinking 版 `num_predict=600` 耗时 `23.44 s` 未出正文，切换时未限加载数显存升至 **`7198 MiB`**。因此默认锁死 `qwen3-vl:4b-instruct`，`start_vlm.sh` 加 `OLLAMA_MAX_LOADED_MODELS=1`，Thinking 版仅作按需 `deep` 模式 | **T1, T2** |
| **P5** | 🟡 坑点 | 系统代理拦截回环请求 & Prompt 硬不等式导致小模型口误 | `httpx.Client()` 未传 `trust_env=False` 会触发 SOCKS 代理缺少 `socksio` 报错；Prompt 写 `<=38mm` 等硬不等式时曾口误写出 `52mm<38mm` → 改为纯视觉形貌/邻域语义提示 | **T2, T5** |

### 1.2 双系统协同架构图（System 2 慢脑预判 + System 1 快底盘执行）

```text
  [D 盘独立进程 /mnt/rebot/vlm/start_vlm.sh]  OLLAMA_MAX_LOADED_MODELS=1, flash_attn=1, kv=q8_0
       ▲  HTTP /api/chat (httpx trust_env=False, num_ctx=2048, JSON Schema, <=2.8s)
       │
[空闲预览 live_ui.py] ──(主目标稳定 >0.4s 且漂移 <15mm)──▶ [L3 grasp_vlm_advisor.py: VlmAdvisorWorker]
  腕部 1.8× 邻域裁剪(<=448px JPEG)                         ├─ 双模式: fast(4b-instruct) / deep(4b)
  + YOLOE 类别 / 深度高宽距线索                           ├─ 输出 6 维策略 JSON (thought + 6 维度)
  + OpenCV HUD 叠字 + 按 V 键开关/重想                    ├─ 运动期 quiesce() 零冲突抢卡
       │                                                  └─ 断连/超时/conf<0.60 → 无感退回 auto
       ▼ (按 G：缓存命中 0 ms；未命中同步等待 <= timeout_s)
[L4 side_session.py:935 _call_select_attitude_grasp] ◀── apply_vlm_advice_to_att_cfg()
  仅对单次 G 派生临时 effective_att_cfg                     将 tilt_band/approach_dir/open_axis_pref 转为软偏置
  + 完整 vlm_advice (含 keep_upright/force_level) 写 info.json  C++ IkPlannerCore + side_gates 仍掌最终一票否决
```

---

## 二、分项实施规范（`T1..T6`）

### T1：D 盘服务显存加固与 `default.yaml` 配置段（`~25 行`）
1. **[start_vlm.sh](file:///mnt/rebot/vlm/start_vlm.sh)**：追加 `export OLLAMA_MAX_LOADED_MODELS=1`（确保切换 `fast`/`deep` 模型时不会同时在 8 GB 卡内驻留两份 4B 权重）。
2. **[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)**：在根目录（与 `yolo:` / `pick_and_place:` 同级）新增 `vlm_advisor:` 配置块（默认关闭，不改变任何既有字段）：
   ```yaml
   vlm_advisor:
     enabled: false                  # 仅显式传入 --vlm 时激活，默认逐位不变
     base_url: "http://127.0.0.1:11434"
     mode: "fast"                    # fast (qwen3-vl:4b-instruct) | deep (qwen3-vl:4b)
     fast_model: "qwen3-vl:4b-instruct"
     deep_model: "qwen3-vl:4b"
     num_ctx: 2048
     max_image_side_px: 448
     crop_expand_ratio: 1.8
     jpeg_quality: 85
     timeout_s: 2.8
     min_confidence: 0.60
     idle_stable_s: 0.40
     cache_pos_tol_m: 0.015
     cache_ttl_s: 15.0
     keep_alive: "10m"
     fast_num_predict: 180
     deep_num_predict: 1024
     require_server_on_startup: false
   ```

### T2：新增 L3 `utils/grasp_vlm_advisor.py`（`~280 行`）
- **职责与依赖边界**：L3 模块，仅可 import 标准库、`cv2`、`numpy`、`httpx` 与同层 L3 `utils.attitude_candidates`；**严禁 import 任何 L4 模块**。
- **核心类与函数签名**：
  1. `VlmAdvisorConfig`（dataclass）与 `parse_vlm_advisor_config(cfg: Optional[dict[str, Any]]) -> VlmAdvisorConfig`：严格校验 `mode in ("fast", "deep")`、数值边界（`num_ctx >= 512`、`max_image_side_px >= 128`、`crop_expand_ratio >= 1.0`、`timeout_s > 0`、`0.0 <= min_confidence <= 1.0`）、bool 类型（拒绝字符串/bool 混用），非法即抛 `ValueError`（fail-closed）。
  2. `GraspStrategyAdvice`（dataclass）与 `fallback_auto_advice(reason: str = "fallback") -> GraspStrategyAdvice`：
     - 字段：`thought: str`、`tilt_band: str`（`"vertical" | "steep_oblique" | "shallow_oblique" | "lateral" | "auto"`）、`approach_dir: str`（`"radial_out" | "from_left" | "from_right" | "auto"`）、`target_part: str`（`"center" | "body" | "handle" | "edge"`）、`open_axis_pref: str`（`"short" | "long" | "auto"`）、`keep_upright: bool`、`force_level: str`（`"gentle" | "normal" | "firm"`）、`confidence: float`、`source: str`（`"vlm" | "fallback"`）、`model: str`、`mode: str`、`latency_ms: float`、`cache_hit: bool`、`reason: str`。
  3. `prepare_vlm_crop_jpeg(color_bgr: np.ndarray, bbox_xyxy: Optional[Sequence[float]], *, max_side_px: int = 448, expand_ratio: float = 1.8, jpeg_quality: int = 85) -> bytes`：按检测框向四周扩 `expand_ratio` 倍（越界自动裁剪）并在图中细框高亮目标，长边等比缩至 `<= max_side_px` 编码为 JPEG。
  4. `build_grasp_strategy_prompt(geom_summary: dict[str, Any]) -> str`：传入 `class_name`、`height_mm`、`jaw_width_mm`、`object_length_mm`、`reach_mm`、`nearby_hint`（如有），**禁止出现硬数值不等式**（如 `<=38mm`），仅以物理形态（扁平贴桌 / 高瘦立放 / 瓶杯防洒 / 手柄局部 / 侧邻障碍遮挡）与语义常识引导推理，限制 `thought <= 35` 字中文。
  5. `OllamaGraspAdvisorClient`：
     - 构造内部 `httpx.Client(trust_env=False)`（彻底绕过环境 SOCKS 代理）；
     - `health_check(timeout_s: float = 0.8) -> tuple[bool, str]`：探测 `/api/tags` 并确认目标模型是否在列表内；
     - `infer(image_jpeg: bytes, geom_summary: dict[str, Any], *, mode_override: Optional[str] = None) -> GraspStrategyAdvice`：构造 `/api/chat` + Ollama `format` JSON Schema，严格校验 8 字段枚举与置信度；任何网络/超时/JSON 缺失异常直接返回 `fallback_auto_advice(...)`，绝不抛未捕获异常中断抓取。
  6. `VlmAdvisorWorker`（仿 [`_LiveInferWorker`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L31-L150) 容量-1 槽位线程安全架构）：
     - `submit(color_bgr, bbox_xyxy, geom_summary, xy_m)`：目标中心相对上次变化 `< cache_pos_tol_m` 且未过期时复用缓存；稳定停留超过 `idle_stable_s` 时触发单线程后台异步推理；
     - `get_cached(xy_m=None, class_name=None) -> Optional[GraspStrategyAdvice]`：按 `G` 键 `0 ms` 零阻塞读取（命中时标 `cache_hit=True`）；
     - `request_sync(color_bgr, bbox_xyxy, geom_summary, xy_m=None) -> GraspStrategyAdvice`：按 `G` 未命中缓存时同步执行一次短超时请求，超时直接降级 `fallback_auto_advice("timeout")`；
     - `quiesce()` / `resume()` / `close()` / `toggle_enabled()` / `request_force_refresh()`。

### T3：6 维策略 → 多选候选 IK 软偏置对接（`~95 行`）
1. **[utils/attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L115-L139)**、[`to_score_policy`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L340-L348)、[`compute_terms`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1323-L1395) 与 `score_total`：
   - 在 `AttitudeConfig` 与 `ScorePolicy` 新增默认完全惰性的 3 组软偏置字段（**向后兼容，默认值全为 `None` / `0.0`，未开 VLM 时逐位零变化**）：
     - `target_tilt_deg: Optional[float] = None` + `tilt_target_weight: float = 0.0`：按 `abs(cand.tilt_deg - target_tilt_deg) / 90.0` 在 `0°~65°` 全倾角连续谱上软锚定，**摆脱非此即彼二选一**；
     - `preferred_heading_sign: int = 0`（`-1` 左斜 / `+1` 右斜 / `0` 无偏好）+ `heading_pref_weight: float = 0.0`：按候选 `heading_offset_deg` 是否顺向轻加减分；
     - `preferred_open_axis: Optional[str] = None`（`"short" | "long" | None`）+ `open_axis_pref_weight: float = 0.0`：按候选 `open_axis` 轻加减分。
   - **顺带清理潜在短名单隐藏瑕疵（[attitude_candidates.py#L1764-L1765](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1764-L1765)）**：仅当 `att_cfg.active_preset != "prefer_side"` 且 `hit` 判定时，允许可行 `top` 直接视为短名单命中（防止 `auto` 模式下 `top` 胜者白重算全池）。
2. **`apply_vlm_advice_to_att_cfg(att_cfg: Optional[AttitudeConfig], advice: Optional[GraspStrategyAdvice], vlm_cfg: VlmAdvisorConfig) -> Optional[AttitudeConfig]`**（实现在 `utils/grasp_vlm_advisor.py`）：
   - 当 `att_cfg is None`、`advice is None`、`advice.source != "vlm"` 或 `advice.confidence < vlm_cfg.min_confidence` 时，**原样返回 `att_cfg`**；
   - 否则浅拷贝生成临时 `effective`（按置信度权重平滑缩放）：
     - `tilt_band` 连续映射：`vertical → target_tilt_deg=5.0, w=0.55`、`steep_oblique → 30.0, w=0.45`、`shallow_oblique → 48.0, w=0.45`、`lateral → 60.0, w=0.55`、`auto → None`；
     - `approach_dir` 映射：`from_left → preferred_heading_sign=-1, w=0.25`、`from_right → +1, w=0.25`、`radial_out → w=0`（放大 `radial_align` 负权偏好径向直入）；若 `from_left` / `from_right` 时临时 `param_sweep` 仅锁死 `heading_offset_deg=[0.0]`，则在**临时副本**的 `param_sweep` 中温和追加对应侧 `[-15.0]` 或 `[+15.0]` 候选供 `IkPlannerCore` 与 `side_gates` 检验是否真安全可行；
     - `open_axis_pref` 映射 `preferred_open_axis`（`"short"` / `"long"`，`w=0.20`）。

### T4：L4 入口参数、预览窗交互与共享抓取调度接线（`~115 行`）
1. **[scripts/main.py#L362](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L362)**：
   - 新增 CLI 参数 `--vlm`（`action="store_true"`）与 `--vlm-mode`（`choices=("fast", "deep")`, `default=None`）；
   - 互斥 fail-closed 门禁：若传入 `--vlm-mode` 而未传 `--vlm`，或 `--vlm` 与 `--IK` / `--teach` 同时传入，上电前直接 `parser.error(...)`（退出码 `2`）；
   - 在相机预览主循环中喂入最新检测框与帧给 `vlm_worker.submit(...)`；在 `_enter_motion_ui()` 调用 `vlm_worker.quiesce()`，运动回归后调用 `vlm_worker.resume()`，退出时 `vlm_worker.close()`；
   - 新增按键 **`V`**：默认运行态下按 `V` 可切换暂停/恢复（或若已开且长按/二次按时 `force_refresh()` 强制重想当前目标并打印完整 6 维中文 JSON）。
2. **[utils/live_ui.py#L870-L941](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L870-L941)**：
   - `prepare_live_startup(...)` 解析并校验 `vlm_cfg = parse_vlm_advisor_config(cfg)`；启用 `--vlm` 时执行一次非阻塞 `health_check()`：若 `require_server_on_startup=true` 且服务不可达则拒绝上电返回 `None`，默认 `false` 打印 `[VLM][WARN] 本地服务未连通，将自动退回纯几何选解`；
   - 预览窗 HUD 叠字渲染辅助函数 `draw_vlm_hud(disp, vlm_state_txt)`：在左上/下方留白叠加精简状态条 `[VLM:fast] lateral/radial (0.91) | OK`（OpenCV `putText` 仅画 ASCII 防乱码，中文完整 `thought` 随更新与按 `G`/`V` 时同步打印到终端）。
3. **[utils/side_session.py#L935-L985](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L935-L985)**：
   - 在所有选解唯一共享入口 `_call_select_attitude_grasp(...)` 增加可选关键字参数 `vlm_advice: Optional[Any] = None, vlm_cfg: Optional[Any] = None`（**默认值 `None`，保持所有既有调用方及单元测试签名兼容**）；
   - 仅当 `vlm_advice` 有效时临时派生 `effective_att_cfg` 传入 `select_fn`，并在 `stop_record` / `info.json` 写入完整 `vlm_advice` 审计块（含 `keep_upright`、`force_level`、`target_part`、`thought`、`latency_ms`、`cache_hit`，为后续放置端直立锁和夹爪力控直接留好数据源）。

### T5：L5 `Log/stop/` 离线试考与 Prompt 校准脚本（`~130 行`）
- **新增文件**：`reference/reBot-DevArm-Grasp/scripts/analysis/vlm_grasp_advisor_eval.py`
- **功能规范**：
  1. 支持 `--selftest`：使用合成图片 + Mock HTTP Handler 全离线自检所有解析、裁剪、6 维 JSON 校验与软偏置注入逻辑（退出码 `0`）；
  2. 支持 `--log-dir Log/stop --limit 15` 与 `--custom-dir <图片目录>`：批量调用本地 `http://127.0.0.1:11434` 评估 `Log/stop/` 真实抓取快照及自拍水瓶/杯子/工具图；
  3. 支持 `--modes fast,deep` 对比两种模式延迟（`P50/P95`）、JSON 合规率与 `nvidia-smi` 显存；支持 `--with-ik` 联动真实 RS URDF C++ `IkPlannerCore` 打印“无 VLM vs 注入 VLM 后”胜者 `family / tilt / open_axis` 对比表。

### T6：全套离线单测与架构登记三件套（`~190 行`）
1. **新增 `tests/test_vlm_advisor.py`**（纯离线 Mock，零服务/零硬件依赖）：
   - `parse_vlm_advisor_config` 合法默认值与越界/非法类型 `ValueError` 测试；
   - `prepare_vlm_crop_jpeg` 边界裁剪与长边 `<= 448` 缩放测试；
   - Mock HTTP server 验证：`httpx` 请求必须 `trust_env=False`（即使环境存在 `ALL_PROXY=socks5://127.0.0.1:9` 也不报错）、`fast`/`deep` payload 参数校验、超时/500/残缺 JSON/低置信均 fail-closed 返回 `fallback`；
   - `VlmAdvisorWorker` 后台缓存命中（`< 15 mm` 位置容差）、静止防抖、`quiesce()` 阻断测试；
   - `apply_vlm_advice_to_att_cfg` + `select_attitude_grasp` 联测：验证 `vertical`/`shallow_oblique`/`lateral` + `from_left`/`from_right` + `open_axis_pref` 能真实改变选解排序，同时 C++ / 碰撞 / `finger_floor` 门禁依然能一票否决不安全姿态；关闭 `--vlm` 时与原选解逐位一致；
   - `scripts/main.py` CLI 门禁测试：`--vlm-mode deep` 未带 `--vlm` 与 `--vlm --IK` 在上电前 `exit 2`；
   - 运行 `vlm_grasp_advisor_eval.py --selftest` 退出码 `0`。
2. **登记更新**：
   - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L29) 与 [tests/test_layering.py#L23-L26](file:///mnt/rebot/rebotRS/tests/test_layering.py#L23-L26) L3 注册表加入 `"grasp_vlm_advisor"`；
   - [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L39-L57) 与 [tests/test_scripts_layout.py#L30-L36](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L36) `ANALYSIS` 集合加入 `"vlm_grasp_advisor_eval.py"`；
   - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L230) 注释同步记录本单对 `config/default.yaml` 与 `scripts/main.py` 的改动范围。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（执行完成必跑且全过，零真机/零 Ollama 服务依赖）
```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS

# 1. 语法编译校验
$PY -m py_compile \
  $ROOT/reference/reBot-DevArm-Grasp/utils/grasp_vlm_advisor.py \
  $ROOT/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py \
  $ROOT/reference/reBot-DevArm-Grasp/utils/side_session.py \
  $ROOT/reference/reBot-DevArm-Grasp/utils/live_ui.py \
  $ROOT/reference/reBot-DevArm-Grasp/scripts/main.py \
  $ROOT/reference/reBot-DevArm-Grasp/scripts/analysis/vlm_grasp_advisor_eval.py \
  $ROOT/tests/test_vlm_advisor.py

# 2. 架构分层（零新增 FROZEN_EXCEPTIONS）与脚本布局门禁
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py -v

# 3. 上游逐字节完整性校验（退出码必须为 0）
$PY $ROOT/scripts/verify_sources.py

# 4. 离线评测脚本自检
$PY $ROOT/reference/reBot-DevArm-Grasp/scripts/analysis/vlm_grasp_advisor_eval.py --selftest

# 5. 定向单测 + 夹爪安全单测（0 skip / 0 fail）
$PY -m pytest -q \
  $ROOT/tests/test_vlm_advisor.py \
  $ROOT/tests/test_side_flag.py \
  $ROOT/tests/test_radial_scoring.py \
  $ROOT/tests/test_gripper_safety.py

# 6. 全量回归测试
$PY -m pytest -q $ROOT/tests/

# 7. 零越界保护断言（输出必须完全为空）
$GIT -C $ROOT diff --stat -- \
  reference/reBot-DevArm-Grasp/cpp_core/ \
  reference/reBot-DevArm-Grasp/utils/grasp_flow.py \
  reference/reBot-DevArm-Grasp/utils/place_flow.py \
  reference/reBot-DevArm-Grasp/utils/place_plan.py \
  tests/test_gripper_safety.py
```

### 3.2 分阶段实测与有支撑真机灰度（Stage A → B → C）

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（离线真实图试考，零上电）** | 终端 1 启 `/mnt/rebot/vlm/start_vlm.sh`；终端 2 跑 `vlm_grasp_advisor_eval.py --limit 15 --with-ik` 及自拍水瓶/杯子/扁块图 | `fast`（`qwen3-vl:4b-instruct`）单张热推理 P95 `< 2.5 s`、6 维 JSON 合规率 `100%`；能区分扁块 `vertical` vs 立瓶 `lateral + keep_upright=true`；验证 `deep` 模式正常触发且不引发显存并驻爆卡 |
| **Stage B（上电 `--vlm --dry-run` & `--vlm --stop`，有支撑不闭爪）** | 桌面摆扁块、立瓶/高块、紧邻障碍物；有独立支撑条件下按 `G` / `V` 观察 | 预览窗实时叠字 `[VLM:fast]` 且终端打印中文 `thought`；按 `G` 缓存命中耗时 `0 ms`；`nvidia-smi` 与 `yoloe-26l-seg.pt` 同卡峰值 `< 6.0 GB`；`pregrasp` 停位姿态与预期倾角/左右偏置一致 |
| **Stage C（有支撑混摆实抓 10 把 + 断连韧性核验）** | `python scripts/main.py --side --fast --vlm` 混摆实抓 10 把；再故意停掉 Ollama 服务按 `G` | `≥ 9/10 holding`，运动期间 `quiesce()` 生效、500 Hz 环与 60 Hz 伺服零抖动；`info.json` 完整保存 `vlm_advice`；停掉 Ollama 时仅打 WARN 并无感退回纯几何抓稳，零报错、零松爪 |

### 3.3 交付复用清单（执行完成交付时必须按本表填写）

| 复用 / 新增文件 | 函数 / 常量 | 行号 | 改动说明 |
|---|---|---|---|
| `config/default.yaml` | `vlm_advisor` | 待执行后回填 | 待执行后回填 |
| `utils/grasp_vlm_advisor.py` | `OllamaGraspAdvisorClient`、`VlmAdvisorWorker`、`apply_vlm_advice_to_att_cfg` | 待执行后回填 | 待执行后回填 |
| `utils/attitude_candidates.py` | `AttitudeConfig`、`ScorePolicy`、`compute_terms`、`select_attitude_grasp` | 待执行后回填 | 待执行后回填 |
| `utils/live_ui.py` / `side_session.py` / `scripts/main.py` | `prepare_live_startup`、`_call_select_attitude_grasp`、`parse_args` | 待执行后回填 | 待执行后回填 |
| `scripts/analysis/vlm_grasp_advisor_eval.py` | `main`、`--selftest` | 待执行后回填 | 待执行后回填 |
| `tests/test_vlm_advisor.py` + 登记三件套 | `LAYER_MODULES`、`ANALYSIS`、`ALLOWED_LOCAL_MODS` | 待执行后回填 | 待执行后回填 |
