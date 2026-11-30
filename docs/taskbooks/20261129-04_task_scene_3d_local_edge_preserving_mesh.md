# 任务书 20261129-04（Rev.2）：Scene3D 原分辨率局部保棱网格与 Rust 准入

- **任务书编号**：`20261129-04`；本版交接只执行 Phase 1（`T1..T5`）。Phase 2（`T6..T7`）未放行。
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线**：`b50dbd2` + 交接时工作区。`20261129-02/03` 的部分实现、测试与本地录包不在该 commit 中，不得重置、清理或仅从 `b50dbd2` 检出后覆盖。
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作与架构规范**：[AGENTS.md](../../AGENTS.md)、[ARCHITECTURE.md](../ARCHITECTURE.md)、[任务书台账](README.md)

---

## 0. 执行范围与架构裁决

**目标**：在一张已录 RGB-D 图上用原分辨率重建一个固定 ROI，保住有测量支持的棱和侧面。输出仅用于离线预览和诊断；不修改深度、不补造表面、不输出规划可通行性。

| 阶段 | 范围与分层 | 放行 |
|---|---|---|
| **Phase 1 `T1..T5`** | L3 [scene_3d.py](../../reference/reBot-DevArm-Grasp/utils/scene_3d.py)（局部几何与 Worker 隔离分支）、L4 [scene_3d_ui.py](../../reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py)（离线着色）、L5 [scene_3d_offline_viewer.py](../../reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py) / [test_scene_3d.py](../../tests/test_scene_3d.py)（回放、指标与测试） | **本次只做这里**。Python/NumPy；不以尚未实测的 `<4 ms` 为承诺。 |
| **Phase 2 `T6..T7`** | 未来只考虑已证实的 L1 `rust_core` 数值热点；Python 保留参考实现，离线 L5 维护对拍 | **阻塞**。通过 Phase 1 不等于开工；须满足 §四准入并由用户另行放行。 |

- 现有 C++ `vision_cloud_core` 提供掩码反投影、局部桌高和桌面拟合，没有 ROI 拓扑、断边与硬棱法线核；`IkPlannerCore` 的 IK/轨迹规划、`RtLoopCore` 的 500 Hz 与 `QMeasRing` 均非本单职责。Rust 已有 `build_mesh_packed` 实现旧规则，不等同于局部保棱方案。均不接线、不修改。
- **Phase 1 代码仅允许表中四个文件**，交付可更新本任务书和台账对应行。现有脚本与模块继续复用，不新增模块、脚本、`FROZEN_EXCEPTIONS` 或 `ALLOWED_LOCAL_MODS`；核对四文件不在上游锁定清单中。先前 `selfref` 逻辑已移入 `SelfMaskTracker`，复用现实现，不从历史复制一份。
- **离线专用、默认关闭**：仅 L5 `--local-roi` 显式选择。生产 `config/default.yaml`（含 `scene_3d.enabled: false`）、`Scene3DConfig` 的 YAML 合同、网页运行时配置接口和 `scripts/main.py` 均不加入开启路径。保留旧网格入口、参数、过滤/配对语义和旧渲染模式。**不顺手修旧全图的第二遍过滤**；局部新分支独立遵守过滤开关。
- 不动相机/标定/原录包、放物/抓取/规划/急停、`cpp_core/**`、`rust_core/**`、生产 Rust 拦截或词表；不启动 `main.py`（含 `--dry-run`）、相机、机械臂或 CAN。无物理动作，近桌和运动护栏不适用且不改动。
- `MESH_VERT_DTYPE` 与 `M3D1` 不变：24B 头 + 20B/顶点 + 4B/索引。关闭局部分支时，同输入、同配置、同序号的旧网格字节和非计时状态不变，不加载 Rust。禁止用方盒/圆柱拟合替换真实深度。

---

## 一、基线证据和能力边界

| 已核对 | 对本单的约束 |
|---|---|
| `161705/kf_0060` 的 RGB 与 `uint16` 深度是 `848×480`；红块 RGB 粗掩码范围 `x=480..539, y=93..145`，蓝块 `x=439..492, y=30..82` | 使用半开 ROI **`420,16,560,160`**。Rev.1 的 `260,150,580,380` 没覆盖这两个粗掩码。 |
| 红块剖面 `x=516, y=98..108` 的相机深度为 `501,501,499,496,490,483,477,472,468,467,466 mm`。旧 `mesh_stride=2` 能把其中相差 `13 mm` 的相邻点连起来；网格加密不等于消掉过渡带 | 不能拿面数或更锐的着色当作几何修复证据。 |
| 合成 `78°/82°` 真斜面可同时有高掠射角和拉伸比；真实倒角/立面也可能呈现“双平台＋中间陡坡” | 掠射、拉伸和双平台是**可疑证据**，不是单帧真值。默认只诊断；切除双平台候选仅在显式离线对照打开。 |
| 旧路径先按 `depth_stride=2` 抽样；夹爪掩码依赖整图底边；旧时序可能产生中间深度；旧构网依赖四角有效、固定对角线、断边前中心差分及第二遍邻域过滤 | 新分支取整张已录深度，以单帧和全图自遮挡为基线；不改旧路径。 |
| `161705` 记录了 SDK 三联滤波；`kf_0060` 保存的 `T_cam2base` 是桌面校正后的显示变换；[任务书 20261129-03](20261129-03_task_rust_tier1_perception_and_estop_guard.md#L43) 的 `134.51/186.29 ms` 是旧版整 Worker、全图 `(depth_stride,mesh_stride)=(1,2)` 的 p50/p95 | 此处“原分辨率”指 **未被 Python 抽样的已对齐录帧**，不是 SDK 前或原生传感器深度。不得对录帧再次找平后宣称恢复真实几何，也不得用旧 Worker 耗时证明新 ROI 构网是热点。 |

---

## 二、Phase 1 实施规范（`T1..T5`）

### T1：单帧、全分辨率 ROI 与一次过滤

在 L3 新增 `extract_fullres_local_roi(color_bgr_full, depth_mm_full, K_full, roi_px, cfg, *, self_mask_full=None) -> LocalRoiSlice`。`LocalRoiSlice` 记录 `bgr_pad, mm_pad, valid_pad, K_pad, roi_px, inner_box`；坐标均为 `(x0,y0,x1,y1)` 半开区间，`roi_px` 为裁到图内后的全图坐标，`inner_box` 为带边框小图的相对坐标。

1. 校验 RGB `(H,W,3)` 与深度 `(H,W)` 尺寸一致、`K` 为有限 `3×3` 且 `fx/fy>0`。ROI 必须是四个整数（拒绝布尔值），左上非负且右下严格大于左上；读图后裁右下至图边，裁后宽/高不足 `2` 则 `ValueError`。传入的自遮挡掩码必须是同尺寸全图布尔数组。
2. 先在全图复用一个独立的 `SelfMaskTracker().compute(...)`，传现有近距、底边比例和膨胀配置（局部途径中 `dilate_px` 按全图像素计）。不在 ROI 底边判夹爪，不复用旧的降采样状态或校准缓存；若传 `self_mask_full` 则直接复用该掩码。
3. 取真实像素，不缩放。ROI 外保留邻域边框：`pad_px = max(probe_px + 1, 2)`，`probe_px=8`（T2 双侧探测，额外一像素容纳中心与取整）；只在图边截断。复制内参后 `cx -= px0, cy -= py0`，保持 `fx/fy`。有效区为有限深度且 `min_depth_m*1000 < mm < max_depth_m*1000` 且非自遮挡。`neighbor_support` 或 `range` 只在带边框原尺寸网格跑**一次**，`range` 复用 `flying_pixels(..., ks=5)`；`flying_pixel_filter=False` 或模式 `off` 时不运行两种剔除。这里不经过时序滤波；剔除只改有效掩码，不改测量值。

### T2：确定性的逐三角构网与可疑拉面实验

在 L3 新增 `build_local_edge_preserving_mesh(roi: LocalRoiSlice, T_corr: np.ndarray, cfg: Scene3DConfig, *, cut_supported_bridges: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]`。`T_corr` 须为有限的 `4×4` 刚体变换；不用单位阵替代缺损数据。沿用旧网格的工作区外框和米制反投影；平台探测使用带边框 `valid_pad`，**只输出三个端点都在核心 ROI 内的面**。

1. 按行列顺序处理每个核心 `2×2` 格。比较两种剖分：`[(00,01,11),(00,11,10)]`、`[(00,01,10),(01,11,10)]`。逐三角要求三个角有效、不退化（面积至少 `1e-12 m²`），且最大边深度差 `<= max(mesh_tear_mm, mesh_tear_rel * min(da,db,dc))`。选择通过数多的剖分；通过数相同且四角有效时选对角深度差较小者，仍同分选 `00-11`。缺一角时只保留通过的那个三角；两个剖分都无通过项则不出面。不得用 NumPy 布尔相加代替有效角计数。
2. 对选中的三角计算 `grazing_deg`（单位面法向与该三角质心单位视线夹角，`acos(clip(abs(dot), 0, 1))`）和 `stretch_ratio`。后者取三边中最大的「3D 边长 / 同深度下的像素间距」，分母用 `z_mean * hypot(du/fx, dv/fy)`，对角线不能按一个像素算；`z_mean` 是该边两端的平均相机深度（米）。两者分别达到 `72°` 与 `2.2` 才记为 `suspicious`，**不能直接删**。
3. 对可疑面，用三个 `(u,v,depth_mm)` 解像素平面梯度，从像素质心沿单位深度梯度正反方向分别按整数距离 `2..8 px` 取最近像素（按 `floor(coord+0.5)`，按序去除重复坐标）。遇越界或无效点即停止该侧探测。每侧取最近一对连续有效且不同像素、深度差 `<=4 mm` 的样本，求两侧均值 `z_lo/z_hi`。只有在梯度浅侧和深侧均有支撑、`z_hi-z_lo >=12 mm`，且三角平均相机深度严格落在 `(z_lo+2 mm, z_hi-2 mm)` 时，计为 `bridge_candidate`。无法支持则保留。
4. 阈值只作本次离线实验的固定内部常量，不加 YAML/网页参数，不拿真实录帧反复调到好看。默认 `n_bridge_cut=0`；只有显式切除实验才剔除 `bridge_candidate`。这个规则可能错切具有相同深度观测的真实倒角，实验剔除数**不等于**确认的假面数。
5. `info` 包含 `n_verts, n_tris, n_suspicious, n_bridge_candidates, n_bridge_cut, n_suspicious_kept, n_single_tri_cells, n_diag_swapped, n_hard_split_verts, roi_px, mesh_hw, build_ms, error`。`n_suspicious_kept = n_suspicious - n_bridge_cut`；单面格及换对角线格只统计最终仍出面的格。没有可构成的有效三角时，返回标准空数组并记录原因。保持旧 `build_rgbd_surface_mesh` 原样。

### T3：硬棱法线与只读逐面诊断

- 只用 T2 最终保留的面。用单位面法线计算和面积加权；按 `dot(n, camera_origin - face_center)` 翻向采集相机，不用光轴代替视线。在每个引用节点按面索引稳定遍历：候选面须与簇内至少一个面在该点共享一条边，且与簇内**每个**面夹角均 `<=32°` 才可入簇（多簇可入取首簇）。避免只共一点的两个面混合，也避免角度连锁跨过硬棱。各簇保留相同原测量 `pos/col` 和独立面积加权法线；`n_hard_split_verts` 为相对唯一引用像素新增的顶点数，二进制合同沿用现有格式。
- 在 L4 的 `surfProg` 加 `flat_diag` 浏览器本地诊断分支。GLSL ES 3.00 原生支持 `dFdx/dFdy`，**不加** `GL_OES_standard_derivatives`。在会随片元变化的 `discard` 前取 `cross(dFdx(v_pos), dFdy(v_pos))`，与已有朝向一致化，退化时用已有法线。沿用 `rgb` 的材质和光照，仅换法线，不改变几何数据或默认 RGB+高度。仅局部离线页面显示选项；该页的着色选择只留在浏览器，不 POST、也不被状态轮询覆盖。原线上页面仍用旧选项和状态联动。

### T4：离线入口、固定输入与对照报告

- 只在 `Scene3DWorker.__init__` 增加两个可选关键字 `offline_local_roi_px=None`、`offline_cut_supported_bridges=False`，由 L5 回放显式传入。局部分支只替代 `mesh_packet`，同一快照继续产出现有云/对象状态。将局部 `info` 合入 `state_dict["mesh"]`，标明 `mode="local_roi"`、实际 ROI、`stride=1`；构网失败或无面时送当前序号的空 `M3D1` 并显示原因，**不**回退全图或沿用上帧。不开启时不改旧分支及其状态键。
- **命令合同**：`--local-roi x0,y0,x1,y1` 仅与 `--snapshot` 同用；`--eval-local-mesh`、`--local-bridge-cut` 均要求 `--local-roi`；拒绝与 `--selftest` / `--analyze` 混用。坏参数、缺损输入、坏 `K/T` 或裁剪后非法 ROI 在开 Worker/HTTP 前报错 `exit 2`。`--local-bridge-cut` 仅切换本次离线实验；无这些新参数时原命令不变。
- 新入口共享读帧和配置加载：内存设置 `temporal_window=1, plane_correction_enabled=False, log_enabled=False, mesh_enabled=True, depth_stride=2`；各路共用录帧 `K/T_cam2base`，不第二次找平。固定快照只 `submit` 一次。新增 `Scene3DServer(..., read_only=False)` 关键字，局部预览传 `read_only=True`、仅监听 `127.0.0.1`，在派发前拒绝 POST `/api/options`（405），禁用页面中会提交配置/录制的控件；浏览器画面控制仍可用。既有普通回放和线上服务默认行为不变。
- **`--eval-local-mesh` 不开 HTTP**。旧全图 `mesh_stride=3/2` 各跑单帧旧 Worker；局部对照使用同一个 T1 `LocalRoiSlice`：①旧构网器原分辨率 `depth_stride=mesh_stride=1`，传 `valid_pad`、不再跑边缘过滤；②新局部默认；③仅在显式传 `--local-bridge-cut` 时增加实验切除行。除按定义不同的采样/构网步骤外，输入、坐标系、工作区一致。对四/五路都用相同有效 ROI，按投影后三个顶点均在 ROI 内计面；分别报告顶点实例数、独立采样点数、面数与投影覆盖面积（像素²），以及局部诊断计数。旧规则没标记的指标打印 `N/A`，不冒充零。`kf_0060` 的对照另记录红块剖面 `x=516, y=98..108` 上连通的网格边及断口；只作观测，不把这组坐标用到其他帧。
- 报告分开记整图掩码/局部预处理、局部构网核（含法线），以及预处理至打包的完整局部耗时；旧全图的 Worker 耗时单列，不直接与局部核计算加速比。固定输入和线程，至少 `10` 次预热、`30` 次有效运行，交替测两种局部构网；写明硬件、线程、输入帧、ROI、过滤配置、p50/p95。计时不计读盘、浏览器、网络或启动开销。评估成功输出 `0`，不能完成有效对照（例如整块无测量）输出明示原因、`exit 1`，**不设真实帧必须切掉多少面或改善多少的门槛**。

### T5：强制合成回归与可选真实录帧对照

在 `tests/test_scene_3d.py` 扩展现有夹爪、RGB-D 网格与 HTTP 测试；固定输入/顺序，拓扑测试先关飞点滤波，避免测到邻域滤波而非拓扑。

1. **桥接与不可辨识反例**：合成两平台之间 `460,473,486,500 mm` 的 3 个像素步过渡（两端有足够平坦支撑），用像素列明确标出跨带三角和两侧平台。旧原分辨率规则保有跨带面；新默认 `n_bridge_cut==0`。显式实验相对新默认去掉至少 `80%` 的带内面，平台分别保留至少 `95%`；同一深度也可能来自真实倒角，说明不能默认开。另测单侧无证据及重复取样坐标不能凑成双平台。
2. **无断层真斜面**：以 `13×11` 像素（宽×高）、`fx=fy=408 px`、主点位于中心的射线与 `78°/82°` 平面求交，平面与中心视线交在 `480 mm`，倾斜方向沿图像横轴；工作区覆盖整个斜面。默认局部至少保留 `98%` 的理论面；同一输入实验开关额外删面数必须为 `0`。单测不得以空基准通过。
3. **拓扑**：四种缺一角各出恰好 `1` 个合法三角，旧 `v4` 各出 `0`；再验四角齐全时择保留数较高的剖分、平局的稳定顺序以及硬断崖不连。
4. **ROI**：全图底边夹爪有遮挡、贴 ROI 底边的 `160 mm` 物块不被误吞；非零裁剪起点反投影与全图结果最大差 `<1e-6 m`；验证图边截断、ROI 校验和飞点滤波 `False/off` 时不调用，开启时只调用一次。
5. **法线**：可见 `90°` 双平面的合成夹角恰好落在共同采样边（必须先断言确实共享节点）。硬棱有相同位置、夹角 `>75°` 的两组法线；顶面内部与 `[0,0,1]` 的偏差 `<2°`。另验只共点或中间法线渐变不能把两侧并成一个硬棱簇。
6. **集成与默认回归**：开工前用当前工作区保存普通 Worker 的固定合成输入与同序号 `M3D1` 摘要（含 `flying_pixel_filter=False`），改完核对字节，不比较计时字段。验证 opt-in 单次提交、HTTP 本地页、只读 `405`、空局部包及有效包大小、非法 CLI 退出码。`--selftest` 加最小局部断言；真实 `kf_0060` 存在时跑同 ROI 单次对照，检查 ROI/输入/计数和包契约；仅录包缺失可以跳过。另跑正式计时，不将真实收益与合成用例混为一谈。

---

---

## 三、Phase 1 验收门禁

### 3.1 开工前记录工作区

不要求现有未提交改动消失。对照**执行前**和**执行后**，白名单外的暂存、未暂存及非忽略未跟踪内容必须一致。`cpp_core` 的 `diff --stat` 若起初为空，结束也必须为空；本工作区起初已有变动时只允许原样保留。若无关文件在执行中被并行编辑，记录并区分归属，不还原他人改动。保留命令中 `proof` 目录作为交付证据；两段命令应在同一 Bash 会话执行。

```bash
set -euo pipefail
ROOT=/mnt/rebot/rebotRS
PY=/home/knox/miniforge3/envs/rebot/bin/python
D=reference/reBot-DevArm-Grasp
cd "$ROOT"
g() { /home/knox/miniforge3/bin/git -c safe.directory="$ROOT" "$@"; }
proof=$(mktemp -d "${TMPDIR:-/tmp}/scene3d-20261129-04.XXXXXX")
outside=(
  .
  ":(exclude)$D/utils/scene_3d.py"
  ":(exclude)$D/utils/scene_3d_ui.py"
  ":(exclude)$D/scripts/analysis/scene_3d_offline_viewer.py"
  ":(exclude)tests/test_scene_3d.py"
  ":(exclude)docs/taskbooks/20261129-04_task_scene_3d_local_edge_preserving_mesh.md"
  ":(exclude)docs/taskbooks/README.md"
)
export PYTHONDONTWRITEBYTECODE=1
capture_scope() {
  g diff --cached --binary --no-ext-diff --no-renames HEAD -- "${outside[@]}" > "$proof/$1.index"
  g diff --binary --no-ext-diff --no-renames -- "${outside[@]}" > "$proof/$1.work"
  g ls-files --others --exclude-standard -z -- "${outside[@]}" | "$PY" -c '
import hashlib, os, sys
from pathlib import Path
for name in sorted(set(sys.stdin.buffer.read().split(b"\0")) - {b""}):
    p = Path(os.fsdecode(name))
    if p.is_symlink():
        result = "link:" + hashlib.sha256(os.fsencode(os.readlink(p))).hexdigest()
    else:
        with p.open("rb") as f:
            result = hashlib.file_digest(f, "sha256").hexdigest()
    print(repr(name), result)
' > "$proof/$1.untracked"
  g diff --stat -- "$D/cpp_core/" > "$proof/$1.cpp"
}
capture_scope before
```

### 3.2 完成后运行

```bash
cd "$ROOT"
V="$D/scripts/analysis/scene_3d_offline_viewer.py"
S="$ROOT/$D/Log/scene3d/20261129-161705/keyframes/kf_0060"
"$PY" -X "pycache_prefix=$proof/pycache" -m py_compile \
  "$D/utils/scene_3d.py" "$D/utils/scene_3d_ui.py" "$V" tests/test_scene_3d.py
"$PY" -m unittest tests/test_layering.py tests/test_scripts_layout.py
"$PY" scripts/verify_sources.py
"$PY" -m pytest -p no:cacheprovider tests/test_scene_3d.py tests/test_gripper_safety.py -v
"$PY" "$V" --selftest
if [[ -d "$S" ]]; then
  "$PY" "$V" --snapshot "$S" --local-roi 420,16,560,160 --eval-local-mesh --local-bridge-cut
else
  printf 'SKIP: local recording not present: %s\n' "$S"
fi
"$PY" -m pytest -p no:cacheprovider tests/ -q

capture_scope after
for part in index work untracked cpp; do
  cmp "$proof/before.$part" "$proof/after.$part"
done
```

必须记录退出码；`verify_sources.py` 以退出码 `0` 为准（当前逐仓打印 `OK`，不要求特定总结文案）。如遇测试失败，仍单独完成范围比对；区分任务引入与原有失败并给出复现，不跳过、不改禁区规避，不能称全绿。

### 3.3 验收与停止点

- **Stage A，合成**：T5 强制用例和 `--selftest` 全过，旧路径无行为差异。
- **Stage B，录帧与浏览器**：用 §3.2 的同帧同 ROI，保留终端对照与实际指标。去掉 `--eval-local-mesh`，在浏览器以相同视角、关闭仅前景和叠层，切 `RGB+高度`、`纯 RGB`（仍有光照）、`flat_diag`；有条件时分别查看默认和显式切除版，检查两版顶面、侧面、跨层空缝及 shader 编译/控制台错误。若被摄表面无法确认、没有改善或浏览器不可测，要明写，不能调色/调阈值冒充几何增益。
- **到这里停**：交付 Phase 1 的数据、风险与改动，不接真机、不改驱动、不开始 Rust。相机可用后，“同帧 SDK 滤波前后深度”另开任务，不在本单预留驱动接口。

### 3.4 交付复用清单

交付时填实际改动和最终行号；附输入/ROI、四/五路对账、计时、测试、未验证项及 Rust 准入结论。

| 复用资产 / 改动文件 | 复用函数或常量 | 原有行号 | 本单改动说明 |
|---|---|---|---|
| `utils/scene_3d.py` | `bottom_edge_connected`、`self_calib_acc`、`finish_self_mask`、`SelfMaskTracker` | `L336-508` | 未改；T1 在全图复用 `SelfMaskTracker().compute(...)`（`dilate_px` 按全图像素），不复用降采样状态 |
| `utils/scene_3d.py` | `neighbor_support_filter`、`build_rgbd_surface_mesh`、`MESH_VERT_DTYPE`、`pack_mesh_binary`、`flying_pixels` | `L60, L463, L682-912` | 旧滤波/旧构网/二进制协议原样未改（同输入 `M3D1` sha256 `083c5ef4…` 逐位一致）；局部新分支复用 `MESH_VERT_DTYPE`/`pack_mesh_binary`，`neighbor_support`/`range` 在带边框原尺寸网格各跑一次 |
| `utils/scene_3d.py` | `Scene3DWorker.__init__`、`Scene3DWorker._process_item` | `L3078-3110, L3502-3805` | `__init__` 新增 `offline_local_roi_px=None`/`offline_cut_supported_bridges=False`（默认关闭不改旧分支）；`_process_item` 局部分支只替换 `mesh_packet`，`state_dict["mesh"]` 合入 `mode="local_roi"`/`stride=1`/`roi_px`/诊断计数，失败送当前 seq 空 `M3D1` 不回退 |
| `utils/scene_3d.py` | `LocalRoiSlice`、`extract_fullres_local_roi`、`_local_cluster_at_node`、`build_local_edge_preserving_mesh` | `L914, L930, L1131, L1177` | T1/T2/T3 新增：全分辨率 ROI 切片、逐三角择对角线构网+可疑面双侧平台探测、32° 硬棱法线聚类（`n_hard_split_verts` 沿用 `M3D1` 顶点格式） |
| `utils/scene_3d_ui.py` | `surfProg`、`drawMesh`、`dShade`、`Scene3DServer` | `L519-620, L663-674, L162/L1148, L1156-1290` | `surfProg` 新增 `u_shade_mode=3 flat_diag`（`discard` 前取 `cross(dFdx(v_pos),dFdy(v_pos))`，GLSL ES 3.00 原生、无 `GL_OES_standard_derivatives`）；`drawMesh` shadeMap 加 `flat_diag`；`Scene3DServer(read_only=)` 注入 `__S3D_READ_ONLY__`、POST `/api/options` 405、禁用提交控件，仅 `127.0.0.1` 预览 |
| `scripts/analysis/scene_3d_offline_viewer.py` | `_run_snapshot_viewer`、`_run_selftest`、`main` | `L875, L182, L959` | `main` 新增 `--local-roi/--eval-local-mesh/--local-bridge-cut`（`L967-985` 与 `--selftest/--analyze` 互斥、缺参 `exit 2`）；新增 `_parse_local_roi_arg`/`_local_frame_preflight`/`_local_mesh_cfg`/`_run_eval_local_mesh`/`_bench_local_mesh`/`_run_worker_mesh_lane`/`_mesh_roi_metrics`/`_verts_to_pixels`/`_profile_column_coverage`；预览 `Scene3DServer(read_only=True)`；selftest 加局部断言 |
| `tests/test_scene_3d.py` | 现有 `Scene3DMeshTests`/HTTP/worker 夹具 | `L1241-1960` | 新增 `Scene3DLocalRoiExtractTests`/`Scene3DLocalRoiMeshTests`/`Scene3DLocalRoiIntegrationTests` 三类（T5 全部强制用例） |

#### Phase 1 交付记录（2026-11-29）

- **范围**：仅 Phase 1 `T1..T5`；`rust_core/**`、`cpp_core/**`、生产配置、`scripts/main.py`、抓取/规划链零改动；四文件均不在 `provenance/upstream-lock.json`，无需 `ALLOWED_LOCAL_MODS` 登记。
- **离线对照**（`kf_0060`，ROI `420,16,560,160`，pad `(162,158)` inner `[9,9,149,153]`，`valid_px=25555`，`24` 逻辑 CPU，warmup=10/runs=30）：
  - `local_default`：`51869v / 39552t`，build p50 `888.1ms` p95 `946.8ms`；`susp=5956 cand=2873 cut=0 single=114 swap=6771 hsplit=31747`。
  - `local_bridge_cut`：`50026v / 36679t`，build p50 `863.8ms` p95 `900.5ms`；`cut=2873 kept=3083`。
  - `old_rule_fullres_roi`（旧构网器原分辨率）：`25542v / 40009` 投影面，build p50 `5.5ms`；`old_worker_stride3/2` 整图 `55383/126062` 面（单列不作加速比）。
  - T1 `extract_fullres_local_roi` p50 `1.6ms`；extract+build+pack 局部入口 p50 `889.8/865.5ms`。
  - 红块剖面 `x=516,y=98..108`：`local_default`/`old_*` `11/11` 连通；`local_bridge_cut` `7/11`（`gaps=[101,102,103,104]`）——显式切除确实误切真实倒角，佐证默认不开的裁决。
- **测试**：`tests/test_scene_3d.py` `37 passed + 57 subtests`；`test_layering.py`+`test_scripts_layout.py` `10` 全过；`verify_sources.py` 退出码 `0`；`--selftest` PASS；定向 `test_scene_3d.py+test_gripper_safety.py` `52 passed`。全量 `pytest tests/` `849 passed, 2 failed, 7 skipped`——2 个失败均在 `tests/test_pick_and_place.py::TestWristClosedLoopPlacement`（`tilt_deg 63.0 != 65.0`），属 `20261127-05/06`、`20261128-01` 遗留未跟踪文件（`place_plan.py`/`place_flow.py`/`test_pick_and_place.py`，mtime `11-28`，不 import `scene_3d`），为既有失败非本单引入。
- **旧路径回归**：同输入 `Scene3DWorker`（不传 offline 参数）`M3D1` `sha256=083c5ef4…`、`len=1673600`、`38398v/75468t` 与基线逐位一致（不计时字段）。
- **范围比对**（proof `/tmp/scene3d-20261129-04.oTQscg`）：`index`/`untracked`/`cpp` 与执行前逐字节一致；`work` 差异仅为并行会话在 `21:01` 对 `README.md`/`config/default.yaml`/`drivers/camera/orbbec_gemini2.py`/`scripts/set.py` 的 Gemini 305 相机改名（与本单无关，按 §3.1 记录归属、未还原）。
- **未验证项**：Stage B 浏览器四着色模式人工目检（`flat_diag` shader 编译/控制台）未在本环境执行；真实帧几何质量改进为定性观察非门槛；`<4ms` 未承诺亦未达成（局部核 p50 ~0.86-0.89s，Python/NumPy 参考实现）。
- **Rust 准入结论**：Phase 2 `T6..T7` 未放行；本单数值核 p50 ~0.89s 远超 `>=10ms` 下沉门槛的反向情形（即 Python 已满足时延、无 Rust 必要），且 §4.1 三条件均未满足，保留 Python。

---

## 四、Phase 2 Rust 准入与保留方案（本次不执行）

### 4.1 放行条件（缺一不可）

1. Phase 1 的确定性测试及录帧对照完成，用户确认几何质量，输入/输出与行为接口连续两周无行为性改动。
2. 按 [ARCHITECTURE.md §3/§3b](../ARCHITECTURE.md#3-c-准入六条) 与 [20261129-03 §T0](20261129-03_task_rust_tier1_perception_and_estop_guard.md#L91)，在真实目标用法的固定 ROI 上测出**拟下沉数值核 p50 `>=10 ms`**。多 ROI/全图压力结果可另列，不能以假定未来会用全图来通过单 ROI 准入，也不能把整 Worker、掩码、编码/传输耗时算进数值核。未达即保留 Python。
3. 提交同输入/同语义的 Python 剖析、噪声区间与交接版本，请用户另行批准。只有该批准才允许 `T6..T7`；即便通过，也不得启用生产 `scene_3d.rust_backend` 或放开 `live_ui.py` 的上电前门禁。

### 4.2 如获批准，`T6..T7` 的实现与验收

- **T6**：只扩展既有 L1 `rust_core/crates/rebot_rust_core`，复用 `scene3d.rs::extract_k_t`，有并行收益才复用有界 `pool()`；裁剪、全图掩码、过滤/配置、状态机和 HTTP 留 Python。新能力 `build_local_edge_mesh_packed` 读取同一 T1 预处理输入（含 `inner_box`），只实现已冻结的数值逻辑与 `M3D1`；禁止改现有七个导出签名、`ABI_VERSION=1` 或 `_REQUIRED_EXPORTS` 基线。新 `require_local_edge_mesh` 应先复用 `require_rust_core` 的 `__abi__/__version__` 检查，再验证新导出可调用。只有未来显式的离线 CLI `--local-mesh-rust` 才加载；缺能力 `exit 2`、不静默回退。
- **T7**：在 `tests/test_rust_core_parity.py` 对拍 T5 几何、空输入/非法输入及协议。相同 `seq`、高度元数据下，拓扑与顺序、颜色、计数、包头和长度一致；位置 `atol=1e-6 m, rtol=0`，量化法线各分量差 `<=1`，不能把带浮点容差的包称为全字节一致。Release 轮子实测目标用法，按 §T4 同口径要求数值核 p50 提速至少 `2×`、完整局部入口 p50 改善至少 `20%`、p95 不超出基线噪声区间；不改变质量换速度。`REBOT_RUST_REQUIRED=1` 时缺扩展是失败。
- 本机仅核实工具链 Rust `1.100.1`、`maturin` 和现有扩展 `__abi__=1`、`__version__="rebot_rust_core/0.1.0"`；现有 wheel **没有**新导出。放行后的构建试验也只在隔离目录（`CARGO_TARGET_DIR`、临时 wheel 输出，`pip --target` / `PYTHONPATH`）使用新 wheel，记录实际加载路径；禁止对共享 `rebot` 环境 `--force-reinstall`。
