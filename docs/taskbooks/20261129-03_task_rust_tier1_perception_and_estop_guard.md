# 任务书 `20261129-03`：第一档模块 Rust 重构（建图核、放置栅格核、软件急停监听离线原型）

> **执行裁决**：可先执行 T0、离线 T1/T2 与 T3。感知后端接入生产入口和 Stage C 受接口稳定、离线回归及现场安全门禁约束。T3 不接带电系统，不宣称能在主进程死锁或退出时停臂。

## 0. 基线、架构裁决与硬红线

### 0.1 仓库与环境（源码与离线核验）

- 仓库 `/mnt/rebot/rebotRS`；主开发目录 `reference/reBot-DevArm-Grasp/`（下文的 `utils/`、`cpp_core/`、镜像脚本路径相对此目录）。协作规范：[AGENTS.md](../../AGENTS.md)、[ARCHITECTURE.md](../ARCHITECTURE.md)、[任务书台账](README.md)。
- `HEAD=b50dbd2`，开发真源为当前工作树：建图、放置模块含未跟踪文件；`cpp_core/` 等已有未提交改动。T0 先记录源码和保护路径快照，不清工作树，不用 `HEAD` 覆盖现有文件。
- 使用 `/home/knox/miniforge3/envs/rebot/bin/python`（Python `3.12.15`，`numpy 2.5.4`、`scipy 1.18.1`、`cv2 4.10.0`）及 `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`。
- 核验时 `/` 可用约 `52G`、`/mnt/rebot` 约 `184G`；PATH 与约定路径未发现 `rustc`、`cargo`、`maturin`。工具链和构建缓存放到 `/mnt/rebot`；`maturin` 与待测 wheel 安装在指定 Python 环境，不承诺系统盘零占用。

### 0.2 C++ / Python / Rust 边界

| 既有能力 | 零改动复用裁决 |
|---|---|
| `cpp_core/include/{ik_planner_core,smooth_traj_core}.hpp`、`src/bindings_{planner,traj}.cpp` | 保留批量 IK/间隙及 `planPhaseSyncPtp`、支持任意目标变换的 `planBlendedLiftReturn`、`planC2Retarget`。放物继续用现有 `select_best_place_plan`、C++ 裁判与运动链，Rust 不做 IK、裁判或轨迹。 |
| `cpp_core/include/rt_loop_core.hpp`、`src/bindings_rt.cpp` | 保留 500 Hz 环、实测关节环形缓冲/查询、摩擦/惯性/payload。`notify_estop()` 由 Python `EStop.trigger()` 调用、设置原子标志；急停接管 tick 仍回调 Python、需要 GIL。这不是进程外急停接口。 |
| `cpp_core/include/vision_cloud_core.hpp`、`src/bindings_vision.cpp` | `base_frame_grasp.flying_pixels` 已能分发到 C++，T2 保留，不复制 5×5 实现。现有点云/桌面测量继续复用；`mask_cloud_base`、`fit_table_plane_base` 的掩码、采样和拟合语义不同，不能直接替换建图成网/ESDF 或放置局部栅格最小二乘。 |
| `backup/pre-purge-20261107`、当前 Python 真源 | 复用已经回收进现行模块的过滤、分割及跟踪逻辑，不重建历史模块。T3 对照 `EvdevChord.feed`、`UdpTrigger` 和假电机链，不写第二套急停状态机。 |

本单零 C++ 改动。对新 L1 Rust 内核沿用架构 §3 的六条准入：可重跑的热点数据（纳入下沉的热路径 `>=10 ms`）、行为接口稳定两周、保留 Python 基准、默认关闭且上电前 fail-closed、离线对拍/性能/故障注入、显式灰度后再由用户决定是否改默认。`20261129-02` 网格契约是当日变更，不满足两周；**T0 记录契约冻结点，未满足稳定期且未获明确准入例外前，只做离线原型与回放，不接生产后端、不跑带电灰度。** T3 是离线 I/O 适配，不以进程隔离声称实时或安全资质。

### 0.3 分层、默认值与保护范围

- `rust_core/crates/rebot_rust_core/` 与 `rust_core/__init__.py` 加载门面属 L1；`rust_core/crates/rebot_estop_guard/` 二进制原型属 L2，只由 L5 测试/检查脚本拉起。`scene_3d.py`、`place_plan.py` 仍属 L3；`scripts/main.py`、`utils/live_ui.py` 只做 L4 CLI、预检和透传。不新增 `utils/*.py`。
- 登记 `docs/ARCHITECTURE.md` 的 Rust 准入、目录和后端矩阵。`tests/test_layering.py` 除 `EXTERNAL_LAYER["rust_core"] = 1` 外，须让 `_norm_module` 识别 `rust_core` 及子模块，检查 L1 门面自身依赖；验证 L3→L1 被收集、L1→L2 被拒。禁止新增 `FROZEN_EXCEPTIONS`。
- 禁改 `cpp_core/**`、`reference/reBotArm_control_py/**`、`drivers/robot/grasp_driver.py`、`utils/{estop,rt_backend,safe_exit,grasp_flow,place_flow,scene_3d_ui}.py`、`tests/test_gripper_safety.py`。保留 Python 基准、协议、生产参数、YOLO 词表与运动/夹爪语义。
- `scene_3d.rust_backend`、`pick_and_place.closed_loop.rust_backend` 默认 `false`；`estop.rust_guard.enabled` 默认 `false`、仅供离线检查。`main.py` 遇守护开关 `true` 一律在上电前退出 `2`。关闭时不加载 Rust、不启动守护；显式开启失败时不静默切后端。

## 一、热点与验收口径

已核验 `Log/stop/20261128-181936_light_blue_coffee_cup/` 存在 RGB、深度、内外参与关节记录，但被 Git 忽略。旧稿报建图 `92.01/110.72 ms`、ESDF `32.8 ms`、网格 `15.9/35.6 ms`、时序去噪 `11.6 ms`、放置 `22.86 ms`（表面准备 `19.3 ms`），未附可复现的完整配置、实参和分项 profile，先按 §3 重测。累计 profile 不重复加父子耗时。按旧稿建图所列 `75%` 覆盖，即使该部分耗时归零，`92.01 ms` 仍剩约 `23 ms`；`18/22 ms` 和放置 `2 ms` 只是探索目标，不当承诺或交付门槛。

| 优先级 | 核验结果与裁决 |
|---|---|
| 建图 | 优先测体素中心反投影分类/EDT 和真实网格；时序/邻域、独立反投影、打包分别量。明确 `depth_stride` 与 `mesh_stride`，记录实际送入网格的形状、顶点及面数，不把压力配置当默认。 |
| 放置 | 先比较 `_zone_contains_xy` 向量化、`_median_known_3x3` 与分桶，再决定是否下沉 yaw。`filter2D` 和形态学已是原生 OpenCV；任意旋转足迹不是可直接用积分图替换的轴对齐矩形。 |
| HTTP | `_ThreadingHttpServer` 和 WebGL2 不改。先保留 `pack_scene_binary`；`S3D1` 还要读独立生成的 raw/denoised 点云，不能在 ESDF 子核内完整生成。Rust 直写 Python `bytes` 可减少中间拷贝，不声称 NumPy/Rust/HTTP 端到端零拷贝。 |
| 急停 | 进程外能采集事件、检测心跳丢失；转发仍依赖健康且能调度的 Python `UdpTrigger`。Python 死锁、长时间卡住或退出时，不保证冻结、慢速回溯或保持。 |

**本次复测（用于交叉核验，不是隔离环境交付基准）**：无硬件 I/O、各 10 次预热 + 30 次 wall-time 样本，OpenBLAS/OMP/OpenCV 单线程，本轮与回归测试并行。`181936` 原始帧 `848×480`，原 worker `_process_item`、默认滤波配置、关 raw/录包；`(depth_stride,mesh_stride)` 为 `(2,3)` 时 `55.31/78.59 ms`（p50/p95，`54,026` 面），`(2,2)` 时 `57.97/81.47 ms`（`123,889` 面），压力 `(1,3)` / `(1,2)` 时为 `128.03/187.48 ms` / `134.51/186.29 ms`。放置沿用 `test_pick_and_place.py:1780–1797` 的 `195242` 回放和 `(0.45,-0.05)`，得到 18 个有效候选，关/开 C++ 视觉为 `14.18/15.53 ms` / `14.06/15.56 ms`。这两组真实录包适用不同任务，不能把旧稿单次数字当固定基线或直接比较为 Rust 提速。

## 二、分项实施（T0–T5）

### T0：基线、工具链与 Workspace

- 先存档现有 worktree、输入与 §3.1 的基准结果。安装并记录确切 Rust、`maturin`、PyO3/`numpy` crate 版本，选用支持 CPython 3.12 / NumPy 2.x 的组合并验证 import。Rust 位置：`RUSTUP_HOME=/mnt/rebot/.rust/rustup`、`CARGO_HOME=/mnt/rebot/.rust/cargo`；`rustup-init -y --no-modify-path`，不改用户默认 shell 配置。不在上电流程安装、编译或拉依赖。
- 新建 `rust_core/{Cargo.toml,Cargo.lock,rust-toolchain.toml,README.md,__init__.py}` 与两个 crate，提交锁文件；忽略 `rust_core/{target,bin}/`。数值扩展用 PyO3 + `numpy` + rayon，守护二进制用 `std` + `libc`；明确 `[[bin]] name = "rebot-estop-guard"`。数值 crate 默认可运行 Rust 单测，wheel 构建时才打开 `pyo3/extension-module`，避免测试链接缺少 `libpython`。wheel 的模块名、`#[pymodule]` 与加载器统一为 `_rebot_rust_core`。
- 门面惰性加载，`require_rust_core()` 校验 ABI/API 版本、所需导出和能力，不硬编码裸 `.so` 后缀。构建使用独立 wheel 输出目录，由指定解释器装到 `rebot` 环境，不依赖 `maturin develop` 自动发现环境。

### T1：`scene_3d` 数值内核（L1）

- `scene3d.rs` 优先实现体素/EDT 和成网；再按实测决定时序中值、邻域和 `backproject_pixels` 是否纳入。输入明确 dtype、shape、步幅/所有权、有限内外参、索引与分配上限。深度 `0`、`NaN`、`±inf` 是可预期无效像素，不当整帧非法。释放 GIL 前取得 Rust 自有或经证明稳定的输入，登记转换与拷贝开销；使用有界线程池，不占尽 CPU、不得劣化既有 RT/推理链。
- `build_voxel_esdf_core` 按原始体素中心投影逐 voxel 分类，不能换成像素射线 DDA。保留 `np.rint` 最近偶数取整、遮挡阈值、`grid=0` 未分类与 `FREE=1/OCC=2/UNKNOWN=3` 区别、占据覆盖、6 邻域团簇剔除、体素索引/顺序与原始均色。EDT 使用占据和遮挡并集，保留无障碍时全 `1.0 m`、切片高度及全部返回键（含 `ix/iy/iz`、`esdf_slice_z_m`、`fg_keep`）。可用三轴精确 EDT，不另造符号距离规则。
- `build_rgbd_surface_mesh_packed` 按现有双 stride、掩码和保边回调的效果生成真深度网格。保持阈值、法线 fallback 和量化、A 面整组在 B 面整组之前、紧缩后的顶点/索引顺序。公开 `build_rgbd_surface_mesh` 的 `(verts, tris, mesh_info)` 不变；仅 worker 可消费 packed 路径，必须保留原本 `mesh_info` 键、错误/空包语义、`M3D1` 24 B 头（`n_idx`，非三角数）、20 B/顶点、little-endian 索引。仅在打包被独立证实为热点时，另加与最终点云同级的 `S3D1` packer 并对拍，HTTP 不改。
- 时序窗合法范围是 `1..15`；若下沉，`1..5` 可用栈上优化，`6..15` 也必须对拍。有效深度为严格 `min_mm < d < max_mm`；按当前 buffer 实际长度 `ceil(T/2)`，偶数有效值取两中值均值。Python 保留 deque、运动/shape reset、开关、自遮挡与统计；`neighbor_support` 是 remove mask，`range/off` 仍走原有分支。独立反投影若下沉，覆盖 raw/denoised 路径与采样顺序。

### T2：`place_plan` 放置表面栅格（L1）

- `place_grid.rs` 先切最重的纯数值子段：`_zone_contains_xy` 栅格、分桶/分位和已知邻域中值。沿用现有 5×5 `flying_pixels` 及 C++ 分发；保留 Python 的 ROI/高位自遮挡流程、表面高度先验、`_fit_tilted_plane_from_cells`、数据类与判定。填洞和障碍/粗糙度若归并，保持两轮反馈、各种边界和 strict/soft 掩码语义，不能把 unknown 当 free。
- `analyze_place_depth` 与 `analyze_place_depth_multi_yaw` 均覆盖。只有 yaw 热路径达准入且较现有 OpenCV 整链收益明确时，才增加批量 yaw 私有接口：输入 Python 已排好的 yaw、足迹/偏好和现有尺寸，逐 yaw 返回完整有序候选及 `too_big`；保持 anchor/padding、5%–95% 分位、等分时行优先的稳定次序。180° 分支、去重、朝外优先、空间多样化、截断和状态机继续由 Python 处理；不能先截 Top-K 再做多样化。
- 非法传感输入沿用原 `PlaceSurfaceDecision`；预检后若新后端运行时异常或输出不合法，记录并返回明确 `ok=False`，进入现有 `_abort`，不降级至未经验证的候选，不留异常穿过持物流程直接落入全局退出。禁止捕获 `EStopAbort`（`BaseException`）或削弱原有拒放条件。用假驱动注入异常与拒绝结果，证明规划/IK/下放失败绝不半空松爪，能安全退回 `ready` 才退，否则刚性保持并由操作员接管。

### T3：`rebot-estop-guard` 软件热键代理与心跳诊断（仅离线）

- 二进制前台运行，由 L5 检查器管理，不安装成系统服务。Linux `epoll` 监听合格 evdev 键盘，周期重扫；覆盖按下/松开、左右 Ctrl、重复按键、多键盘、拔出后清状态、重插与权限错误。注入接口供测试专用，注入模式不开真实 evdev；使用合成事件或假输入 FD，不依赖机器上的键盘或 `/dev/input` 权限。
- 检查器先绑定回环 `UdpTrigger` 测试端口（不抢占生产 `47811`），接到**无硬件的** `EStop`；子进程在版本化、可超时的握手后只转发真实 chord 的 `REBOT_ESTOP:Ctrl+Space(rust-evdev)`。验证按一次只投一次；不能将重复报文当作急停重试，因为 `EStop.trigger()` 在 `RETRACE` 时会切换暂停/恢复。
- 心跳用继承的私有管道或 socketpair，`monotonic` 计时，只代表测试会话发出的进度；首帧前也设握手/首帧截止，超时记录一次诊断事件，**不发急停 UDP、不发 `SIGUSR1` 或任何信号到父进程**。覆盖父端关闭、子进程启动失败/意外退出、握手悬挂及停止回收；有界 `wait`，只在需要时终止并 reap 自己启动的子进程，不用裸 PID 存活测试替代会话所有权。
- 全程不打开任何 CAN socket，不发 MIT 帧、不伪造成功停臂。Stage B 只接假电机/空接收端，生产 Python 热键、独立硬件急停不动。要让主进程失效时也能停车，须另立任务，验证独立硬件安全链及故障覆盖，不能靠本代理补齐。

### T4：显式分发、启动门禁与登记

- 离线先验收能力与对拍；满足 §0.2 后再接 L4 生产入口。配置严格校验 bool；新增 CLI `--scene-3d-rust`（须 `--scene-3d`）与 `--place-rust`（须 `--place` 或 `--auto-clear` 且闭环开启）。显式 YAML `true` 同样受有效模式校验；带电灰度必须显式传对应 CLI。任一 Rust 感知开关与 `--no-estop`、`estop.enabled: false` 不兼容；放置另拒 `--IK/--stop/--teach`。`estop.rust_guard.enabled: true` 只通过离线检查器 `--rust-guard` 使用，`main.py` 无条件拒绝该值。
- 在 `prepare_live_startup` 解析并核验所有显式启用的 Rust 能力，失败 `RuntimeError`/`ValueError` 转成 CLI 退出 `2`，必须发生在 `RebotArm` 构造及 `GraspDriver.start()` 前，不等到 worker 执行或持物才检查。`Scene3DWorker`（离线直接构造）也校验自己的能力。保留 `ops`、既有 API、回传字段与新增参数的兼容默认值。用假启动桩断言缺包、导出不匹配和非法组合下 `RebotArm`/`GraspDriver.start()` 从未调用。
- 源完整性登记补记 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 的 `config/default.yaml` 与 `scripts/main.py` 注释。按 §0.3 完成架构/分层登记；若扩展既有 `scripts/checks/estop_offline_check.py` 的 CLI，同步更新镜像 `scripts/README.md`，脚本保持原登记，不新增未登记离线入口。

### T5：对拍、运行性能与故障注入

- `tests/test_rust_core_parity.py`：固定种子合成数据必跑；检查 bool/索引/占据/拓扑/量化法线/颜色/排序/分支及输出协议完全一致，相同输入 `f64` 默认绝对误差 `<1e-9`（精确几何子式以 `<1e-12` 对拍）、`f32` 要求逐位或最多 1 ULP；任何误差不得改变阈值分类、候选排序或最终安全判定。包头/长度/索引字节对拍，浮点 payload 单独解码对拍，不比较耗时、时钟等非确定字段。必测空图、缺测、非连续布局、非法 shape、默认/极值参数、网格遮挡边、ROI 边界、斜平面、托盘障碍和 yaw 并列等分。
- `tests/test_estop_guard_offline.py`：假端口/合成输入验证版本握手、chord 单次触发、超时只告警、清理完整；观察有界超时和实际调度延迟，不以注入到 UDP 的延迟替代实际停臂时间。Rust 专项门禁用 `REBOT_RUST_REQUIRED=1`，不得因缺 wheel/二进制、日志、键盘或 CAN 设备而跳过合成主用例；未安装 Rust 的普通 Python 运行仍须测试默认关闭与缺依赖拒绝契约。
- 真实数据重放与性能单独跑：本机交付必须有场景 `181936` 和放置可用的真帧（沿用 `tests/test_pick_and_place.py` 的 `20261127-195242_orange_rectangular_block` 参数，或记录等效 fixture），不要只量失败早退。真实录包未入库；显式开 `REBOT_RUST_PROFILE=1` 时缺文件、缺参数或候选不成立即报错，普通测试机只要求合成覆盖。对拍、性能或安全任一不合格，不接入对应后端。

## 三、验收门禁与阶段灰度

### 3.1 基准与离线门禁

**本轮核验状态**：分层/脚本布局 9 项、上游 10 份快照、定向 pytest 119 项和建图离线自检通过。原急停离线检查失败见下文；全量 pytest 在 638 项通过后手动中止，不能记为全量通过。Rust 工具链未安装，未执行 Rust 构建，也未给臂/爪上电。

1. T0 用同一可复现入口分别测原 Python/NumPy/OpenCV、同部署模式下既有 C++ 视觉、最小向量化与 Rust 候选；禁止改变滤波、分辨率、环境参数来换速。记录输入哈希、配置、SDK 滤波/外参、候选参数与有效结果、CPU/线程配置、Release 构建、raw toggle、预热后 p50/p95。至少每个场景 10 次预热、30 次 wall-time 样本，A/B 交替；用 `cProfile` 定位但不以其耗时作门槛。网格至少测默认 `depth_stride=2, mesh_stride=3`、`mesh_stride=2` 与 `depth_stride=1` 压力场景；明确测 worker `_process_item` 还是含 submit/快照发布，不用回放 UI 刷新率当计算 FPS。放置测整个 `analyze_place_depth_multi_yaw`（含可用候选和 Python 装配），不是仅测 Rust 函数或机械臂全程。
2. 先登记使用已测基线及噪声区间的性能预算，再下沉：同输入、语义对拍后，拟下沉热点 p50 至少提速 `2×`，相应完整 Python 入口 p50 至少改善 `20%`、p95 不退化（超过噪声区间即失败）。记录已建模和未覆盖的占比，达不到就缩减或不接入，不降质量阈值、不改默认。带电灰度前用假驱动同机压测确认 500 Hz 现有环和推理链无可测退化；不以绝对 `18 ms` 或浏览器帧率替代对拍。
3. 本次核验发现已有 `estop_offline_check.py` 无参数运行在 `sc_exit` 进入默认融合 C++ RT，假 `RTSyncedGroup` 无 `_cm`（从 `GraspDriver._start_rt_loop` 抛 `AttributeError`）。在内存给该假电机场景加 `--legacy --rt-backend python` 后，退出场景能结束，但报告仍可能在实际 latch 前取到空的 idle 结果。T0 单独修测试入口：显式选择受支持的后端、有界同步等待 idle/退出两次预期事件并断言，不改生产预设、不裁减 C++ RT 回归。默认全场景重新跑通；不得仅用 `--only` 跳过 `exit` 或靠 `rc=0` 宣称安全用例通过。旧录包缺失的原有 skip 另列。

实施后的命令（符号与文件由 T0–T5 落地）；`set -e` 保证失败后不继续。`--selftest` 是原 Python 场景自检，不代替 Rust 专项测试。

```bash
set -e
ROOT=/mnt/rebot/rebotRS
MIRROR="$ROOT/reference/reBot-DevArm-Grasp"
PY=/home/knox/miniforge3/envs/rebot/bin/python
MATURIN=/home/knox/miniforge3/envs/rebot/bin/maturin
GIT=/home/knox/miniforge3/bin/git
export RUSTUP_HOME=/mnt/rebot/.rust/rustup CARGO_HOME=/mnt/rebot/.rust/cargo
export PATH="$CARGO_HOME/bin:$PATH"

cd "$MIRROR/rust_core"
cargo test --locked --workspace
cargo build --locked --release -p rebot_estop_guard
install -Dm755 target/release/rebot-estop-guard bin/rebot-estop-guard
WHEEL_DIR=$(mktemp -d "$CARGO_HOME/rebot-wheels.XXXXXX")
"$MATURIN" build --locked --release --interpreter "$PY" \
  --manifest-path crates/rebot_rust_core/Cargo.toml \
  --features pyo3/extension-module --out "$WHEEL_DIR"
"$PY" -m pip install --no-deps --force-reinstall "$WHEEL_DIR"/*.whl

cd "$ROOT"
"$PY" -m py_compile "$MIRROR"/{rust_core/__init__.py,utils/scene_3d.py,utils/place_plan.py,utils/live_ui.py,scripts/main.py,scripts/checks/estop_offline_check.py} \
  tests/test_rust_core_parity.py tests/test_estop_guard_offline.py tests/test_layering.py scripts/verify_sources.py
"$PY" -m unittest tests/test_layering.py tests/test_scripts_layout.py
"$PY" scripts/verify_sources.py
REBOT_RUST_REQUIRED=1 "$PY" -m pytest -q tests/test_rust_core_parity.py tests/test_estop_guard_offline.py \
  tests/test_scene_3d.py tests/test_pick_and_place.py tests/test_fused_launch.py \
  tests/test_grasp_main_stop.py tests/test_gripper_safety.py
"$PY" "$MIRROR/scripts/checks/estop_offline_check.py"
"$PY" "$MIRROR/scripts/analysis/scene_3d_offline_viewer.py" --selftest
"$PY" -m pytest -q tests/
REBOT_RUST_REQUIRED=1 REBOT_RUST_PROFILE=1 "$PY" -m pytest -q -s tests/test_rust_core_parity.py
"$GIT" -c safe.directory="$ROOT" diff --check
"$GIT" -c safe.directory="$ROOT" diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/
```

如果仅交付离线原型，`py_compile` 也覆盖原有入口，但不上 L4 生产分发；启动契约在获准接入时补齐后再跑全套。**零 C++ 和保护路径断言**：最后的 `diff --stat` 用于报告总工作区状态，当前不应要求为空。对 §0.3 全部保护路径，T0 与交付时分别记录 `git diff --binary`（工作树对索引）、`git diff --cached --binary`（索引对 HEAD）及未跟踪文件的路径/哈希，逐项比对前后不变；追踪并列出期间他人改动，不回滚。若工作树保护路径原本干净，直接附空 diff。现有录包、门禁与未跟踪源码记录到交付说明，不提交私有录包。

### 3.2 Stage A → B → C（离线门禁通过且按授权分段）

| 阶段 | 执行方式与现场条件 | 放行条件 |
|---|---|---|
| **A：离线只读建图** | 臂/爪保持物理断电，从镜像目录跑 `scripts/analysis/scene_3d_offline_viewer.py --snapshot Log/stop/20261128-181936_light_blue_coffee_cup --config <离线启用建图 Rust 的 YAML>`；指定解释器；浏览器 `http://127.0.0.1:8766`。基线用相同配置，仅关 Rust。**不得使用 `main.py --dry-run` 充当无电模式**：它仍 `grasp_driver.start()` 并 `_move_ready()`。 | mesh/ESDF/遮挡/状态对拍；回放工具每 250 ms 提交一次，只验画面与协议。帧时延和内存从 §3.1 专用基准报告得出，不能把 `target_hz` 默认 `8` 或回放节流当算力上限/提速结果。 |
| **B：键盘实物、假电机** | 臂/爪仍断电且有独立支撑。用实现后的 `scripts/checks/estop_offline_check.py --rust-guard --real-evdev --config <离线守护 YAML>` 接真实键盘、测试端口和假驱动；旧主进程不要同时运行。断心跳/退出等故障注入只在假系统做。 | 一个 chord 仅一次投递，健康的模拟接收端验证状态转换；超时只诊断、无多发/信号/CAN、退出并回收。报告采集/接收延迟分布及物理安全边界，不把 UDP 或模拟耗时当实机刹停时间。 |
| **C：闭环放置，有支撑且另行批准** | 完成 §0.2、T4、全部回归和 A/B；守护开关关闭，独立支撑和硬件急停在位。确认示教托盘、现有上下限与路径全程净空；先从已验证、开阔、低倾角工况做单次观察/空载通路检查，再由操作员逐次手动放置轻、易支撑物品，不启自动清桌。批准后才用 `scripts/main.py --config <灰度 YAML> --place --place-rust --place-mode static --place-zone <已验证放置区> --log`。 | 不放宽已有 `fingertip_floor_drop_m` / `palm_housing_floor_drop_m` 底板硬下界、倾角和净空；`camera_bracket` 包络未开启、`jaw_margin_m` 未标定，未能确认全程余量的近壁/高倾角姿态不测。沿用各段的 `EStopAbort`、`_estop_ctx`、`_trace_mark`；规划、IK、下放失败不松爪，携物安全退回或刚性保持，不断电切换、不发零位补反馈。对比选位/净空/录波和 §3.1 耗时；用户审阅后另行决定是否切默认。 |

### 3.3 交付复用清单（行号为核验时工作树）

| 文件与现有位置 | 复用与变更说明 |
|---|---|
| `utils/scene_3d.py:463–647,682–892,1282–1431,2414–2457,2887–3008` | 滤波/反投影、真实 RGB-D 网格、体素/EDT、二进制打包、worker；保留 Python 真源和协议，Rust 只接已验证的热点。 |
| `utils/place_plan.py:779–790,986–1092,1119–1595,1699–1722,1934+`；`utils/base_frame_grasp.py:130–146,1385–1415` | 区域谓词、栅格准备、中值和候选契约；复用飞点原生分发及指尖/掌壳底板护栏、现有 C++ 裁判。 |
| `utils/place_flow.py:233–256,436–474,518–591` | 复用持物中止、放置与退出编排；假驱动验证，文件不改。 |
| `utils/estop.py:444–483,818–958,1012–1085,1199–1226`；`cpp_core/include/rt_loop_core.hpp:530–541` | 延用现行急停状态机和 UDP 协议作为对照/测试接收端；不更改已在用的热键、RT 或 CAN。 |
| `utils/live_ui.py:757–853,957–996`、`scripts/main.py:899–938`、`drivers/robot/grasp_driver.py:1157–1203` | 复用启动预检/`ops`；保护驱动上电顺序。新后端不能把预检推迟到 `HotkeyService.start()` 或持物阶段。 |
| `docs/ARCHITECTURE.md` §1–4、`tests/test_layering.py:31–130`、`scripts/verify_sources.py::ALLOWED_LOCAL_MODS` | 按 §0.3/T4 登记，并附当前行号、门禁结果、保护路径差异对比与未执行实机项。 |
