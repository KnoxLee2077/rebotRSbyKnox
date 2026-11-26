# SWE 任务书（`20261125-02`）：`cpp_core` 原生 3D 视觉点云与位姿规整内核（`vision_cloud_core`）

## 0. 前置信息与安全红线

- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用系统裸 `python3`）
- **强制编译器与构建命令**（复用 [cpp_core/CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L3-L6)）：
  ```bash
  cmake -S cpp_core -B cpp_core/build -G Ninja \
    -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
    -DPython3_EXECUTABLE=/home/knox/miniforge3/envs/rebot/bin/python
  cmake --build cpp_core/build -j
  ```
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **严禁触碰**：
  - **[utils/transforms.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/transforms.py)** 锁定在 [upstream-lock.json](file:///mnt/rebot/rebotRS/provenance/upstream-lock.json#L6774) 中（**不在 `ALLOWED_LOCAL_MODS`**），**严禁修改一个字节**！C++ 位姿规整加速仅从自写文件 `utils/base_frame_grasp.py`、`utils/attitude_candidates.py` 派发接入。
  - **严禁引入 OpenCV C++（`libopencv-dev`）依赖到 `cpp_core/CMakeLists.txt`**：全部视觉点云与形态学核用纯 C++20 + Eigen 实现，保持当前 `Pinocchio + Eigen + pybind11 3.1.0` 极简编译链零膨胀。
  - **严禁静默降级改变结果**：逐位/数值对拍误差门禁必须全部通过；保留原 Python 实现分支供无 `.so` 桩测试及 `parity` 逐位对拍使用。

---

## 一、实测病根与量化依据

依据本机 `cpp_core` Phase 1 落地后的残余剖析报告 [cpp_phase1_nonik_top10.json](file:///mnt/rebot/rebotRS/docs/cpp_phase1_nonik_top10.json#L1-L120)（13 会话回放，IK 单次已压至 `105 μs` / 提速 `37.6×`）：

| 编号 | 实测病根 | 量化证据（本机实测） | 对应任务 |
|---|---|---|---|
| `V1` | `flying_pixels` 对整张全分辨率深度图反复分配 `float32/bool` 临时数组并跑 OpenCV 形态学，且被 `mask_cloud_base` 与 `ik_geometry._top_cloud_base` 每会话各调一次（重复 2×） | [cpp_phase1_nonik_top10.json#L8-L13](file:///mnt/rebot/rebotRS/docs/cpp_phase1_nonik_top10.json#L8-L13)：`flying_pixels` 26 次调用 **`self_ms = 120.5 ms`、`cum_ms = 199.8 ms`（占全部残余规划耗时 ~60% 自耗时 / 100% 顶层累计）** | `T1`, `T3` |
| `V2` | `mask_cloud_base` 与 `ik_geometry._top_cloud_base` 各自重复执行“全图腐蚀 + 飞点 + 反投影 + 基座变换 + MAD 过滤”，未按 Mask ROI 裁剪 | `mask_cloud_base` `self_ms = 20.3 ms` + `_top_cloud_base` `self_ms = 21.9 ms`（[base_frame_grasp.py#L96-L132](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L96-L132) 与 [ik_geometry.py#L180-L207](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L180-L207) 代码高度重复） | `T1`, `T3` |
| `V3` | S6 视觉伺服与 3D 凸起兜底调用 `measure_local_table_z` 同样在全图跑 `flying_pixels` + `15×15` 膨胀 + 全图反投影筛选圆环 | [base_frame_grasp.py#L193-L231](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L193-L231) 逐帧产生数十万点临时矩阵，既占延迟又抢占 Python GIL | `T1`, `T3` |
| `V4` | 候选生成高频调用 `canonicalize_parallel_gripper_tcp_rotation` 与 `rotation_matrix_to_euler_zyx`，每次嵌套触发 3 次 `np.linalg.svd`（3×3 小矩阵 Python 派发极重） | [cpp_phase1_nonik_top10.json#L71-L111](file:///mnt/rebot/rebotRS/docs/cpp_phase1_nonik_top10.json#L71-L111)：`np.linalg.svd` 被调 **3,054 次**，`_nearest_rotation_matrix` 累计 `91.8 ms`（占残余 `45.9%`） | `T1`, `T3` |

---

## 二、分项实施规范（`T1..T4`）

### `T1`：在 `cpp_core` 新增 `vision_cloud_core` 四大纯 C++20 + Eigen 内核（`~280 行`）

新增文件：
- `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/vision_cloud_core.hpp`
- `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/vision_cloud_core.cpp`

全部放在 `namespace rebot::vision` 内，核心接口与精确算法契约如下：

1. **精确椭圆形态学核辅助（与 OpenCV `cv2.getStructuringElement(MORPH_ELLIPSE, (2*r+1, 2*r+1))` 逐像素一致）**：
   - 按 OpenCV `morph.cpp` 规则生成对称 `(2r+1) × (2r+1)` 二值核：对每行 `dy in [-r, r]`，半宽 `dx = lround(r * sqrt(max(0.0, 1.0 - (dy*dy)/double(r*r))))`（`r == 0` 为单点）。
   - **关键坑点**：不可随意用 `dx*dx + dy*dy <= r*r` 近似，必须与 OpenCV 在 `r = 1..15`（尤其 `r = 3` 即 `7×7` 与 `r = 7` 即 `15×15`）逐格完全一致（`T4` 单测强制逐格比对）。

2. **内核 A：`flying_pixels(...)`（全图 $O(HW)$ 行列分离滑动极值）**：
   ```cpp
   // 输入: depth_mm (H*W float32), valid (H*W uint8), H, W, ks=5, abs_mm=15.0, rel=0.04
   // 输出: fly (H*W uint8, 0/1)
   void flying_pixels(const float* depth_mm, const uint8_t* valid,
                      int H, int W, int ks, float abs_mm, float rel,
                      uint8_t* fly_out);
   ```
   - 精确等价于 [base_frame_grasp.py#L66-L77](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L66-L77)：无效/非有限像素在 max 通道视为 `-1e9f`、min 通道视为 `+1e9f`；矩形窗口 `(ks, ks)` 做**先横向、后纵向**分离滑动 max/min（边界按 OpenCV `BORDER_CONSTANT` 截断或直接取窗口有效下标区间 `[max(0, c-r), min(W-1, c+r)]`——注意 OpenCV `dilate/erode` 默认 `BORDER_CONSTANT` 边界外填极小/极大值，等价于只对图像内窗口求 max/min！）。
   - `span = win_max - win_min`，`thr = max(abs_mm, rel * (isfinite(d) ? d : 0.0f))`，`fly = valid && (span > thr)`。

3. **内核 B：`mask_cloud_base(...)`（ROI 融合单遍扫描，零整帧临时数组）**：
   ```cpp
   // 返回 (M, 3) 基座系 3D 点云（Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>），
   // 有效点数不足时返回 0 行矩阵（Python 侧映射为 None）。
   Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> mask_cloud_base(
       const float* depth_mm, const uint8_t* mask, int H, int W,
       const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
       int erode_px = 3, int min_points = 30,
       double trim_mult = 3.0, double trim_min_width = 0.02,
       int ks = 5, float abs_mm = 15.0f, float rel = 0.04f);
   ```
   - **融合执行流（严格对齐 [base_frame_grasp.py#L96-L132](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L96-L132)）**：
     1. 扫描 `mask` 找非零像素包围盒 `[v0, v1] × [u0, u1]` 及非零数 `cnt`（若 `cnt < min_points` 直接返回空）；
     2. 仅在 ROI `[v0, v1] × [u0, u1]` 内执行椭圆核腐蚀（`erode_px > 0` 时，注意 OpenCV `cv2.erode` 对图像边界外默认按 `BORDER_CONSTANT` 视为 `255`/`borderValue`，即靠近图像边缘像素若核超出边界仍按 OpenCV `BORDER_CONSTANT` 默认语义处理——需在 `T4` 用靠边 Mask 实测核对一致！）；
     3. 仅对腐蚀后留下的像素 `(v, u)` 检查 `valid && !fly`：在 `depth_mm` 上对 `(v, u)` 直接计算 `ks×ks` 邻域 `max - min` 判定飞点（**无需分配整帧 `big/small/span/fly` 数组**！）；
     4. 对通过像素当场执行针孔反投影 + `T_cam2base` 刚体变换：
        `z = double(d) * 1e-3`, `xc = (u - cx) * z / fx`, `yc = (v - cy) * z / fy`, `p_base = R * p_cam + t`；
     5. 若点数 `< min_points` 返回空；否则用 `std::nth_element` 实现精确 `median`（偶数长度取中间两数均值，与 `np.median` 逐位一致）完成 MAD 离群过滤（`sig = 1.4826 * med(|z - med|)`, `half = max(trim_min_width, trim_mult * sig)`），若保留数 `< max(5, min_points / 3)` 返回空，否则打包返回 `(M, 3)`。

4. **内核 C：`measure_local_table_z(...)`（S6 视觉伺服与 3D 凸起兜底零 GIL 测桌）**：
   ```cpp
   std::optional<double> measure_local_table_z(
       const float* depth_mm, const uint8_t* mask_or_null, int H, int W,
       const Eigen::Matrix3d& K, const Eigen::Matrix4d& T_cam2base,
       const Eigen::Vector3d& obj_xyz_base,
       double r_in_m = 0.04, double r_out_m = 0.22,
       double max_depth_m = 0.9, int min_points = 200);
   ```
   - 严格对齐 [base_frame_grasp.py#L193-L231](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L193-L231)：支持 `mask_or_null == nullptr` 或与深度图同尺寸 `uint8` Mask（若非空，按 `r=7` 即 `15×15` 精确椭圆核膨胀排除物体区；若尺寸不等则在 Python 包装层先 `cv2.resize(..., INTER_NEAREST)` 再传入）；用内核 A 飞点滤除 + 反投影 + 基座变换 + 圆环 `r_in <= hypot(dx, dy) <= r_out` 且 `z < obj_z - 0.008` 筛选 + 精确 `median` 返回。

5. **内核 D：栈上 `Eigen::Matrix3d` 位姿规整与欧拉角转换（消灭 3,054 次 `np.linalg.svd` Python 派发）**：
   ```cpp
   Eigen::Matrix3d nearest_rotation_matrix(const Eigen::Matrix3d& R);
   Eigen::Vector3d rotation_matrix_to_euler_zyx(const Eigen::Matrix3d& R);
   Eigen::Matrix3d canonicalize_parallel_gripper_tcp_rotation(const Eigen::Matrix3d& R);
   Eigen::Matrix<double, 6, 1> mat4_to_pose6d(const Eigen::Matrix4d& T);
   ```
   - 严格对齐 [utils/transforms.py#L15-L139](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/transforms.py#L15-L139)：非有限值抛 `std::invalid_argument`（pybind11 自动映射为 `ValueError`）；`Eigen::JacobiSVD<Eigen::Matrix3d>` 栈上计算正交投影，行列式 `< 0` 时翻转 `U.col(2)`；`canonicalize` 仅做一次 `nearest_rotation_matrix`（对 `R` 与 `R * diag(1, -1, -1)` 直接算 ZYX 欧拉角 `roll`，避免原 Python 重复跑 3 次 SVD！）。

---

### `T2`：接入 `CMakeLists.txt`、`bindings.cpp` 与 `cpp_core/__init__.py`（`~95 行`）

1. [cpp_core/CMakeLists.txt#L42-L47](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L47)：在 `pybind11_add_module(_rebot_cpp_core ...)` 增加 `src/vision_cloud_core.cpp`。
2. [cpp_core/src/bindings.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp)：
   - 新增模块级绑定函数（入参使用 `py::array_t<float, py::array::c_style | py::array::forcecast>` 与 `py::array_t<uint8_t, ...>`，拿完裸指针后在 `py::gil_scoped_release` 作用域内执行 C++ 计算，**彻底释放 GIL**）：
     - `flying_pixels(depth_mm, valid, ks=5, abs_mm=15.0, rel=0.04)`
     - `mask_cloud_base(depth_mm, mask, K, T_cam2base, erode_px=3, min_points=30, trim_mult=3.0, trim_min_width=0.02)`（返回 `(M, 3)` `float64` ndarray 或 `None`）
     - `measure_local_table_z(depth_mm, mask, K, T_cam2base, obj_xyz_base, r_in_m=0.04, r_out_m=0.22, max_depth_m=0.9, min_points=200)`（返回 `float | None`）
     - `canonicalize_parallel_gripper_tcp_rotation(R)`
     - `rotation_matrix_to_euler_zyx(R)`
     - `mat4_to_pose6d(T)`
3. [cpp_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py)：导出可选辅助或通过 `importlib.import_module("cpp_core._rebot_cpp_core")` 供上层探测加载。

---

### `T3`：Python 侧薄分发接线 + 消除 `_top_cloud_base` 重复计算（`~65 行`）

**坚持在原函数上扩展，不复制新入口，严禁修改上游锁定文件 `utils/transforms.py`：**

1. [utils/base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py)：
   - 新增轻量惰性探测器 `_vision_cpp()`（当 `cpp_core.is_available()` 且 `_USE_CPP_VISION` 为真时返回 `_rebot_cpp_core`，允许单测通过切换 `_USE_CPP_VISION = False` 与纯 Python 原实现做逐位对拍）。
   - `flying_pixels`（[L66](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L66)）、`mask_cloud_base`（[L96](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L96)）、`measure_local_table_z`（[L193](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L193)）：保留完整原 Python 函数体；当 `_vision_cpp()` 可用时优先一次调用 C++ 完成（`measure_local_table_z` 在 `mask` 尺寸与 `depth_mm` 不等时先做 `cv2.resize(..., INTER_NEAREST)` 再传入 C++）。
   - 模块内部（[L35-L45](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L35-L45)）：在 C++ 可用时，将模块内高频使用的 `canonicalize_parallel_gripper_tcp_rotation` 与 `mat4_to_pose6d` 绑定到 C++ 实现（不动 `utils/transforms.py`！）。
2. [utils/ik_geometry.py#L180-L207](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L180-L207)（`_top_cloud_base`）：
   - **直接复用 `base_frame_grasp.mask_cloud_base(...)`**（删除 L183–L202 重复粘贴的腐蚀/飞点/反投影/MAD 过滤逻辑），再执行 `z_top = np.quantile(pts[:, 2], top_quantile)` 与 `len(top) < 8` 门控。这样 `_top_cloud_base` 自动享受 C++ ROI 加速，同时彻底消除重复维护。
3. [utils/attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py)：
   - 检查内部 `canonicalize_parallel_gripper_tcp_rotation` / `mat4_to_pose6d` 调用点，优先走 `cpp_core` C++ 实现（保留 `transforms.py` 作为回退）。
4. [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：在变更说明注释追加 `20261125-02` 记录（确认 `utils/transforms.py` 零改动）。

---

### `T4`：新增逐位对拍单测 `tests/test_cpp_vision_cloud_parity.py` 与性能验收（`~130 行`）

新增 `/mnt/rebot/rebotRS/tests/test_cpp_vision_cloud_parity.py`（纯离线 `unittest`）：
1. **椭圆核一致性测试**：遍历 `r = 1..15`（含 `r=3`, `r=7`），验证 C++ 椭圆腐蚀/膨胀与 OpenCV `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ...)` 逐像素 `0` 差异（含紧贴图像四条边的 Mask）。
2. **`flying_pixels` 逐像素对拍**：随机深度图 + 阶跃边缘 + `0` / `NaN` / `Inf` 混合，断言 C++ 输出与原 Python 版 **`np.array_equal` 100% 相等**。
3. **`mask_cloud_base` & `_top_cloud_base` 逐位对拍**：覆盖合成斜面板块、偶数/奇数有效点数、点数不足返回 `None`、以及实机 `Log/stop/*/depth_mm.png`（存在时自动加载）——断言点云形状一致且 `max(|cpp - py|) < 1e-12`。
4. **`measure_local_table_z` 对拍**：分别测 `mask=None`、同尺寸 `mask`、异尺寸 `mask`、有效点不足返回 `None`，断言 `|cpp - py| < 1e-12`。
5. **`canonicalize_tcp_rot` / `rot_to_euler_zyx` / `mat4_to_pose6d` 对拍**：500 组随机近正交矩阵 + 万向节奇异边界（`sy < 1e-6`）+ 非有限值抛 `ValueError`，断言 `max(|cpp - py|) < 1e-12`。
6. **速度门禁**：在 `640×480` 深度图 + `80×80` Mask 下，`mask_cloud_base`（C++ ROI）相对原 Python 版提速 **`>= 10×`**；`canonicalize_tcp_rot` 提速 **`>= 5×`**。

---

## 三、验收门禁

按顺序执行以下命令，**全部退出码为 `0`** 才可交付：

```bash
# 1. 编译 C++ 扩展（零警告/零错误）
cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp
cmake -S cpp_core -B cpp_core/build -G Ninja \
  -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
  -DPython3_EXECUTABLE=/home/knox/miniforge3/envs/rebot/bin/python
cmake --build cpp_core/build -j

# 2. 上游快照逐字节校验（硬验证 utils/transforms.py 等上游文件零改动）
cd /mnt/rebot/rebotRS
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 3. 逐位对拍与既有全量视觉/抓取单测
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_cpp_vision_cloud_parity.py \
  tests/test_base_frame_grasp.py \
  tests/test_attitude_select.py \
  tests/test_side_flag.py \
  tests/test_oneshot_servo.py \
  tests/test_cpp_ik_planner_parity.py -v

# 4. 61 会话真实数据端到端性能复测（对比 20261124-01 Phase 1 的 ~41ms 基线）
cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp
/home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/profile_cpp_candidates.py --backend cpp 2>/dev/null \
  || /home/knox/miniforge3/envs/rebot/bin/python scripts/profile_cpp_candidates.py --backend cpp
```

### 必测断言点
1. `verify_sources.py` 退出码 `0`（确认 `utils/transforms.py` 零字节改动）。
2. `test_cpp_vision_cloud_parity.py` 全部对拍误差 `< 1e-12`、`flying_pixels` 逐像素 `0` 差、`mask_cloud_base` 640×480 单次提速 `>= 10×`。
3. `test_base_frame_grasp.py`、`test_attitude_select.py`、`test_side_flag.py`、`test_oneshot_servo.py`、`test_cpp_ik_planner_parity.py` 全部通过，选型胜者/得分逐位不变。
4. `profile_cpp_candidates.py` 复测报告显示 `flying_pixels` 与 `_nearest_rotation_matrix` 不再占据主瓶颈，61 会话选型墙钟 P50 显著低于 Phase 1 的 `~41 ms` 基线。

### 交付复用清单要求（遵循 `AGENTS.md §1`）
交付说明必须列出：复用的 `cpp_core` 构建链与既有 Python 真源函数行号、新增 C++ 文件清单、对拍误差表与前后测速对比表。
