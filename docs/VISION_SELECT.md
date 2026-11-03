# 双相机 ROI 分割与目标锁定 — 操作与验收（2026-11-01）

固定观察位下：Gemini 305 腕部 RGB-D 精细实例分割+深度测量；
Insta360 全局 RGB 大范围候选+布局/遮挡线索。**视觉结果永远不是运动指令**。

## 布局（2026-11-01 改版）

- 主区（~77% 宽）：**腕部 RGB**（上）+ **全局视频**（下），尽量大。
- 右栏（~23% 宽）：**小深度图**（上）+ **选中目标信息板**（下：Z/H/有效率/表面点/锁定/关联/淘汰诊断）。
- 标签：物体上只有编号（`W03`/`W03 nd`无深度/`W03?`不确定/`W03*`疑似多个）；详情在右栏。框线按显示尺寸缩放（普通~3px，选中~5px）。
- `v` 循环 live→analysis→auto；移动中自动 live（停稳≥8 个新帧+0.3s 后恢复分析）。
- 全局检测**默认关**（`--global-detect` 开启）：无扫描/跟踪/关联，仅视频+fps+断流提示。

## 启动（纯视觉，无电机副作用）

```bash
./rs view                       # 双视图（腕部缺全局相机时全局面板为空）
./rs view --sam                 # 启用 SAM 精化（rebot-sam env，当前未装包）
./rs view --once /tmp/x         # 无头单帧：保存 PREFIX_* + 回放 bundle
./rs view --replay DIR          # 回放已保存 bundle，不开相机
```

## 交互（全部为视觉语义，无运动含义）

| 操作 | 效果 |
|---|---|
| 腕部拖动 | 搜索区（矩形→多边形），版本号自增，旧选择作废 |
| Ctrl+拖 | 干净桌面区（平面拟合专用） |
| Alt+拖 | 设备排除区（红色，可叠加多个） |
| **Shift+拖** | **自身排除区**（品红）：腕部夹爪（跨姿态有效，画大盖全开合态）；全局为当前姿态机械臂（姿态变即失效重画） |
| `p` → 逐点点击 → **`f` 闭合** | 自由多边形搜索区（自交/过小/越界拒绝；Esc 作废草稿） |
| 点击物体 | 选中实例（selection_id 绑定帧号+ROI版本+结果版本）；重叠时重复点击循环切换 |
| 点击背景 | 取消选择（不自动改选附近物体） |
| Shift+点击 | 漏检处补充分割候选（同样受搜索/排除/自身区约束） |
| Alt+点击已选 | 正点扩掩膜；Ctrl+点击已选=负点削掩膜（mask_version 记录，仅显示/测量） |
| 全局点击 | 全局 2D 选中；腕部已有锁定时建立 **user_confirmed** 关联（非几何标定） |
| `c` | 全部取消 |
| `w` / `l` | 保存/加载 ROI（`config/roi/{wrist,global}.json`，含 self_zones） |
| `x` | 排除当前选中物体（同时取消其锁定） |
| `r` | 重置 ROI/选择/掩膜 |
| `s` | 保存回放 bundle（含全局帧与选中） |
| **Enter/Space/Ctrl+C** | **任何模式下优先锁存停止**（Enter 不再闭合多边形）；视觉侧发出≠控制器收到≠硬件停止 |

## 锁定状态机（`vision/selection.py`）

`none → pending(已选待稳定) → stable_ok(身份稳+深度有效) /
stable_nod(身份稳+深度不足)`，异常分支 `uncertain(遮挡/歧义) →
lost(丢失)`。丢失后第一版必须用户重新确认，**不自动认领相似物体**；
最后一次可靠轮廓仅作带时间戳参考。

## 跨相机关联分级（`vision/association.py`）

无标定：仅 `user_confirmed`（用户在双视图各点一次同一物体），来源明记，
永不标为几何验证。有标定后：`link_geometric` 需残差上报。
任一关联可降 `uncertain`/`broken`；目标丢失→`broken`；全局已选+腕部丢失→
界面显示“全局已选，等待腕部观察”，不生成假深度、不动臂。

## 输出记录字段（selection.output()）

selection_id / camera / track_id / frame_seq / roi_version / mask_version /
state+reason / data_age_ms / **identity_valid** / **localization_valid** /
**association_valid**+provenance / surface_point_camera_m /
**execution_permitted=false**（恒为假）

## ROI 文件

`config/roi/wrist.json`、`config/roi/global.json`：相机名+分辨率+版本+
多边形坐标。分辨率不符拒绝载入（不自动缩放）。ROI 是视觉搜索范围，
**不是机械臂安全运动范围**。

## 检出率调参（分离的旋钮，勿混）

| 旋钮 | 位置 | 作用 |
|---|---|---|
| `camera.far_mm` | 着色 | 仅显示色带范围，不影响检测 |
| `table.max_depth_mm` | 拟合 | RANSAC 取点上限 |
| ROI 多边形 | 交互 | 搜索范围（越界/自交/过小拒绝） |
| `candidates.min_area_px` | 检测 | 连通域面积（推理分辨率下） |
| `candidates.far_depth_mm` + `far_area_factor` | 检测 | 远处放宽：中值深度>阈值时按**开运算前原始面积**判定 |
| `candidates.thin_area_px` + `thin_max_add` | 打捞 | 开运算擦除的细小组分回收为 uncertain 候选（远处同样放宽） |
| `rgb_scan.*` | RGB 补检 | 桌面色差独立通道：薄物体/深度洞/深度连体；无深度→`nd` 标记不产三维 |
| `SceneResult.rejects` | 诊断 | 右栏显示各环节淘汰计数（lost_by_open/below_min_area(_far)/rgb_merged…） |

## 性能说明（2026-11-01 实测）

- 全局扫描 1080p：单帧 ~735–930 ms —— **已从 UI 线程移入 GlobalScanWorker**
  （仅留最新帧，低频 rescan_every_s 门控）；UI 渲染不再被阻塞。
- 稳定计数按不同帧号累计；lost 后必须用户重新确认。
- 画面文字已改 ASCII（cv2.putText 不能渲染中文）。

## 当前实测状态（如实）

- 腕部 Gemini 305：出图、`--once` 全链路通；当前折叠位视角对窗帘，
  平面拟合 honest fail（内点 0.12<0.3）——需用户将臂保持到观察位。
- Insta360：未连接（webcam 模式插入后自动识别）。
- SAM2：权重在 `~/models/sam2/`，但 sam2 包任何 env 均未安装 →
  `--sam` 会走 GeometryRefiner（状态栏如实显示后端）。
- 回放链路：47 项离线测试全过（含 ROI/锁定/关联新用例）。
- 回归语料 `tests/vision_corpus/`（Phase A，2026-11-03）：
  `cases/<id>/expect.yaml` 机器可读期望 + `manifest.yaml` 索引，
  9 合成例 + 9 实机 bundle（外置路径+sha256），`./rs test` 内置执行；
  如何加样本/期望字段/rejects 键表见 `tests/vision_corpus/README.md`。
  注意：现有实机 bundle 纯回放均 0 实例（保存时的 `instances` 来自
  直播会话态）——corpus 以离线回放输出为准。

## 现场验收清单（用户操作，agent 旁观）

A 双相机出图 → B 各配 ROI → C 三物体分框 → D 逐点选择 →
E 移物/遮挡不换目标 → F 相似相邻歧义标记 → G 薄/黑物体漏检+补选 →
H 全局已选腕部不见 → I 过期/断流撤销有效位。
