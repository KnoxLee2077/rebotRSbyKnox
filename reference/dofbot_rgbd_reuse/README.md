# RGB-D 视觉复用包

从用户现有 `D:/CV/DofbotPro` 提取的感知模块，保留包名 `dofbot_rgbd`。包含相机后端、录制回放、红色检测、深度估计、相机坐标三维点和离线测试，不含舵机控制、IK、手眼标定或运动入口。

原始 43 个文件的来源和 SHA-256 位于项目根目录 `provenance/local-reuse-20261019.json`。本说明是新增文件。

## 当前电脑离线运行

在 WSL 中运行：

```bash
cd /mnt/d/rebotRS/reference/dofbot_rgbd_reuse
PYTHONPATH="$PWD/src" ~/armgrasp_yolo/bin/python -m dofbot_rgbd run \
  --config configs/default.yaml --input tests/data/synthetic_session \
  --headless --frames 5
```

2026-10-19 已在现有视觉环境中通过：5 帧，其中 4 帧正常，1 帧测试数据故意设置 200ms 时间差，正确报告 `sync_error`。

## 迁移到新机器

安装 NumPy、PyYAML 和一种 OpenCV（需要窗口选 opencv-python；无窗口选 opencv-python-headless）。使用 `PYTHONPATH=src` 运行，或在独立环境中 `pip install -e .`。Orbbec 实机后端还需相机厂商 SDK。

`configs/default.yaml` 是原模块示例，相机分辨率、深度比例、对齐验证等必须按新相机重新检查。输出只在相机坐标系，不能直接当作 reBot 基座坐标发给机械臂；需要重新完成手眼标定和抓取接口适配。
