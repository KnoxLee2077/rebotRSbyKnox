# 环境记录与重建

- `wsl-vision-packages.json`：当前 `~/armgrasp_yolo` 的 96 项包名/版本，不含包源、账号、令牌或完整虚拟环境。
- `constraints-vision-core-wsl.txt`：当前 Linux x86_64 / Python 3.12 的无窗口基础视觉版本约束；仅供同类平台重建时参考，不是 Jetson 安装锁。
- `constraints-vision-display-wsl.txt`：需要 OpenCV 窗口时使用的替代约束。两份文件只能选一份，不能同时安装两个 OpenCV wheel。
- `ros-jazzy-observed.tsv`：当前安装的 ROS2 Jazzy 包版本记录；不是 Humble/Jetson 通用安装清单。
- 官方抓取的环境定义见 `../reference/reBot-DevArm-Grasp/environment.yml`。
- LeRobot 的精确依赖范围见 `../reference/lerobot-seeed/pyproject.toml` 和锁文件。

不要把当前视觉环境整套安装到 LeRobot 环境：已发现 Torch、Torchvision、NumPy、OpenCV 版本超出该 LeRobot 快照的上限。先按用途建立独立环境，再安装对应平台包。

重建基础离线视觉环境时只安装一种 OpenCV。现有项目的包导入名保留为 `dofbot_rgbd`，不表示它会控制 Dofbot 电机。详细适配和验证边界见 `../docs/复用与环境迁移.md`。
