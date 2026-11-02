# Git 管理方案

## 现状（2026-11-02 已落地）

- **基线提交 `7ab4271` 已建**（分支 `codex/rebot-dm`，2549 文件，
  "Baseline: current project state"）——表示"当前代码基线"，不表示实机
  安全版本。其之前无历史，回滚靠 `~/backups/rebotRS-baseline-20261102/`。
- 本机其他目录仍非仓库；staging/camera_tools/ros2_ws 不入此仓。
- 不 reset、不清未提交修改、不 force push、不替用户建远端仓库。
- `.gitignore` 已建：见仓库根。`reference/lerobot-seeed/tests/artifacts/`
  因无 git-lfs 被排除（50 个 LFS 对象未下载）；`outputs/`、`Log/`、
  `__pycache__` 常规排除。真实标定 npz 当前不存在；今后出现按
  `*.npz` 默认不入库 + 备份目录规则处理。

## .gitignore 草案（放项目根）

```gitignore
# 构建与生成
build/ install/ log/ Log/ *.egg-info/ __pycache__/ *.pyc
.colcon_*/ .pytest_cache/

# 环境与密钥
.env *.key *.pem secrets/ credentials.json *.token
*.local.yaml local_*.yaml

# 运行数据（默认不入库；需要的小样例用例外）
data/ logs/ outputs/ Pictures/rebot-cameras/
*.bag *.db3 *.mp4 *.mkv *.avi
*.depth.npy *.npz
!calibration/examples/*.npz
!tests/fixtures/*.npz
!tests/fixtures/*.json

# 大模型权重（走外部资源，见下）
models/**/*.pt models/**/*.onnx models/**/*.pth models/**/*.engine

# 系统垃圾
.DS_Store Thumbs.db *~ .*.swp

# 编辑器
.vscode/ .idea/ .cursor/

# BitLocker/NTFS 元数据（跨系统共用卷上会出现）
System Volume Information/ $RECYCLE.BIN/ FOUND.000/
```

注意：`config/rs_lift_path.json`（示教路径，用户数据但小且关键）
**应该入库**——它是功能的一部分。

## 敏感信息扫描（在卷恢复后跑）

```bash
git -C rebotRS grep -nIE "(password|secret|token|api[_-]?key|recovery.?key)" \
  -- ':!*.json' ':!docs/*' | head
```

只报告文件位置+类别，不打印内容。已抽查本机可读文件未见密钥；
`*.pdf`、URDF、yaml 都是无敏感数据。

## Git LFS / 外部资源

- `sam2.1_hiera_tiny.pt` 156MB：建议 **不入 Git**——写进
  `environments/README.md` 记录文件名+SHA256+下载地址，`tools/check_env.py`
  校验存在性。比 LFS 简单，符合"未做必要性检查不迁 LFS"。
- 标定 npz：真实标定文件 gitignore，示例/测试夹具例外入库。

## 提交分组建议（卷恢复+文件迁移后，按逻辑分，不盲 add）

1. `docs: 项目结构与文档` — README/PROJECT_STATUS/docs/*（本批新写）
2. `chore: .gitignore 与环境定义` — .gitignore、environments/*
3. `feat(tools): check_env 与统一入口 rs` — tools/、entry/
4. `refactor(scripts): rs_kinematics 迁入` — scripts/rs_kinematics/ + 入口调整
5. `test: kinematics/collision/path 离线用例` — tests/ 新增
6. `chore(models): RS URDF 与网格真源` — models/（说明来源版本）
7. `chore: archive 历史副本` — archive/（如确定要归档）
8. 实机脚本本体的修改 —— 单独提交，不与整理混合

每个提交前 `git status` 人工确认清单；大文件提交前 `git add` 用路径
白名单而不是 `git add -A`。

## 后续步骤

1. 卷恢复 → `git status` 摸清卷上真实历史。
2. 本地无仓库就 `git init` + 首个提交放 `.gitignore`+docs（不含代码搬动）。
3. 远端：用户自建 GitHub repo 后给地址，配 `origin` 再推（private 起步，
   含上游代码时注意许可证——reBotArm_control_py 等保留原 LICENSE）。
