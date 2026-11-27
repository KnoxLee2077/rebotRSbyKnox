# SWE 任务书 `20261127-04`：全仓论文/垃圾资产清理、`.gitignore` 加固与分批 Git 提交推送

## 0. 前置信息与安全红线

- **任务书编号**：`20261127-04`
- **任务目标**：全面清理仓内无实际业务/测试引用的论文正文、论文图、临时 PDF、论文 3D 查看器与临时标定图，补全 [`.gitignore`](file:///mnt/rebot/rebotRS/.gitignore)，解除失效 LFS `pre-push` 钩子并核对作者身份，最后将所有有效代码改动与任务书台账拆分为 **4 个干净的原子 Commit** 并安全推送至 `https://github.com/KnoxLee2077/rebotRSbyKnox.git`。
- **仓库根路径**：`/mnt/rebot/rebotRS`（当前分支：`feat/cpp-rt-core`，基线：`a9ffbe1`）
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **目标远程仓库**：`https://github.com/KnoxLee2077/rebotRSbyKnox.git`（当前 `git remote -v` 为空，需添加 `origin`）
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（禁止裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **前置并发门禁**：
  - 开始执行前必须先确认并发任务 `20261127-03`（全局双路预览与诊断）是否已全部落盘收尾（`13:24` 抽检 `pytest` 时 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L201) 曾因半途合入出现 `ImportError: cannot import name 'compose_dual_live_preview'`）。**必须等所有代码稳定且 `verify_sources.py` + 全量 `pytest` 全绿后再执行 `git commit`。**
- **严禁触碰 / 严禁误删红线**：
  1. **严禁删除 10 个上游锁定快照**：[provenance/upstream-lock.json](file:///mnt/rebot/rebotRS/provenance/upstream-lock.json) 与 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 校验的任意文件（含 `scripts/graspnet_camera_demo.py`、[archive/dm-20261014/](file:///mnt/rebot/rebotRS/archive/dm-20261014)、[archive/motorbridge-e2607dc-20261019/](file:///mnt/rebot/rebotRS/archive/motorbridge-e2607dc-20261019)、`tools/motorbridge-studio/`、`reference/*`）。
  2. **严禁删除单测依赖的性能基准 JSON**：[docs/profile_cpp_candidates_T1_20261124.json](file:///mnt/rebot/rebotRS/docs/profile_cpp_candidates_T1_20261124.json)（`1.1 MB`）与 [docs/cpp_phase1_nonik_top10.json](file:///mnt/rebot/rebotRS/docs/cpp_phase1_nonik_top10.json)（`4 KB`）被 [tests/test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py#L342) & [L397](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py#L397) 直接读取，必须保留。
  3. **严禁删除或 `git add -f` 强行入库本机私有标定/权重/运行日志**：`reference/reBot-DevArm-Grasp/config/calibration/{insta360,orbbec_gemini2}/*.npz`、`models/*.pt`、`mobileclip2_b.ts`、`Log/`、`cpp_core/build/`、`*.so`（磁盘保留供真机使用，Git 由 `.gitignore` 严格屏蔽）。
  4. **严禁裸跑 `git add .` 或 `git add -A`**，**严禁 `git push --force`** 覆盖远端历史。

---

## 一、全仓实测审计清单与量化依据

| 编号 | 问题分类 | 实测清单与量化证据 | 处置任务 |
|---|---|---|---|
| **A1** | 已跟踪的论文正文/论文图/临时 PDF | `archive/语言引导的机械臂鲁棒抓取与安全规划.tex`（`56 KB`，含 `894` 行未提交改动）；`docs/figures/`（`2.4 MB`，13 个文件：6 个 `fig1` 生成脚本 + 4 张 `fig1` 成品图 + `generate_grasp_pipeline_compare.py` + `grasp_pipeline_*.{png,svg}`）；`docs/11.20粘连修复.pdf`（`812 KB`）、`docs/11.21--side修复.pdf`（`1.7 MB`）；`docs/普通抓取vs侧抓全链路对比-20261122.md`（`12 KB`）。全仓 `grep` 确认零源码/单测依赖。 | `T1` |
| **A2** | 未跟踪的论文 3D 查看器三件套与临时棋盘图 | `tools/paper_3d_viewer/`（`1.1 MB`，14 个文件）；`scripts/prepare_paper_3d_scene.py`（`44 KB`）；`tests/test_paper_3d_scene.py`（`8 KB`）及对应 `__pycache__`；`reference/reBot-DevArm-Grasp/config/calibration/insta360/chessboard_9x6.png`（`41 KB`，[calibrate_global_intrinsics.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py) `--show-board` 已支持运行时生成）。 | `T1` |
| **A3** | `.gitignore` 缺口与本地测试缓存 | 根目录 `.hypothesis/`、`.pytest_cache/` 与 `reference/reBot-DevArm-Grasp/.pytest_cache/` 尚未全部在根 [`.gitignore`](file:///mnt/rebot/rebotRS/.gitignore) 显式排除；`chessboard_*.png` 亦需防呆忽略。 | `T2` |
| **A4** | 推送 GitHub 前的两个实测阻塞坑 | ① `.git/hooks/pre-push`（及 `post-checkout`/`post-commit`/`post-merge`）为旧 Git LFS 残留钩子，本机无 `git-lfs`（`NO_GIT_LFS`），且 [`.gitattributes`](file:///mnt/rebot/rebotRS/.gitattributes) 零 `filter=lfs` 规则——直接 `git push` 会退出码 `2` 报错阻断；② 本地 `git config` 当前作者为 `Devin <158243242+devin-ai-integration[bot]@users.noreply.github.com>`，推送个人仓库前需确认替换。全库 `.git` 实测 `208 MB`，最大单 blob `38.67 MB`（`< 50 MB`），无超限大文件。 | `T3`, `T5` |
| **A5** | `a9ffbe1` 以来大量未提交有效改动待分类固化 | 共 `38` 个已跟踪修改文件 + `7` 个有效新增文件，横跨 C++ 内核/60 Hz 观测/C² 热切换/指尖稳控、`main.py` 拆层瘦身 + 全局相机标定与双路预览、以及 `docs/taskbooks/` 台账文档。需按功能模块拆成 4 个清晰 Commit，便于回溯与代码审查。 | `T4`, `T5` |

---

## 二、分项实施规范（`T1`～`T5`）

### `T1`（`~25 行` 文档引用清理 + 无用资产移除）：彻底清除论文正文、论文图、临时 PDF 与 3D 查看器

1. **从 Git 移除并删除已跟踪论文/临时报告资产**：
   ```bash
   cd /mnt/rebot/rebotRS
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS rm -r docs/figures
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS rm -f \
     "archive/语言引导的机械臂鲁棒抓取与安全规划.tex" \
     "docs/11.20粘连修复.pdf" \
     "docs/11.21--side修复.pdf" \
     "docs/普通抓取vs侧抓全链路对比-20261122.md"
   ```
2. **从磁盘删除未跟踪的论文 3D 三件套、残留 `.pyc` 与静态棋盘图**（保留所有 `.npz` 真实标定结果）：
   ```bash
   rm -rf \
     tools/paper_3d_viewer \
     scripts/prepare_paper_3d_scene.py \
     scripts/__pycache__/prepare_paper_3d_scene.*.pyc \
     tests/test_paper_3d_scene.py \
     tests/__pycache__/test_paper_3d_scene.*.pyc \
     reference/reBot-DevArm-Grasp/config/calibration/insta360/chessboard_9x6.png
   ```
3. **同步清理文档索引中的失效链接**（保持零断链）：
   - 编辑 [docs/README.md](file:///mnt/rebot/rebotRS/docs/README.md)：
     - 删除 [L22-L23](file:///mnt/rebot/rebotRS/docs/README.md#L22-L23) 的 `普通抓取vs侧抓全链路对比-20261122.md` 条目；
     - 删除 [L54](file:///mnt/rebot/rebotRS/docs/README.md#L54) 的 `figures/` 条目；
     - 删除 [L58-L59](file:///mnt/rebot/rebotRS/docs/README.md#L58-L59) 的 `11.20粘连修复.pdf`、`11.21--side修复.pdf` 条目。
   - 编辑 [README.md](file:///mnt/rebot/rebotRS/README.md#L22)：
     - 删去 `archive/` 行末的 `、论文草稿 \`.tex\`` 描述。

---

### `T2`（`~10 行`）：加固根 [`.gitignore`](file:///mnt/rebot/rebotRS/.gitignore#L60-L67)

在 [`.gitignore`](file:///mnt/rebot/rebotRS/.gitignore#L60-L67) 末尾追加本地测试缓存与动态标定棋盘防呆规则（不破坏既有 `.npz` / `.pt` / `.ts` / `Log` 规则）：

```gitignore
# test/property caches & generated calibration patterns (2026-11-27)
/.hypothesis/
/.pytest_cache/
/reference/reBot-DevArm-Grasp/.pytest_cache/
/reference/reBot-DevArm-Grasp/config/calibration/insta360/chessboard_*.png
```

随后检查 `git status --ignored -s` 确认 `mobileclip2_b.ts`、`reference/reBot-DevArm-Grasp/models/*.pt`、`Log/`、`*.npz`、`cpp_core/build/`、`*.so` 均处于忽略态。

---

### `T3`（`0 行源码`）：提交前全量门禁 + 清理失效 LFS 钩子 + 作者信息核对

1. **确认 `20261127-03` 已收敛，跑通全量校验（全绿才准 commit）**：
   ```bash
   cd /mnt/rebot/rebotRS
   /home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
   /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/
   ```
2. **清除失效 LFS 钩子**：经核实 `.gitattributes` 无 `filter=lfs` 规则且 `git ls-files` 无 LFS 指针对象；按钩子提示移除本地无 `git-lfs` 时必定失败的 4 个残留钩子并取消 `lfs.repositoryformatversion`：
   ```bash
   rm -f .git/hooks/pre-push .git/hooks/post-checkout .git/hooks/post-commit .git/hooks/post-merge
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS config --local --unset lfs.repositoryformatversion || true
   ```
3. **核对并切换本地提交者身份**（替换当前残留的 `Devin` bot 配置）：
   ```bash
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS config --local user.name "KnoxLee2077"
   # user.email 请操作者确认真实 GitHub 邮箱（或 <id>+KnoxLee2077@users.noreply.github.com）后设置：
   # /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS config --local user.email "<YOUR_GITHUB_EMAIL>"
   ```

---

### `T4`：按 4 个显式路径原子 Commit 分批提交（严禁 `git add .`）

每次 `commit` 前均须核查 `git diff --cached --stat` 与禁止入库后缀（`.npz` / `.pt` / `.ts` / `.so` / `.env` / `.key` / 论文 `.pdf`）。

1. **Commit 1 — 仓内清理与防呆加固**：
   - 显式暂存 `T1` 删除项（已在 `index` 中）+ [docs/README.md](file:///mnt/rebot/rebotRS/docs/README.md) + [README.md](file:///mnt/rebot/rebotRS/README.md) + [`.gitignore`](file:///mnt/rebot/rebotRS/.gitignore)；
   - 提交信息：`chore(repo): remove paper drafts, figures, 3d viewer, and tighten gitignore`。
2. **Commit 2 — `cpp_core` / 60 Hz `continuous_obs` / `C² retarget` / 稳控修复**：
   - 显式暂存：
     - `reference/reBot-DevArm-Grasp/cpp_core/`
     - `reference/reBot-DevArm-Grasp/config/default.yaml`
     - `scripts/verify_sources.py`
     - `reference/reBot-DevArm-Grasp/utils/{base_frame_grasp,continuous_obs,grasp_flow,motion_trace,rt_backend,safe_exit,visual_servo}.py`
     - `tests/{test_c2_retarget,test_cpp_vision_cloud_parity,test_j1_always_free,test_oneshot_servo,test_per_joint_vel_limit,test_phase4_j1_aim_direct,test_smooth_descend}.py`
   - 提交信息：`feat(grasp,cpp_core): continuous_obs C2 retarget, vision/rt cpp updates, and servo/descend hardening`。
3. **Commit 3 — `main.py` 分层重构 + 全局相机标定/双路预览与诊断**：
   - 显式暂存：
     - `reference/reBot-DevArm-Grasp/scripts/main.py`
     - `reference/reBot-DevArm-Grasp/utils/{side_session,live_ui,teach_flow,global_cam_bridge,global_cam_flow}.py`
     - `reference/reBot-DevArm-Grasp/scripts/calib/{calibrate_global_bridge,calibrate_global_intrinsics}.py`
     - `tests/{test_global_cam_bridge,test_layering}.py`
   - 提交信息：`refactor(main,global_cam): modularize main.py and upgrade global camera calib, dual-view preview & diagnostics`。
4. **Commit 4 — 架构规范与 2026-11-26/27 任务书台账同步**：
   - 显式暂存：
     - `AGENTS.md`
     - `docs/ARCHITECTURE.md`
     - `docs/taskbooks/README.md`
     - `docs/taskbooks/20261126-01_swe_task_continuous_obs_c2_retarget.md`
     - `docs/taskbooks/20261127-01_swe_task_main_split_and_global_cam_fix.md`
     - `docs/taskbooks/20261127-02_handover_20261127_fast_grasp_and_backlog.md`
     - `docs/taskbooks/20261127-03_swe_task_global_cam_dual_view_and_diag.md`
     - `docs/taskbooks/20261127-04_swe_task_repo_cleanup_and_git_push.md`
   - 提交信息：`docs(arch,taskbooks): sync AGENTS, ARCHITECTURE, and 20261126-27 taskbook ledger`。

---

### `T5`：配置远端并安全推送至 `https://github.com/KnoxLee2077/rebotRSbyKnox.git`

1. **绑定并探测远端**：
   ```bash
   cd /mnt/rebot/rebotRS
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS remote add origin https://github.com/KnoxLee2077/rebotRSbyKnox.git
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS ls-remote origin
   ```
   *(若此前操作者已存在同名 `origin`，先 `git remote get-url origin` 核对；若需通过 HTTPS 凭据认证并停在登录提示，汇报给操作者完成认证，严禁绕过。)*
2. **安全推送（严禁 `--force`）**：
   - 若远端为空仓库（`ls-remote` 无引用），推送当前开发分支并设立上游追踪（如需同步建立 `main` 默认分支可一并推送 `HEAD:refs/heads/main`）：
     ```bash
     /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS push -u origin feat/cpp-rt-core
     ```
   - 若远端已有历史分支，须先 `git fetch origin` 比对分叉并请用户确认合并策略，**严禁强推覆盖**。

---

## 三、验收门禁

在 `/mnt/rebot/rebotRS` 下执行以下验证命令，全部通过且工作树干净才算完成：

```bash
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS status -s
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS log -n 6 --oneline
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS ls-files | grep -iE 'paper_3d|docs/figures|语言引导|11\.20|11\.21|chessboard_9x6' && exit 1 || echo "CLEAN: zero paper/junk files tracked"
```

### 必测断言与交付清单
1. `scripts/verify_sources.py` 退出码为 `0`（10/10 上游快照校验完整）；
2. 全量 `pytest -q tests/` 零失败通过；
3. `git status -s` 为空（无未跟踪业务代码或论文残留）；`ls-files` 确认零论文图/论文正文/3D 查看器/私有 `.npz`/模型权重入库；
4. `git ls-remote origin` 与 `git log -n 4 --oneline` 确认 4 个 Commit 已成功推送到 `https://github.com/KnoxLee2077/rebotRSbyKnox.git`；
5. 交付说明按 `AGENTS.md` §1 明确列出复用的文件/规则（`.gitignore`、`verify_sources.py`、`docs/README.md`、`README.md`）、清理清单、4 个 commit hash 及实跑验收命令输出。
