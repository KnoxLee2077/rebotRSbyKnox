# 项目卷解锁与恢复检查

## 为什么项目会"消失"

`rebotRS` 在 NVMe 数据分区（`nvme0n1p5`，400GB）上，该分区是
**BitLocker 加密卷**。系统重启/卷弹出后它不会自动挂载——
挂载点目录还在但里面是空的，所有指向卷内的软链接（ROS2 ws src、
上游包路径）同时失效。

**挂载点名会变**：取决于 unlock 顺序，同一个卷可能挂在
`/media/knox/新加卷/`、`新加卷1/`、`新加卷2/`……。脚本一律**不写死
卷名**：项目内工具靠 `__file__` 自定位，`tools/check_env.py` 用
`findmnt` 验证真挂载，`tools/link_ros2_ws.sh` 按当前解析出的项目路径
重建软链。

**红线**：不在同名空目录重建项目；不改 BitLocker 自动解锁（明文 NTFS 固定挂载见下文）；不保存、不索要
恢复密钥；不绕过 BitLocker。

## 解锁挂载（用户操作）

**先试这一条**（不需要 sudo，和文件管理器点"挂载"是同一机制）：

```bash
udisksctl mount -b /dev/nvme0n1p5      # 打印实际挂载位置，以它为准
findmnt -T "<打印的位置>/rebotRS" -o TARGET,SOURCE,FSTYPE,OPTIONS   # 含 rw = 可读写
```

2026-11-03 实测：`lsblk` 显示 `nvme0n1p5` 为 `ntfs`（BitLocker 的是 `nvme0n1p3`），
上面这条直接挂到 `/media/knox/新加卷1`，无需解锁。挂到 `新加卷1`/`新加卷2` 是正常现象——
**不要为了去掉末尾数字强制卸载或删除目录**；IDE 用"打开文件夹"重新指向实际路径即可。
只有提示 BitLocker 锁定时才走下面的解锁流程。

图形方式（最简单）：打开文件管理器 → 左侧找这个 400GB 盘 → 点击挂载 →
输入 BitLocker 恢复密码（48 位数字）→ 挂载点出现 `新加卷*`（数字不定）。

命令行方式（如需）。**永远不要把恢复密钥直接写进命令行参数**——它会
留在 shell 历史和 `ps` 里。用交互式提示：

```bash
sudo cryptsetup bitlkOpen /dev/nvme0n1p5 bitlocker-data
# 提示 Enter passphrase 时再粘贴恢复密码
sudo mkdir -p "/media/knox/新加卷1"          # 任选一个不存在旧残骸的空名
sudo mount /dev/mapper/bitlocker-data "/media/knox/新加卷1"
```

若 cryptsetup 报不支持的格式再装 dislocker（`sudo apt install
dislocker`），同样走交互提示，不写内联密码。

## 恢复后验证（跑一遍）

找到实际挂载点，跑环境检查（脚本自定位项目根）：

```bash
# 挂载点是什么叫什么不重要——先找到它
findmnt -rn -o TARGET /dev/mapper/bitlocker-data 2>/dev/null
"$挂载点/rebotRS/rs" check
```

期望输出关键行全部 ok：

- `project volume ... ok`（findmnt 确认真挂载 + 哨兵文件在）
- `src/rebotarm_* ... ok`（软链已复活——若 broken 先跑下面的链接脚本）

再确认用户数据完好：

```bash
"$挂载点/rebotRS/rs" ros2-link        # 重建 ~/rebot_ros2_ws 软链并验证
git -C "$挂载点/rebotRS" status       # 卷上 git 状态/历史
git -C "$挂载点/rebotRS" log --oneline -3
```

基线提交 `7ab4271`（2026-11-02）是项目首个 commit；其之前没有可回滚的
git 历史，回滚靠 `~/backups/rebotRS-baseline-20261102/` 独立备份
（含 `MANIFEST.sha256` + 校验说明）。

## 卷断期间哪些还能用

| 可用 | 不可用 |
|---|---|
| `rs cam3v`（gstreamer 三视图） | 一切实机命令（`rs lift/read/scan/teach/prepare/stand/hold`） |
| `rs check`、ROS2 install 产物只读 | `colcon build`、ROS 节点启动 |
| `~/camera_tools` 备份副本 | 项目 `scripts/`、`config/`、`tests/`、`reference/` |
| `~/rebot_kinematics_staging` 旧开发副本（只读参考） | 项目 `rs_kinematics`（唯一维护源在卷上） |

**卷断时不要 `colcon build`**：install 里的 symlink 会变成断链。

## 固定挂载点开机自动挂载（双系统）

原因：数据分区是与 Windows 共用的 **明文 NTFS**（约 400GB，`新加卷` / Windows `D:`）。
Linux 重启后 udisks 不会记住上次挂载，路径还会在 `/media/knox/新加卷*` 之间漂移，
ROS2 软链随之断开。这和 BitLocker 解锁是两回事——**不要**为此做自动解锁或把恢复密钥写进配置。

一次安装（在 Linux 里、项目已能手动挂上时）：

```bash
# 若当前还在 /media/knox/新加卷*/rebotRS，先 cd 进去再跑：
bash tools/install_rebot_automount.sh
```

效果：

- 按 GPT PARTUUID 挂到固定路径 **`/mnt/rebot`**（不再依赖「新加卷」名字）
- 开机由 systemd 自动挂载（`nofail`，挂不上不拖死启动）
- 挂上后跑 `ros2-link`，并维护 `~/rebotRS` → `/mnt/rebot/rebotRS`
- **不**保存、不索要 BitLocker 密钥；若分区显示为加密态，安装脚本会直接拒绝

验证：

```bash
findmnt /mnt/rebot
~/rebotRS/rs check
systemctl status mnt-rebot.mount rebot-post-mount.service
```

卸载此方案：`sudo systemctl disable --now mnt-rebot.mount rebot-post-mount.service`

## Linux：`volume is dirty and "force" flag is not set`

Windows 快速启动/未正常卸载会留下 dirty 位，`ntfs3` 会拒绝挂载（dmesg 可见上述原文）。

处理：

1. **临时**：`pkexec mount -t ntfs3 -o rw,uid=1000,gid=1000,umask=022,iocharset=utf8,force /dev/disk/by-partuuid/904fb25b-cda2-4b1f-bd19-afd6ee247cfc /mnt/rebot`
2. **持久**：`mnt-rebot.mount` 的 `Options=` 需含 `force`（与 `nofail` 一起），然后 `systemctl daemon-reload`。
3. **治本（可选）**：在 Windows 里对 `D:` 做「安全弹出」/关闭快速启动，或管理员 `chkdsk D: /f` 后再挂；Linux 上亦可用 `pkexec ntfsfix -d /dev/nvme0n1p5`（需理解风险）。

挂上后确认：`findmnt /mnt/rebot`，`~/rebotRS` → `/mnt/rebot/rebotRS`。不要在空的 `/media/knox/新加卷` 重建项目。
