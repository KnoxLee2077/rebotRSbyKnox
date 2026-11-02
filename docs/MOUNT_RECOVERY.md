# 项目卷解锁与恢复检查

## 为什么项目会"消失"

`rebotRS` 在 NVMe 数据分区（`nvme0n1p5`，400GB）上，该分区是
**BitLocker 加密卷**。系统重启/卷弹出后它不会自动挂载——
`/media/knox/新加卷/` 变成空目录，所有指向卷内的软链接（ROS2 ws src、
上游包路径）同时失效。

**红线**：不在同名空目录重建项目；不改 fstab/自动解锁；不保存、不索要
恢复密钥；不绕过 BitLocker。

## 解锁挂载（用户操作）

图形方式（最简单）：打开文件管理器 → 左侧找这个 400GB 盘 → 点击挂载 →
输入 BitLocker 恢复密码（48 位数字）→ 挂载点应出现 `新加卷`。

命令行方式（如需）。**永远不要把恢复密钥直接写进命令行参数**——它会
留在 shell 历史和 `ps` 里。用交互式提示：

```bash
sudo cryptsetup bitlkOpen /dev/nvme0n1p5 bitlocker-data
# 提示 Enter passphrase 时再粘贴恢复密码
sudo mount /dev/mapper/bitlocker-data "/media/knox/新加卷"
```

若 cryptsetup 报不支持的格式再装 dislocker（`sudo apt install
dislocker`），同样走交互提示，不写内联密码。

## 恢复后验证（跑一遍）

```bash
~/rebot_kinematics_staging/entry/rs check
```

期望输出关键行全部 ok：
- `project volume ... ok`
- `src/rebotarm_* ... ok`（软链复活）
- 项目内 `scripts/rs_bringup.py` 等可读

再确认用户数据完好：

```bash
ls "/media/knox/新加卷/rebotRS/scripts/rs_bringup.py" \
   "/media/knox/新加卷/rebotRS/config/rs_lift_path.json"
git -C "/media/knox/新加卷/rebotRS" status    # 看卷上 git 状态/历史
```

## 卷断期间哪些还能用

| 可用 | 不可用 |
|---|---|
| staging FK/IK/碰撞/路径（`rs ik/fk/path/test/bench`） | 一切实机命令（`rs lift/read/scan/teach/prepare/stand`） |
| `rs cam3v`（gstreamer 三视图） | `rs cam`/`rs view`（项目脚本，除非走 camera_tools 备份） |
| `rs check`、ROS2 install 产物只读 | `colcon build`、ROS 节点启动 |
| camera_tools 备份副本 | 项目 `scripts/`、`config/`、`tests/` |
