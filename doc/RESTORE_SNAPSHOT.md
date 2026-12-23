# 下载与恢复完整项目

GitHub 仓库为 https://github.com/virayyvanne83-cpu/unitree-go2-terrain 。完整模型、训练日志和运行环境在 [snapshot-20261223 Release](https://github.com/virayyvanne83-cpu/unitree-go2-terrain/releases/tag/snapshot-20261223)。先读 [AI 内部交接](AI_HANDOFF_INTERNAL.md)。

Git clone 包含源码和机器人资源。全部历史检查点和导出模型在训练分卷里，自动生成的 Source code ZIP 不包含 Release 附件。

## 下载、校验和解压

恢复工具使用 Python 标准库下载公开附件，不需要 GitHub token。解压需要系统提供 tar 和 zstd。建议预留至少 15 GB 空间。完整运行环境只能在兼容的 Linux x86_64 上尝试复用。

```bash
git clone https://github.com/virayyvanne83-cpu/unitree-go2-terrain.git go2-source
cd go2-source

# 默认只下载并验证源码及全部训练记录，不解压
python3 scripts/restore_github_snapshot.py --assets ../go2-assets --download

# 同时下载并验证运行环境和工具支持分卷
python3 scripts/restore_github_snapshot.py --assets ../go2-assets --download --runtime

# 将全部分卷解压到新目录，该目录必须为空或不存在
python3 scripts/restore_github_snapshot.py --assets ../go2-assets \
  --runtime --extract ../go2-restored
```

可以直接浏览 Release 页面手动下载附件到 go2-assets，再运行同一脚本省略 --download。脚本逐卷校验 SHA-256，按分卷编号拼接，保留文件路径和软链接。

`--runtime` 含本机 .venv 和缓存，文件体积较大。环境备份内包含原机 `/home/clt/project_rl/unitree_rl_gym` 的绝对路径，在 go2-restored 下不一定可以直接执行，需要恢复到原路径，或重新建立环境并安装 editable 依赖。仅提取代码和 logs 不会自动得到可运行的 Python 环境。

NVIDIA Isaac Gym Preview 4 SDK 本体不公开分发。训练需要用户自行从 https://developer.nvidia.com/isaac-gym 获取并按许可安装至 isaacgym/。SDK 原文件的名称和哈希见 ISAACGYM_REQUIRED.json。MuJoCo 推理不要求 Isaac Gym。

## 快照完整性

MODEL_MANIFEST.json 列出所有 .pt/.pth/.onnx 模型和 selected.pt 软链接。SNAPSHOT_INVENTORY.json 列出打包分组、文件数量和明确排除范围。Release 的 SHA256SUMS 验证传输内容，完整性验证通过不等于在所有硬件上都能复现训练或安全控制实体机。

源码发布提交包含发布前所有工作区改动。原有 Git 内部目录、GitHub 身份认证目录及不可重新分发的 NVIDIA SDK 不包含在公开附件中。没有启动训练，也没有向实体机器人发送控制指令。
