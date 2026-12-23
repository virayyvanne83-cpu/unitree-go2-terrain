# Go2 项目内部交接

更新于 2026-12-23。用户明确授权本文件、源码、实验记录和模型权重公开上传至现有 GitHub 仓库。本文用于下一位 AI 接手，所有相对路径以仓库根目录为起点。

## 先读这些事实

用户的长期目标是探索 Go2 在全地形上前后、横向、斜向与转向运动的盲走极限。近期还希望把平地策略部署到实体 Go2。当前仍处于实机准备阶段，没有完成真实电机控制部署。

工作区在 `/home/clt/project_rl/unitree_rl_gym`。父目录的 UniLab、experiments 是独立项目，不属于本次发布范围。用户偏好中文、直接执行、短而可复制的命令。不要重建已删除的旧 terrain 实现，也不要擅自清理历史实验和用户的未提交代码。

此前曾尝试由 Codex 启动独立 DSH 会话和 go2_omni 实验，用户要求删除并停止，这些实验已经撤回。本次源代码以桌面 DSH 完成的 terrain3、terrain4 为基础。不要恢复 go2_omni，也不要把独立 headless 会话声称为用户桌面会话。以后若需要调度 DSH，应先确认当前用户指令与会话身份，避免两个会话并发改源码和占 GPU。

## 发布结构和内容边界

Git 仓库存放当前源码、机器人资源、rsl_rl 源码、验证程序、环境依赖清单、全部权重索引和本交接文档。Release `snapshot-20261223` 存放体积较大的训练及运行快照，不能只下载 GitHub 的自动 Source code ZIP 就认为拿到了权重。

- `training.tar.zst.part-*` 包含完整 `logs/`，保留所有 PPO 检查点、TorchScript 导出、selected.pt 软链接、TensorBoard、配置快照、失败运行和评测报告，不只保留最佳权重。
- `runtime.tar.zst.part-*` 包含本机 `.venv/`。这是 Linux x86_64 的历史 Conda 环境备份，有绝对路径和系统依赖，跨系统或任意移动目录不保证直接可运行。
- `support.tar.zst.part-*` 包含本地工具、可再生成缓存、vendor 及安装元数据。嵌套依赖的 Git 数据目录与 Isaac Gym 编译缓存不发布。
- `source.tar.zst.part-*` 包含源码和资源的便携副本，与发布提交内容对应。
- `SHA256SUMS` 对每个分卷作校验。恢复时先校验分卷，再按数字顺序拼接与解压。
- `doc/MODEL_MANIFEST.json` 列出所有模型路径、大小、SHA-256 和软链接目标；`doc/SNAPSHOT_INVENTORY.json` 记录打包范围、文件数量和例外。

没有公开上传 `.github-upload/gh-auth/` 或任何账户凭据。Isaac Gym SDK 的 `isaacgym/python/LICENSE.txt` 明确限制未经许可的再分发，因此本次不公开 SDK 本体、其编译缓存或原有 Git 内部数据。SDK 文件清单记录在 `doc/ISAACGYM_REQUIRED.json`，接手者须自行从 NVIDIA 获取 Isaac Gym Preview 4 并遵守其许可。取得 SDK 后放在根目录 `isaacgym/`。SDK 官方入口为 https://developer.nvidia.com/isaac-gym 。备份没有给 NVIDIA SDK 或第三方组件授予新的许可。

公开后不要提交真实机器人 SSH 口令、用户账号、SDK 登录凭据、GitHub token 或 .env。资源许可保留在 LICENSE、rsl_rl/LICENSE、resources/robots/go2/mujoco/LICENSE、PROVENANCE.md 和 vendor 各自的许可证文件中。

## 恢复和运行环境

先阅读 `doc/RESTORE_SNAPSHOT.md`，下载 Release 分卷，再运行 `scripts/restore_github_snapshot.py`。恢复程序默认只校验和列出分卷，使用 --extract 才会提取到指定空目录。不要在正在工作或训练的目录上覆盖。

原机使用 Python 3.8、PyTorch 2.0.1+cu118、NumPy 1.23.5、Isaac Gym Preview 4、MuJoCo 3.2.3、glfw 2.11.0，硬件为 RTX 4060 Laptop。依赖见 requirements-local.txt 和 verification/requirements-freeze.txt。原环境来自项目内 .venv，bin/run 会配置 PYTHONPATH、LD_LIBRARY_PATH、编译器等路径。

所有操作统一使用 `./bin/run python ...`。训练脚本必须先导入 isaacgym，再导入 torch。任务注册需要先导入 legged_gym.envs。Isaac Gym 使用已移除的 np.float，升级 NumPy 会破坏兼容性。

`activate.sh` 仍引用原机 `/home/clt/legged_gym/.tools/miniforge3`，换机器应优先使用 bin/run 或重新建立环境。恢复原 .venv 时推荐原路径 `/home/clt/project_rl/unitree_rl_gym`；换路径需修复 Conda 前缀、入口脚本及 editable 的 egg-link，或使用依赖清单重建。本次没有声称快照已在一台全新机器恢复测试通过。

可以另建 MuJoCo 环境进行推理，无需 Isaac Gym。Python 3.8 对齐原环境后可安装 requirements-local.txt 中的运行依赖，配置时不要遗漏 torch、numpy、mujoco、glfw、PyYAML。若要训练，则需要额外安装自行取得的 Isaac Gym、项目 rsl_rl 以及根项目的 editable 包。

## 任务与代码结构

| 任务 | 地形与用途 | 主要文件 |
|---|---|---|
| go2 | 原始纯平地，保留为基线 | go2_config.py、base/legged_robot.py |
| go2_flat_v2 | 平地步态改进，包含对角步态奖励 | go2_flat_v2.py、go2_flat_v2_config.py |
| go2_flat_v2_nodiag | 关闭对角奖励的消融对照 | go2_flat_v2_nodiag_config.py |
| go2_terrain | 8 级、8 地形族课程 | go2_terrain.py、go2_terrain_config.py |
| go2_terrain2 | 16 级课程，L0～L7 保持兼容 | go2_terrain2_config.py |
| go2_terrain3 | 16 级课程、楼梯进度、单侧抬脚奖励 | go2_terrain3.py、go2_terrain3_config.py |
| go2_terrain4 | 24 级课程，最高 26 cm 台阶 | go2_terrain4.py、go2_terrain4_config.py |

任务注册在 legged_gym/envs/__init__.py，配置位于 legged_gym/envs/go2/。地形的唯一共享实现为 legged_gym/terrain_curriculum.py，utils/terrain_curriculum.py 是兼容导入。8 个地形族为 flat、rough、slope_up、slope_down、stairs_up、stairs_down、obstacles、stepping_stones。

地块 8×8 m，采样间隔 0.1 m，竖向量化 0.005 m。terrain2/3 的 L15 为 30° 坡、18 cm 阶高、30 cm 踏面。terrain4 的 L16～L23 只继续扩展台阶到 26 cm，其他地形停留在 L15 难度。高度场的台阶立面有插值过渡，解释极限时需说明几何条件。

Isaac 训练地形与 MuJoCo 导出使用共享高度数据，但两者接触求解器不同。MuJoCo 小场地在无限平面上放置多个 2.8×1.4 m 区域，局部坡度/落差来自原图集，入场过渡和尺寸与训练图集有区别。严谨对比使用 full-atlas 或单地块。不要重新把交互 MuJoCo 搭成过大的整张训练地图。

`deploy/deploy_mujoco/export_go2_terrain.py` 负责地形导出和切级；`deploy_go2.py` 负责 48 维策略推理和独立 GLFW 键盘窗口；`resources/robots/go2/mujoco/course.xml` 是小场地模板，必须在运行时填入高度。直接打开 XML 不会出现生成后的完整地形。

## 权重选择

| 用途 | 训练运行与权重 |
|---|---|
| 推荐平地 | logs/go2_flat_v2/Dec15_10-39-42_flat_v2/model_1500.pt |
| 推荐平地推理 | 同运行 exported/model_1500/policy_1.pt |
| 最新平地消融 | logs/go2_flat_v2_nodiag/Dec15_11-09-17_nodiag/model_1500.pt |
| 原始平地基线 | logs/rough_go2/Dec14_17-04-26_original_flat/model_1500.pt |
| terrain2 基线 | logs/go2_terrain2/Dec15_21-00-06_from_L7_1024/model_1650.pt |
| terrain3 平衡全向 | logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp/exported/model_2600/policy_1.pt |
| terrain4 高台阶前向 | logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28/exported/model_2700/policy_1.pt |
| terrain4 后退采样候选 | logs/go2_terrain4/Dec16_04-00-18_terrain4_v7_backward/exported/model_1900/policy_1.pt |

selected.pt 是相对软链接，应按原结构解压。`--course2/3/4` 优先查相应任务最新修改的 selected.pt，否则选最新导出。跨机器恢复或修改时间变化可能影响自动选择，正式评估总用 --policy 明确指定。

默认 go2.yaml 仍指向 logs/rough_go2/exported/policies/policy_1.pt。2026-12-23 实际比对参数与原始平地 model_1500 相同，不是 flat_v2。用户问“最好平地”时提供带 --policy 的 flat_v2 命令。

检查点 .pt 含训练状态，TorchScript policy_1.pt 用于 MuJoCo，两者不可混用。export_go2_policy.py 验证 48→12、ELU 和导出一致性，并生成包含来源哈希的 policy_1.json。

## 已有评估与证据边界

doc/go2.md 是桌面 DSH 完成后保留的项目使用说明，包含训练和评估结果。logs 各运行配置快照、启动日志和 validation JSON 是核查具体实验的依据。下面的历史结果来自这些记录，本次发布没有重新完成全套训练、域随机化或多随机种子验证。

- terrain3 v4 model_2600 的 MuJoCo 楼梯专项 L7～L15、双向 ±0.4 m/s、6.5 s 为 36/36 达标，terrain2 基线为 28/36。Isaac 速度较慢，L15 的 6.5 s 净位移仍可能低于 2.1 m，延长到 10 s 才达标。报告见 terrain3/validation/diagnose_stairs_v4_curve.json 和 isaac 对照。
- terrain4 v2_2700 高台阶诊断 L15～L23 为 22/36，前向上楼 6/9，后向 0/9；v7_1900 在较低楼梯 L7～L15 双向更平衡，但高台阶前向弱于 v2。不要把最高等级标签等同于所有方向均能通过最高台阶。
- terrain4/validation/omni_*.json 的 648 项全向存活率分别为 v2 99.38%、terrain3 v4 99.69%、v7 100%。这是对应脚本定义的存活率，不能表述为全部完成地形。
- corners_*.json 的 1872 项极端组合指令测试存活率约为 97.7%～98.6%，多为 2 s 短回合，允许跨地块。不能据此声称长期实机鲁棒性或所有地形都完整穿越。
- 本地 verification/go2_terrain_checks.json 记录 9 类检查 passed=true。它核对地形、导出及配置结构，不能证明两个引擎动态完全等价。
- 2026-12-23 短测 flat_v2 正常线速度输入下前进、后退、原地转向各 6 s 均完成，均速约 0.398、-0.412 m/s 和 0.580 rad/s。属于短时间功能验证。

评估应分别报告物理失败、卡住、净前进、横偏、连续台阶数量、正/后向与横移转向，尤其避免总存活率掩盖特定方向失败。推荐用独立地形种子和未用于模型筛选的命令复测。

## 可以直接运行的命令

下面命令均要求先完成 Release 和环境恢复，在仓库根目录运行。

```bash
# 推荐平地键盘仿真
./bin/run python deploy/deploy_mujoco/deploy_go2.py \
  --policy logs/go2_flat_v2/Dec15_10-39-42_flat_v2/exported/model_1500/policy_1.pt \
  --duration 3600

# terrain3 平衡策略，小场地 L15
./bin/run python deploy/deploy_mujoco/deploy_go2.py --course3 --level 15 \
  --policy logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp/exported/model_2600/policy_1.pt

# terrain4 高台阶前向策略，小场地 L20
./bin/run python deploy/deploy_mujoco/deploy_go2.py --course4 --level 20 \
  --policy logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28/exported/model_2700/policy_1.pt

# Isaac Gym 平地回放，load_run 必须是绝对路径
./bin/run python legged_gym/scripts/play.py --task go2_flat_v2 --num_envs 1 \
  --load_run "$PWD/logs/go2_flat_v2/Dec15_10-39-42_flat_v2" --checkpoint 1500

# 地形静态/导出检查，写到独立输出路径
./bin/run python verification/check_go2_terrain.py --output /tmp/go2-terrain-checks.json

# 只读离线实机准备检查
./bin/run python deploy/deploy_real/go2_preflight.py
```

窗口点击获取焦点。WASD/方向键移动，E 左转、Q 右转，[ ] 调速，空格停，R 重置，P 暂停，Esc 退出。小场地逗号降级、句号升级。--cmd 会改成固定指令，禁用键盘。

训练只在用户要求时启动。下面是历史 terrain3 复现示例，会产生新训练运行。

```bash
./bin/run python legged_gym/scripts/train.py --task go2_terrain3 \
  --headless --num_envs 1024 --num_threads 4 --run_name terrain3_v4_ramp \
  --resume --load_run "$PWD/logs/go2_terrain2/Dec15_21-00-06_from_L7_1024" \
  --checkpoint 1650 --max_iterations 1500
```

--max_iterations 表示额外更新轮数。rsl_rl 的中间检查点 iter 元信息可能仍为初始值 1300，最终检查点才更新总计数，续训出现负 ETA 也不一定是错误。文件名、元信息、训练日志和导出哈希需综合核对，不能只读 iter。

## 实体部署的当前状态

当前 SDK2、CycloneDDS 未安装在项目环境，机器人型号、部署电脑和低层权限尚未确认。deploy/deploy_real 原程序面向 G1/H1/H1_2，不能直接传入 Go2 策略。

flat_v2 的观测依次为机身线速度3、角速度3、重力投影3、命令3、关节位置偏差12、关节速度12、前一动作12。Go2 LowState 没有直接提供对应机身线速度，需要可靠估计器或经过验证的其他来源。SportModeState 有速度字段，但关闭官方运动控制后是否仍有效、坐标系和延迟尚未验证。

2026-12-23 仿真把线速度前三维置零，静止/前进/后退/横移/原地转向在约0.96～2.50 s内达到60°失稳判据。不能把零填充称为已支持无速度估计的实机部署。长远可研究历史观测或学习型估计器，但本次没有实施或训练。

已新增 deploy/deploy_real/go2_preflight.py，默认仅做离线加载和速度缺失实验，--listen 网卡名时仅订阅 rt/lowstate，不发布电机指令。真实 DDS 通信尚未测试。

标准 Go2 SDK2 电机顺序 FR/FL/RR/RL，Actor 顺序 FL/FR/RL/RR，映射 [3,4,5,0,1,2,9,10,11,6,7,8]。IMU wxyz 与 Isaac 根状态 xyzw 要区分。训练参数为策略50 Hz、物理200 Hz、Kp20、Kd0.5、action_scale0.25。实机限位、估计器、控制周期和超时急停必须按实际硬件验证。

Go2 接管路径参考官方 SDK2 的 MotionSwitcherClient.CheckMode/ReleaseMode。官方说明要求低层控制前关闭 sport_mode。项目中关于 L2+R2 的人形机器人说明不能直接当作所有 Go2 固件的调试快捷键。用户目前只询问操作方式，没有在本机执行机器人控制。

## 接手后的工作方法

先恢复文件、验证哈希，运行平地 MuJoCo，检查 selected.pt 指向，再根据用户当前目标选择实机准备或全地形研究。保留既有任务和基线。一次只改变可以归因的实验因素，记录完整命令、种子、源码版本与配置。

Git 若因损坏的 GIT_CONFIG_COUNT 环境变量报错，使用 env -u GIT_CONFIG_COUNT git。GitHub 凭据属于当前机器，不随发布迁移。该备份包含此前未提交的最终工作区改动，不能只恢复历史提交 5f53b21 就认为获得当前版本。
