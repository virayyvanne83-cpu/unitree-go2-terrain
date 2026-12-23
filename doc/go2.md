# Go2 使用说明与项目结构

本项目基于 [Unitree 官方 unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)。2026-12-14 核对官方远端 main，提交为 `276801e46c5d433564f24658bac64f254b7d2d4b`，与本地 upstream/main 相同。本地功能提交为 `5f53b210a02501c12745214ecc95a25827bdb900`。

官方保留 Go2、G1、H1、H1_2 的训练与部署框架；本地新增 `go2_terrain` 地形课程、Go2 MuJoCo 键盘控制、策略/地形导出和本机环境脚本。本说明统一替代原来的 README.local.md、README.github.md 和 Go2 部署说明。

## 目录职责

```text
unitree_rl_gym/
├── legged_gym/                任务、仿真环境与训练/回放入口
│   ├── scripts/              train.py、play.py、preview_terrain.py
│   ├── envs/
│   │   ├── __init__.py       注册任务名与环境、配置的对应关系
│   │   ├── base/            通用机器人环境及默认配置
│   │   ├── go2/             原 go2 平地任务、go2_flat_v2 步态改进任务（含 no-diag 消融）及 go2_terrain
│   │   └── g1/、h1/、h1_2/  官方人形任务
│   ├── terrain_curriculum.py  Gym 与 MuJoCo 共用的地形图集
│   └── utils/               任务工厂、参数解析与地形回放
├── rsl_rl/                   本机安装的 PPO、ActorCritic、rollout 和训练 runner
├── isaacgym/                 本机 NVIDIA Isaac Gym SDK
├── deploy/
│   ├── deploy_mujoco/       MuJoCo 仿真、Go2 控制器、YAML 与导出工具
│   ├── deploy_real/         官方实机部署代码
│   └── pre_train/           官方人形预训练模型
├── resources/robots/        URDF、MJCF、网格和资源许可证
├── logs/                    训练检查点、TensorBoard 事件和导出策略
├── bin/                     本机环境包装与手动训练/状态入口
├── verification/            可重复执行的检查工具及环境锁定文件
├── doc/                     官方安装说明与本说明
├── vendor/                  第三方模型源副本；当前 Go2 使用 resources 下的模型
├── .venv/                   本机 Python 与运行依赖
├── requirements-local.txt   本地依赖版本
└── setup.py                 Python 包与依赖声明
```

`.git/` 是版本历史；`.cache/` 是缓存；`.tools/` 是本地辅助工具；`.github-upload/` 被本地 Git 凭据配置引用。它们不属于机器人控制逻辑。`isaacgym/`、`rsl_rl/`、`.venv/` 虽然不是官方仓库自带目录，却是本机已经安装的运行依赖。

## 运行链路

```text
train.py
  → task_registry（按任务名查找环境与配置）
  → LeggedRobot / Go2Terrain + Isaac Gym（观测、动作、奖励、reset）
  → rsl_rl.OnPolicyRunner → ActorCritic + PPO
  → logs/<experiment>/<run>/model_N.pt

play.py → 加载检查点 → Isaac Gym 推理回放
export_go2_policy.py → 导出 TorchScript policy_1.pt
deploy_mujoco.py go2.yaml → deploy_go2.py
  → 键盘速度指令 → 48 维观测 → 策略 → 12 维动作 → PD 力矩 → MuJoCo
```

Go2 使用 48 维观测、12 个动作。观测包含机体系线速度、角速度、重力方向、速度指令、关节位置偏差、关节速度和上一次动作。Actor 与 critic 各自为 `[512, 256, 128]` ELU MLP。默认 PD 为 kp=20、kd=0.5，动作缩放 0.25；MuJoCo 物理步长 0.005 秒，每 4 步推理一次，即 50 Hz。

## 本机环境

在本项目根目录运行以下命令。推荐 `./bin/run`，它设置 `.venv`、SDK/RL 导入路径、动态库和本地编译器，无需先激活环境。

已有环境使用 Python 3.8.20、Isaac Gym Preview 4、rsl_rl v1.0.2、PyTorch 2.0.1+cu118、NumPy 1.23.5、MuJoCo 3.2.3 和 GLFW 2.11.0。重建安装流程见官方 [中文安装文档](setup_zh.md)，本机版本以 `requirements-local.txt`、`verification/requirements-freeze.txt` 和 `verification/conda-explicit.txt` 为准。

项目以 editable 方式安装了 `isaacgym/python`、`rsl_rl` 和项目本身。重建时需自行获取 NVIDIA SDK。若 evdev 构建时遇到 Conda 与系统头文件不匹配，可在安装命令中指定：

```bash
./bin/run env C_INCLUDE_PATH=/usr/include:/usr/include/x86_64-linux-gnu \
  python -m pip install -e '.[sim2sim]' --no-build-isolation
```

## 纯平地 train 与 play

原 `go2` 任务通过 `LeggedRobot` 创建平面地面，实验目录名沿用 `rough_go2`。

```bash
# 手动开始训练
./bin/run python legged_gym/scripts/train.py \
  --task go2 --num_envs 4096 --headless --run_name flat_walk

# 回放最近一次同任务训练的最新检查点
./bin/run python legged_gym/scripts/play.py --task go2 --num_envs 1

# 指定训练目录和检查点；替换 YOUR_RUN 与编号
./bin/run python legged_gym/scripts/play.py \
  --task go2 --num_envs 1 --load_run YOUR_RUN --checkpoint 1500
```

检查点位于 `logs/rough_go2/<run>/model_N.pt`。原 `go2` play 会导出策略到 `logs/rough_go2/exported/policies/`。

## 平地步态改进任务 go2_flat_v2

`go2_flat_v2` 保留原 `go2` 的机器人模型、平地地形、48 维观测、12 维动作和 PD 参数，作为并行对照任务。它改为直接采样偏航角速度指令（与 MuJoCo 键盘控制一致），并提高纯转向、纯前后和纯横移指令的占比；奖励增加足端离地高度、足端滑动、对角步态、机身高度、姿态、关节功率和动作二阶平滑项，且不再使用负总奖励截断。原 `go2` 任务保持不变。

```bash
# 训练步态改进版平地模型
./bin/run python legged_gym/scripts/train.py \
  --task go2_flat_v2 --num_envs 4096 --headless --run_name flat_v2

# 回放与导出沿用 go2 的接口，只需替换任务名和运行目录
./bin/run python legged_gym/scripts/play.py --task go2_flat_v2 --num_envs 1
```

检查点位于 `logs/go2_flat_v2/<run>/model_N.pt`。

用于消融对照的 `go2_flat_v2_nodiag` 除将 `rewards.scales.diagonal_gait` 设为 0 外与 `go2_flat_v2` 完全一致；训练时替换为 `--task go2_flat_v2_nodiag`，检查点位于 `logs/go2_flat_v2_nodiag/<run>/`。

## 地形课程任务 go2_terrain

`go2_terrain` 基于 `go2_flat_v2`，保持 48 维盲观测、12 维动作、PD 参数和部署接口不变，重建了确定性的地形图集、课程晋级和地形相关奖励。旧版 `go2_terrain` 的任务、地形脚本、导出/验证工具和历史场景已全部移除，本任务不再依赖任何旧地形代码或资源。

核心实现：

- `legged_gym/terrain_curriculum.py` 生成 `TerrainAtlas`：8 行等级 × 8 列地形族，共 64 块 8 m × 8 m 地块；`horizontal_scale=0.1`、`vertical_scale=0.005`，每块 81×81 高度网格同时用于三角网格渲染、机器人出生高度、双线性局部地面高度查询、奖励和课程统计，保证几何与查询一致。每个地块中心有半径 0.85 m、外沿 0.25 m 平滑过渡的圆形平缓出生区；默认 `seed=0`，相同配置与种子生成完全一致的地形。
- 8 个地形族：`flat`、`rough`、`slope_up`、`slope_down`、`stairs_up`、`stairs_down`、`obstacles`、`stepping_stones`。level 0（第 0 行）全族为平地；难度系数 `level/(num_rows-1)` 从 0 到 1：粗糙度振幅 0.012–0.070 m，上下坡 4°–16°，台阶宽 0.45 m、阶高 0.025–0.10 m，障碍 12 个、高 0.03–0.10 m，踏石网格 0.6 m、缝隙 0.1 m、下陷 0.025–0.09 m。地形按行向 x、列向 y 平铺。
- `legged_gym/envs/go2/go2_terrain.py` 中的 `Go2Terrain` 创建三角网格仿真；`go2_terrain_config.py` 中的 `GO2TerrainCfg` 保存所有地形、课程和奖励参数。环境按编号取模分配地形族，默认所有环境从 level 0 开始；`fixed_level` / `fixed_family` 可固定难度和地形族用于回放与评估。

### 课程规则

- 每个回合使用与平地版相同的指令分布（20% 纯转向、20% 纯前后、10% 纯横移、其余速度与转向组合，每 5 秒重采样），偏航直接采样角速度，`heading_command=False`。
- 环境连续 3 个成功回合晋级一行（最高 level 7）。成功回合可以是完整时间到，或离开地块边界触发的超时重置；同时要求回合时长 ≥ 3 s、有效指令激活步数 ≥ 1.5 s，以及按指令激活步加权的 `exp(-误差²/tracking_sigma)` 均值达标；level 0 平地线速度/角速度阈值为 0.70/0.60，level ≥ 1 地形为 0.55/0.45。边界重置在跟踪质量达标时视为完成了一次地块穿越、可计入晋级，不会触发降级。
- 物理失败（摔倒、非有限状态等）会清空连胜并把等级降低一行（`demote_on_failure=True`）。训练日志记录 `terrain_level_mean/max`、`terrain_flat_fraction`、`terrain_success/failure/boundary/promotion/demotion_rate` 和 `terrain_tracking_lin/ang`。
- 落地高度和足端离地高度奖励都相对机器人/足端所在位置的地表高度，`base_height_target=0.30`、`height_error_scale=10`、`foot_radius=0.022`、离地目标 0.055 m（σ=0.028）。

### 奖励配置

`GO2TerrainCfg.rewards.scales`（以下权重在环境初始化时统一乘以仿真步长 dt）：

| 奖励项 | 权重 | 说明 |
| --- | ---: | --- |
| `tracking_lin_vel` / `tracking_ang_vel` | 1.5 / 0.75 | 指令速度跟踪 |
| `lin_vel_z` / `ang_vel_xy` | -1.0 / -0.05 | 限制机体上下运动和横滚/俯仰角速度 |
| `orientation` | -0.3 | 保持机身水平 |
| `base_height` | -0.5 | 相对局部地面高度偏差平方 |
| `torques` / `joint_power` | -0.00015 / -0.00002 | 力矩与关节功率 |
| `dof_acc` / `action_rate` / `smoothness` | -2.5e-7 / -0.015 / -0.005 | 关节加速度、动作变化率和动作二阶平滑 |
| `feet_air_time` | 0.2 | 目标 0.25 s 的非负触地奖励 |
| `feet_slip` / `feet_stumble` | -0.15 / -0.15 | 接触脚水平滑动、非正常磕碰 |
| `feet_clearance` | 0.25 | 摆动脚相对地面离地高度的高斯奖励 |
| `diagonal_gait` | 0.2 | 对角成对摆动/支撑的软步态奖励 |
| `termination` | -2.0 | 非超时终止惩罚 |

`only_positive_rewards=False`，总负奖励不会截断；`flat_v2` 中已有的步态、平滑、滑动、功率和离地高度项均被继承。奖励函数实现见 `go2_flat_v2.py` 与 `go2_terrain.py`。

### 地形预览、训练与回放

```bash
# 生成 8×8 地形图集预览图和 JSON 摘要
./bin/run python legged_gym/scripts/preview_terrain.py \
  --output logs/go2_terrain/terrain_preview.png

# 训练（4096 个环境，日志写入 logs/go2_terrain/<时间>_<run_name>/）
./bin/run python legged_gym/scripts/train.py \
  --task go2_terrain --num_envs 4096 --headless --run_name curriculum_v1

# 固定 level 0 平地回放并输出统计 JSON；不需要图形窗口时加 --headless
./bin/run python legged_gym/scripts/play.py --task go2_terrain \
  --load_run /绝对路径/logs/go2_terrain/Dec15_12-58-47_curriculum_v2 --checkpoint 1300 \
  --num_envs 1 --headless --terrain-level 0 --terrain-family flat \
  --cmd-vx 0.4 --cmd-vy 0 --cmd-yaw 0 --play-duration 10 \
  --report /tmp/go2_terrain_play.json
```

回放时关闭课程更新、观测噪声和域随机化；`--terrain-level`、`--terrain-family`、`--terrain-seed` 固定地块，`--cmd-vx/--cmd-vy/--cmd-yaw` 可分别覆盖速度指令（不指定时沿用随机指令）。统计报告包含实际速度、相对地面机身高度、倾斜、摆动离地高度、滑动、接触占比、对角步态比例和重置/失败次数。只练平地时仍可使用 `go2_flat_v2` 或原 `go2`。

`--load_run` 传给 `get_load_path` 时会拼接到实验日志根目录下，因此这里必须使用绝对路径；传入 `logs/go2_terrain/...` 这类相对路径会变成 `logs/go2_terrain/logs/go2_terrain/...` 并报找不到检查点。

### 最终基线结果

最终基线运行目录为 `logs/go2_terrain/Dec15_12-58-47_curriculum_v2`（实际训练 1300 次迭代，从 `curriculum_v1` 的 `model_200.pt` 续训并采用边界完成计成功的课程修复），检查点为 `model_1300.pt`，TorchScript 策略为 `logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt`。

- 最终训练迭代（1299/1300）指标：`terrain_level_mean=6.9815`、`terrain_level_max=7`、`terrain_success_rate=0.9815`、`terrain_failure_rate=0.0185`、`terrain_boundary_rate=0.7355`、`terrain_tracking_lin=0.9113`、`terrain_tracking_ang=0.9002`、Mean reward 25.60、Mean episode length 607.25；`rew_diagonal_gait=0.0978`、`rew_feet_clearance=0.1757`、`rew_feet_slip=-0.0124`、`rew_smoothness=-0.0357`。
- 自动检查 `verification/check_go2_terrain.py` 全部通过，报告为 `verification/go2_terrain_checks.json`。
- Isaac Gym 最终策略验证：`--levels 0,3,6,7 --duration 3`，8 地形族 × 4 等级 × 3 指令共 96/96 存活（100%），报告 `logs/go2_terrain/validation/isaac_summary.json`；前向 `vx≈0.38–0.42`、转向 `yaw≈0.79–0.81`、后退 `vx≈-0.21`，对角步态占比 0.81–0.98。
- MuJoCo sim2sim 最终策略验证：`--levels 0,1,2,3,4,5,6,7 --duration 3`，8 地形族 × 8 等级 × 3 指令共 192/192 存活（100%），报告 `logs/go2_terrain/validation/sim2sim_summary.json`；全体试验 `vx_err_rmse=0.0297`、`yaw_rate_err_rmse=0.0523`、机身高度均值 0.2929 m、最大倾斜均值 8.34°、对角步态占比 0.9447、接触脚滑动速度均值 0.0483 m/s、峰值力矩占限幅比例均值 0.480。
- MuJoCo 全地形场景批量 sim2sim 验证：`--full-atlas --levels 0,1,2,3,4,5,6,7 --duration 3`，共享同一个 64 m × 64 m、641×641 高度场的全地形场景（`logs/go2_terrain/validation/sim2sim_full_atlas/full_atlas_seed0/scene.xml`），8 地形族 × 8 等级 × 3 指令共 192/192 存活（100%），报告 `logs/go2_terrain/validation/sim2sim_full_atlas_summary.json`；全体试验 `vx_err_rmse=0.0290`、`yaw_rate_err_rmse=0.0487`、机身高度均值 0.2929 m、最大倾斜均值 8.11°、对角步态占比 0.9479、接触脚滑动速度均值 0.0489 m/s、峰值力矩占限幅比例均值 0.4814。
- `play.py` 最终策略回放（level 6 `stairs_up`、2 s、前向 0.4 m/s）无重置，`vx=0.404`、对角步态占比 0.87，报告 `logs/go2_terrain/validation/playback_final_L6_stairs_up.json`。

## 进阶地形课程 go2_terrain2

任务在 [envs/__init__.py](../legged_gym/envs/__init__.py) 中注册。训练和 MuJoCo 使用同一份 [Terrain2Geometry](../legged_gym/terrain_curriculum.py)，共 16 行、8 个地形族。L0～L7 与原任务逐点相同，L8～L15 逐级加难。L15 的坡度为 30°，阶高 18 cm，踏面深 30 cm，粗糙度振幅上限 11 cm，障碍高度上限 16 cm，踏石落差 14 cm。单块仍为 8 m × 8 m。网格间距为 10 cm，台阶边缘在相邻采样点之间存在斜面过渡。

[训练配置](../legged_gym/envs/go2/go2_terrain2_config.py) 保留原有 48 维观测、12 维动作、PD 和奖励。纯前后指令占 40%，纯转向 10%，纯横移 10%，其余 40% 为组合指令。连续两次成功晋级，物理失败降级。L7 起，非平地回合还要求机身曾在任一水平轴上离地块中心至少 2.1 m，减少留在出生区就晋级的情况。

从零训练从 L0 开始。使用 `--resume` 会恢复模型和优化器，课程等级从 L7 起算，连胜次数清零。下方示例从原任务的最终检查点继续 1200 轮。新权重写到独立的 `logs/go2_terrain2/`，训练结束时自动导出最终策略到该次运行的 `exported/model_2500/policy_1.pt`。

```bash
# 续训。已有训练运行时无需重复启动
./bin/run python legged_gym/scripts/train.py --task go2_terrain2 --headless --num_envs 1024 --num_threads 4 \
  --resume --load_run "$PWD/logs/go2_terrain/Dec15_12-58-47_curriculum_v2" --checkpoint 1300 --max_iterations 1200

# Isaac Gym 回放。选定实际运行目录和已保存的检查点
./bin/run python legged_gym/scripts/play.py --task go2_terrain2 --num_envs 1 \
  --load_run "$PWD/logs/go2_terrain2/Dec15_21-00-06_from_L7_1024" --checkpoint 1650 \
  --terrain-level 12 --terrain-family stairs_up --cmd-vx 0.4 --play-duration 7

# MuJoCo 键盘测试。逗号降级，句号升级，R 回起点
./bin/run python deploy/deploy_mujoco/deploy_go2.py --course2 --level 10
```

`--course2` 默认 L8。优先选择 `logs/go2_terrain2/*/exported/selected.pt` 中修改时间最新的已验证策略，否则选择最新导出的 `.../model_*/policy_1.pt`。本次选用第 1650 轮，显式传入 `--policy` 可覆盖选择。原有 `--course` 仍选用 `go2_terrain` 权重和 L0～L7。预览、地形导出、Isaac Gym 及 MuJoCo 批量验证脚本均支持 `--task go2_terrain2`。评估上楼时应比较沿指令方向的水平净位移，单看存活率会漏掉卡在第一级的情况。

## 台阶课程修正 go2_terrain3

`go2_terrain3` 沿用 terrain2 的 16×8 地形图集、48 维盲观测、12 维动作和部署接口，针对高台阶（尤其 L15 的 18 cm 阶高）修正课程判定与奖励。任务在 [envs/__init__.py](../legged_gym/envs/__init__.py) 注册，实现见 [go2_terrain3.py](../legged_gym/envs/go2/go2_terrain3.py) 和 [go2_terrain3_config.py](../legged_gym/envs/go2/go2_terrain3_config.py)。

- 晋级要求：L7 起不再使用任一水平轴最大偏移，而要求沿指令方向的净位移达到 2.1 m；`stairs_up` / `stairs_down` 回合还要求沿指令方向、机体地表高度累计上升/下降至少两级台高（`curriculum_stairs_min_steps=2`）。逆指令爬楼不计入楼梯进度。物理失败仍降级。
- 低难度回放：10% 环境每回合被随机安排到 L0～L6，且不参与晋级/降级，防止高等级训练遗忘基础地形。
- 台阶进度奖励 `stairs_progress=4.0`：记录楼梯地块上沿指令方向、地表高度势能的新高增量（按 dt 归一），与课程判定使用同一量。
- 台阶离地奖励：最终方案（v4）采用地形无关的单侧斜坡，摆动脚相对脚下支撑面的离地高度达到 `feet_clearance_target=0.18 m` 即饱和，不惩罚抬得更高。它不再依赖前方台阶高度或机身高度的启发信息——旧版 `0.055 + 1.0×阶高` 目标对 48 维盲策略不可观测，平地与台阶前同一观测下目标冲突，且帐篷函数同时惩罚抬脚过高。`feet_clearance` 权重 `0.35`、`feet_air_time` 权重 `0.25`。该改动显著提高摆动离地（台阶上约 0.10～0.15 m），代价是平地抬脚更保守、峰值力矩略高。
- 诊断工具：`verification/diagnose_go2_stairs.py` 在 MuJoCo 全地形上按固定指令测量楼梯净前进、爬升、卡住与摆动离地；`verification/validate_go2_terrain_isaac.py` 增加地面爬升与台阶数指标。评估时不能只看存活率或总成功率，训练日志中的整体成功率也可能被非楼梯地形掩盖。

### 本版结果（terrain3 v4，2026-12-16）

- 训练运行：`logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp`，从 terrain2 第 1650 轮（内部迭代计数 1300）续训 1500 轮至 `model_2800.pt`，总步数 36,864,000，训练耗时 904.56 s。最终日志平均等级 14.44、成功率 0.958、物理失败率 0.042、楼梯达标率 0.542。
- 选用检查点：`model_2600.pt`，导出 `exported/model_2600/policy_1.pt`，并建立 `exported/selected.pt -> model_2600/policy_1.pt`；既可在全地形台阶诊断中 36/36 全部达标，又保留足够的前进/后退速度。
- MuJoCo 全地形台阶诊断（`verification/diagnose_go2_stairs.py`，L7～L15、`stairs_up`/`stairs_down`、指令 ±0.4 m/s、6.5 s，共 36 个测试）：terrain2 基线 28/36；v4 第 2600 轮 36/36。`stairs_up` 从基线 10/18 提升到 18/18；L15 前向从 net 1.13 m、爬升 0.01 m、台阶数 0.04 提升到 net 2.15 m、爬升 0.64 m、台阶数 3.56；L15 后向 net 2.12 m、爬升 0.61 m；摆动离地均值从 0.038～0.049 m 提升到 0.14～0.15 m。诊断曲线对比见 `logs/go2_terrain3/validation/diagnose_stairs_v4_curve.json`。
- Isaac Gym 对照（同一 v4 策略，`--levels 14,15 --commands '0.4,0,0;-0.4,0,0' --duration 6.5`）：32/32 存活；L15 `stairs_up` 前/后向均爬升约 0.54 m、3 级台阶（基线该处卡在第一级），但 6.5 s 内沿指令净位移仍为 1.87/1.78 m，略低于 2.1 m 阈值；延长到 10 s 后 8/8 达到 2.1 m（前向 L15 net 3.13 m、爬升 1.26 m）。Isaac 与 MuJoCo 的接触/速度存在差异，因此固定 6.5 s 的净位移阈值在 Isaac 上更慢。
- 已知取舍：高抬脚目标在平地也生效，峰值力矩比 baseline 略高；直行/后退跟踪仍可，但高等级训练奖励约 16，低于平地的 40+。后续各向运动探索将沿用该任务和 48 维盲观测接口。

```bash
# 从 terrain2 的第 1650 轮（内部迭代计数 1300）续训 1500 轮，总迭代到 2800（本版结果）
./bin/run python legged_gym/scripts/train.py --task go2_terrain3 \
  --headless --num_envs 1024 --num_threads 4 --run_name terrain3_v4_ramp \
  --resume --load_run "$PWD/logs/go2_terrain2/Dec15_21-00-06_from_L7_1024" \
  --checkpoint 1650 --max_iterations 1500

# Isaac Gym 固定楼梯回放
./bin/run python legged_gym/scripts/play.py --task go2_terrain3 \
  --num_envs 1 --load_run "$PWD/logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp" --checkpoint 2600 \
  --terrain-level 15 --terrain-family stairs_up --cmd-vx 0.4 --play-duration 8

# Isaac Gym 楼梯爬升验证（前/后向，L10～L15）
./bin/run python verification/validate_go2_terrain_isaac.py \
  --task go2_terrain3 --policy logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp/exported/selected.pt \
  --levels 14,15 --commands '0.4,0,0;-0.4,0,0' --duration 6.5 \
  --output logs/go2_terrain3/validation/isaac_stairs.json

# MuJoCo 全地形楼梯诊断（多个策略对比，报告含净位移/爬升/卡住）
./bin/run python verification/diagnose_go2_stairs.py --task go2_terrain3 \
  --policy baseline=logs/go2_terrain2/Dec15_21-00-06_from_L7_1024/exported/model_1650/policy_1.pt \
  --policy terrain3_v4=logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp/exported/model_2600/policy_1.pt \
  --output-dir logs/go2_terrain3/validation/diagnose_stairs_v4 \
  --report logs/go2_terrain3/validation/diagnose_stairs_v4_curve.json

# MuJoCo 小场地交互测试，逗号/句号切换 L0～L15
./bin/run python deploy/deploy_mujoco/deploy_go2.py --course3 --level 15
```

`--max_iterations` 是恢复后的额外迭代数：检查点内的迭代计数加该值得到训练终点，例如从计数 1300 的第 1650 轮检查点开始并传 1200，会训练到 `model_2500.pt`。`deploy_go2.py --course3` 优先选用 `logs/go2_terrain3/*/exported/selected.pt` 中修改时间最新者，否则选用最新导出的 `exported/model_*/policy_1.pt`；可用 `--policy` 显式覆盖。预览、地形导出和批量 sim2sim 脚本通过 `--task go2_terrain3` 支持本任务。

## 全向台阶扩展 go2_terrain4

`go2_terrain4` 在 terrain3 的 16×8 图集后追加 8 行（共 24 行 × 8 族），只扩展地形课程内容，48 维盲观测、12 维动作、PD 与部署接口保持不变。配置见 [go2_terrain4_config.py](../legged_gym/envs/go2/go2_terrain4_config.py)，实现是 `Go2Terrain3` 的子类 `Go2Terrain4`（保留的足端台阶势能奖励当前权重为 0）。

- 地形：L0～L15 与 terrain2/terrain3 逐点一致。L16～L23 的 `flat/rough/slope_up/slope_down/obstacles/stepping_stones` 保持在 terrain2 的最难设置（坡度 30°、粗糙振幅 11 cm、障碍 16 cm、踏石落差 14 cm），只有楼梯继续加难：踏面固定 30 cm，阶高从 L15 的 18 cm 逐级升到 L23 的 26 cm。
- 课程：沿用 terrain3 的沿指令净位移 ≥2.1 m、楼梯累计 ≥2 级台高、10% 低难度回放和物理失败降级；`--resume` 时课程从 L12 起算（`curriculum_resume_init_level=12`）。纯转向回合按 terrain3 修正后的规则计成功。
- 奖励：沿用 terrain3 v4 的单侧斜坡离地奖励，但 `feet_clearance_target` 提高到 0.28 m（覆盖 L23 的 0.26 m 阶高）；`stairs_progress=4.0`、`feet_clearance=0.35`、`feet_air_time=0.25`；v4 实验过的 `feet_stairs_progress` 权重最终设为 0（只训练时增加继续奖励会降低存活率）。
- 命令采样：pure_turn=0.12、pure_planar=0.20、pure_lateral=0.18、pure_backward=0.20，其余 30% 为完整速度盒。`pure_backward` 是本次在共享 `Go2FlatV2._resample_commands` 中新增的可选采样类别（默认 0，旧任务不受影响）：vy=yaw=0，vx 采样后取负，只有 |vx|>0.2 的指令保留。
- 选择策略：`logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28/exported/model_2700/policy_1.pt` 为 L15～L23 楼梯最佳前向检查点（当前 `--course4` 默认），其 `exported/selected.pt` 指向该文件；`logs/go2_terrain3/Dec16_01-57-50_terrain3_v4_ramp/exported/selected.pt` 是平衡全向策略；`logs/go2_terrain4/Dec16_04-00-18_terrain4_v7_backward/exported/model_1900/policy_1.pt` 是加入后退采样后的候选平衡策略。

### 实验记录与选择

| 运行（logs/go2_terrain4/） | 地形/奖励/采样 | 高台阶诊断（L15～L23，36 项） | 结论 |
| --- | --- | --- | --- |
| `Dec16_02-40-20_terrain4_v2_clearance28`（model_2700） | 旧几何、0.28 m、无 foot 奖励、原采样 | 22/36；`stairs_up` 前向 6/9（L15～L20 通过，L21～L23 未过），后向 0/9 | 高台阶前向最佳，作为默认选择 |
| `Dec16_03-11-57_terrain4_v4_stairfocus`（model_2100） | 新几何、0.28 m、foot 奖励 2.0 | 各检查点 10～17/36 | foot 进度奖励无益，废弃 |
| `Dec16_03-23-03_terrain4_v5_clear24`（model_2300） | 新几何、0.24 m、无 foot 奖励 | 各检查点 11～18/36 | 降低离地目标未改善，废弃 |
| `Dec16_03-37-38_terrain4_v6_clear28_nofoot`（model_2100） | 新几何、0.28 m、无 foot 奖励 | 各检查点 11～19/36 | 继续当前奖励会退化高台阶前向，废弃 |
| `Dec16_04-00-18_terrain4_v7_backward`（model_1900） | 新几何、0.28 m、无 foot 奖励、pure_backward=0.20 | 16/36；但 L7～L15 楼梯诊断从 v2 的 25/36 提升到 32/36（前向 7/9、后向 7/9） | 后退采样能学会 18 cm 台阶的后向攀爬，但 19～26 cm 高台阶前向/后向仍不足 |

v4/v5/v6 的完整曲线和 v2/v7 的对比报告保存在 `logs/go2_terrain4/validation/diagnose_stairs_*.json`。`diagnose_go2_stairs.py` 默认测 L7～L15，测扩展高台阶需显式传 `--levels 15,16,17,18,19,20,21,22,23`；比较时必须同时看沿指令净位移、地表爬升、台阶数和卡住比例。

### 全向/极端能力与 sim2sim（terrain4，24×8 全图集）

- MuJoCo full-atlas 批量验证（v2_2700；L0～L23、8 族、3 条指令 `0.4/0/0`、`0/0/0.8`、`-0.2/0/0`，3 s，共 576 项）：576/576 存活；线性速度跟踪比 0.861、偏航跟踪比 0.840、符号一致率均 1.0，线速度/偏航 RMSE 0.1753/0.1599，机身高度 0.285 m，最大倾角均值 18.3°，对角步态比例 0.913，滑移 0.0955 m/s，峰值力矩比 0.640。报告：`logs/go2_terrain4/validation/sim2sim_v2_2700_summary.json`。
- Isaac Gym 批量验证（v2_2700；L0,7,15,23、8 族、同上 3 条指令、3 s）：96/96 存活，步态对角比例 0.90～0.93，机身高 0.289～0.292 m；3 s 太短，`pass_2p1m` 计数不作为本项判据。报告：`logs/go2_terrain4/validation/isaac_v2_2700.json`。
- 全向 17 条命令压力测试（L0,4,8,12,15,18,20,22,23，3 s，8 族，共 1224 项）：v2_2700 1221/1224，v4_selected 1222/1224，v7_1900 1223/1224。v7_1900 线性跟踪比 0.974（三者最高）、偏航 0.881、倾角 17.8°、RMSE 0.136/0.161；v4_selected 线性/偏航 0.951/0.910、RMSE 0.126/0.158、倾角 16.0°。报告：`logs/go2_terrain4/validation/omni_{v2_2700,v4_selected,v7_1900}.json`。
- 极端组合压力测试（26 条 {-1,0,1}³ 非零命令、同 9 个等级、2 s、允许跨地块，共 1872 项）：v2_2700 1839/1872（98.24%，失败 33）、v4_selected 1845/1872（98.56%，失败 27）、v7_1900 1829/1872（97.70%，失败 43）。失败几乎全部是 `tilt > 65°`（v2 另有 1 条机身高度低于 0.12 m），集中在 L18～L23 的楼梯族（尤其 `stairs_down`）与高难度组合转向。报告：`logs/go2_terrain4/validation/corners_{v2_2700,v4_selected,v7_1900}.json`。
- 当前结论：纯轴与常速指令在各向运动上稳定，拐点出现在高等级楼梯/陡坡与极端组合指令；盲观测策略在 L23（26 cm 阶高）仅偶尔后向跨越，L15（18 cm）后向在 v7 中可 7/9 通过，但 v7 的高台阶前向弱于 v2。没有一个策略同时占优：v2 强于高台阶前向，v4 角点最稳、低等级双向后向最强，v7 的线性跟踪和全向存活率最高。

```bash
# 从 v2_2700 续训 800 轮（v7 配置：pure_backward=0.20；运行前确认当前 config 快照）
./bin/run python legged_gym/scripts/train.py --task go2_terrain4 \
  --headless --num_envs 1024 --num_threads 4 --run_name terrain4_v7_backward \
  --resume --load_run "$PWD/logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28" \
  --checkpoint 2700 --max_iterations 800

# Isaac Gym：高台阶前向/后向（v2_2700）
./bin/run python legged_gym/scripts/play.py --task go2_terrain4 --num_envs 1 \
  --load_run "$PWD/logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28" --checkpoint 2700 \
  --terrain-level 23 --terrain-family stairs_up --cmd-vx 0.4 --play-duration 8
# 查看 v7 后退链：替换为 v7 目录与 --checkpoint 1900，--cmd-vx -0.4

# MuJoCo 交互：L0～L23 小场地（逗号/句号切级，默认 L12；--policy 可覆盖选中的 v2_2700）
./bin/run python deploy/deploy_mujoco/deploy_go2.py --course4 --level 12

# 导出 24 行完整图集并做单策略全向/极端压力测试
./bin/run python verification/evaluate_go2_terrain_limits.py --task go2_terrain4 \
  --policy logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28/exported/model_2700/policy_1.pt \
  --levels 0,4,8,12,15,18,20,22,23 --duration 3 \
  --commands '0.4,0,0;-0.4,0,0;0,0.4,0;0,-0.4,0;0,0,0.8;0,0,-0.8;0.4,0.4,0.8' \
  --output-dir logs/go2_terrain4/validation/omni_example \
  --report logs/go2_terrain4/validation/omni_example.json

# 最终策略的 MuJoCo full-atlas 验证（L0～L23 × 8 族 × 3 指令）
./bin/run python verification/validate_go2_terrain_sim2sim.py --task go2_terrain4 --full-atlas \
  --policy logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28/exported/model_2700/policy_1.pt \
  --levels 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 --duration 3 \
  --output-dir logs/go2_terrain4/validation/sim2sim_v2_2700 \
  --report logs/go2_terrain4/validation/sim2sim_v2_2700_summary.json

# 高台阶诊断（同时评估 v2_2700 与 v7_1900）
./bin/run python verification/diagnose_go2_stairs.py --task go2_terrain4 \
  --levels 15,16,17,18,19,20,21,22,23 \
  --policy v2_2700=logs/go2_terrain4/Dec16_02-40-20_terrain4_v2_clearance28/exported/model_2700/policy_1.pt \
  --policy v7_1900=logs/go2_terrain4/Dec16_04-00-18_terrain4_v7_backward/exported/model_1900/policy_1.pt \
  --output-dir logs/go2_terrain4/validation/diagnose_stairs_v7_high \
  --report logs/go2_terrain4/validation/diagnose_stairs_v7_high/summary.json
```

`--course4` 默认 L12，使用共享 `course.xml` 的 L0～L23 小场地；当前 `deploy_go2.py` 会在该 `--course` 对应任务的 `logs/<task>/*/exported/selected.pt` 中读取修改时间最新者，找不到时才取最新 `exported/model_*/policy_1.pt`。`--course4` 当前选中 v2_2700；使用 `--policy` 可看 v4_selected 或 v7_1900。`verification/check_go2_terrain.py` 的 9 项检查（atlas、mesh、config_and_rewards、curriculum、exporter、course、course2、terrain3、terrain4）全部通过，报告写入 `verification/go2_terrain_checks.json`。

## MuJoCo 全地形小场地

在项目根目录运行下面一条命令，默认使用最近修改的 `logs/go2_terrain/*/exported/model_*/policy_1.pt`，也可以用 `--policy` 指定权重。

```bash
./bin/run python deploy/deploy_mujoco/deploy_go2.py --course --level 4
```

起点面朝正前方。按 W 直走会先上下台阶再过方障碍。先按 A 左移约 1.8 m 再前进可以走上下坡和粗糙地面，先按 D 右移约 1.8 m 再前进可以走踏石。R 回起点，英文逗号 `,` 降一级，句号 `.` 升一级。切换后回到起点。L0 全平，L7 最难。默认 L4，运行时长默认一小时。

[course.xml](../resources/robots/go2/mujoco/course.xml) 在无限平面上布置了五个 2.8 m × 1.4 m 的地形区。启动时从 [共享地形生成器](../legged_gym/terrain_curriculum.py) 取对应等级的高度样本，保持 10 cm 网格间距。坡道和台阶各拼接上行和下行剖面，其他地形截取局部区域。为接入平面，低洼区整体抬高，粗糙区和踏石两端平滑过渡。单独打开 XML 不会填充高度。训练仍由 Gym 自动升降级，交互场地手动选级。要逐地块核对训练图集，可使用下方的单地块或全图导出。

键盘模式使用独立的 GLFW 窗口，点击窗口后即可控制，切到其他窗口会清除移动指令。鼠标左键拖动旋转视角，右键拖动平移，滚轮缩放。这个窗口不显示 MuJoCo 原生侧栏，移动键不会触发渲染快捷键。使用 `--cmd` 运行有窗口的固定指令测试时仍可使用原生 Viewer。

## MuJoCo 平地与键盘控制

```bash
# 使用 go2.yaml 配置中的默认策略与平地场景
./bin/run python deploy/deploy_mujoco/deploy_mujoco.py go2.yaml --duration 120

# 导出自己的检查点；将路径中的占位内容替换为实际值
./bin/run python deploy/deploy_mujoco/export_go2_policy.py \
  --checkpoint logs/rough_go2/YOUR_RUN/model_1500.pt \
  --output /tmp/go2_policy.pt

# 用自己的策略进行键盘控制
./bin/run python deploy/deploy_mujoco/deploy_mujoco.py go2.yaml \
  --policy /tmp/go2_policy.pt --duration 120

# 无窗口固定指令检查
./bin/run python deploy/deploy_mujoco/deploy_go2.py \
  --policy /tmp/go2_policy.pt --headless --cmd 0.4 0 0 --duration 6 --fast
```

W/S 或上下方向键前后移动，A/D 或左右方向键横移，E/Q 左右转，松开方向键后对应指令归零。`[`/`]` 调速度倍率，空格清零，P 暂停，R 重置，Esc 退出。键盘控制需要桌面会话；`--headless` 和 `--fast` 必须配合 `--cmd`。

`go2.yaml` 默认使用 `go2` 的 Play 导出文件 `logs/rough_go2/exported/policies/policy_1.pt`。再次 Play 会覆盖该文件。用 `--policy` 可指定某次训练单独导出的策略。

`go2.xml` 按训练 URDF 生成，是机器人物理参数的唯一来源：12 个关节的被动阻尼、附加惯量和摩擦损失为 0，保留 PD 的 kd=0.5 由控制器逐物理步施加；足底使用三维接触、名义摩擦 1 和 MuJoCo 标准阻抗。部署脚本不再提供旧模型切换开关，`go2.yaml` 和导出的地形场景都直接加载这套模型。PhysX 与 MuJoCo 的接触求解器仍不同，因此这是参数对齐，不是数值动力学逐位一致。

## 策略导出、MuJoCo 地形 sim2sim 与检查

`go2_terrain` 的观测/动作接口与平地版一致，可直接用现有导出脚本生成 TorchScript 策略（训练配置为 ELU）：

```bash
./bin/run python deploy/deploy_mujoco/export_go2_policy.py \
  --checkpoint logs/go2_terrain/Dec15_12-58-47_curriculum_v2/model_1300.pt \
  --output logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
  --activation elu

# 导出单个 MuJoCo 地形地块：生成 scene.xml、heightfield.bin、heights.npy、go2.yaml、terrain.json
./bin/run python deploy/deploy_mujoco/export_go2_terrain.py \
  --level 3 --family slope_up --seed 0 \
  --policy logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
  --output-dir /tmp/go2_terrain_L3_slope_up

# 导出包含全部 8×8 地块的单场景全地形（64 m × 64 m、641×641 高度场）；
# --level/--family 指定机器人出生地块，默认输出 logs/go2_terrain/exported/full_atlas_seed0/spawn_L4_stepping_stones
./bin/run python deploy/deploy_mujoco/export_go2_terrain.py --full-atlas \
  --level 4 --family stepping_stones --seed 0 \
  --policy logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
  --output-dir /tmp/go2_terrain_full_atlas

# 无窗口固定指令 sim2sim 评估（分号分隔三轴速度指令）；输出 JSON 统计
./bin/run python deploy/deploy_mujoco/evaluate_go2_terrain.py \
  --config /tmp/go2_terrain_L3_slope_up/go2.yaml \
  --commands '0.4,0,0;0.2,0,0;-0.2,0,0;0,0,0.8' \
  --duration 4 --output /tmp/go2_terrain_L3_eval.json

# 交互式 MuJoCo 回放地形（需要图形窗口；按 go2.yaml 的配置与 --policy）
./bin/run python deploy/deploy_mujoco/deploy_go2.py \
  --config /tmp/go2_terrain_L3_slope_up/go2.yaml --duration 20

# 交互式回放全地形（可走过相邻地块边界）
./bin/run python deploy/deploy_mujoco/deploy_go2.py \
  --config /tmp/go2_terrain_full_atlas/go2.yaml --duration 60

# 自动检查：图集/网格/配置/奖励/课程/导出与高度场一致性，报告写入 verification/go2_terrain_checks.json
./bin/run python verification/check_go2_terrain.py
./bin/run python verification/check_go2_controller.py

# Isaac Gym 批量验证（8 地形族 × 等级 × 指令）
./bin/run python verification/validate_go2_terrain_isaac.py \
  --policy logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
  --levels 0,3,6,7 --duration 3 \
  --output logs/go2_terrain/validation/isaac_summary.json

# MuJoCo 批量 sim2sim 验证（自动导出每个地块并运行指令）
./bin/run python verification/validate_go2_terrain_sim2sim.py \
  --policy logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
  --levels 0,1,2,3,4,5,6,7 --duration 3 \
  --output-dir logs/go2_terrain/validation/sim2sim \
  --report logs/go2_terrain/validation/sim2sim_summary.json

# 全地形场景 MuJoCo 批量 sim2sim 验证（共享一个全地形场景，逐个出生地块评估）
./bin/run python verification/validate_go2_terrain_sim2sim.py --full-atlas \
  --policy logs/go2_terrain/Dec15_12-58-47_curriculum_v2/exported/model_1300/policy_1.pt \
  --levels 0,1,2,3,4,5,6,7 --duration 3 \
  --output-dir logs/go2_terrain/validation/sim2sim_full_atlas \
  --report logs/go2_terrain/validation/sim2sim_full_atlas_summary.json
```

地形导出脚本会按 `TerrainAtlas` 的同一份高度场写出 MuJoCo hfield，并通过射线回读高度网格验证场景高度与图集一致（机器人质量 15.019 kg）。默认模式只导出一个 8 m 地块（hfield 81×81），便于隔离测试单个地形；`--full-atlas` 模式把全部 8×8 地块拼成一个 64 m × 64 m 的连续场景（hfield 641×641，相邻地块共享边界节点取平均），每个地块各采样 3×3 节点（共 576 条射线）验证高度，并通过配置中的 `spawn_xy`、`terrain_tile_center`、`terrain_tile_half_size` 指定机器人出生地块。训练和 play 一直使用 Isaac Gym 中完整的 8×8 图集；此前 MuJoCo 导出器只提取出生地块，且评估要求机器人留在该 8 m 地块内，因此看起来不是全地形，旧版对齐检查生成的六个场景也只是各自单个地块的导出。全地形场景下机器人可实际跨越相邻地块边界，交互回放不受地块边界限制；批量统计仍按出生地块的 8 m 范围判定是否离开该地块，以保持与单地块试验的可比性。

导出场景的 `scene.xml` 中 heightfield 使用绝对路径，移动导出目录后需重新导出；场景自带 headlight、天空盒和方向光，地形 geom 位于默认可见的 group 0（机器人视觉/碰撞 geom 为 group 2/3），因此可直接在 MuJoCo viewer 中显示。旧版导出脚本生成的场景缺少这些设置，需用当前脚本重新导出。`evaluate_go2_terrain.py` 使用当前对齐后的 `resources/robots/go2/mujoco/go2.xml` 物理参数，读取同一份 hfield 射线查询局部地面高度，输出跟踪误差/RMSE、机身高度、倾斜、摆动离地高度、接触和滑动、步态比例、峰值力矩等指标，并以离地、倾覆、穿地或非有限状态判定失败；`validate_go2_terrain_sim2sim.py` 和 `validate_go2_terrain_isaac.py` 分别对最终策略批量执行多等级、多地形族、多指令验证并写出 JSON 汇总。

Go2 MuJoCo 的视觉网格、场景和许可证来自公开 MuJoCo Menagerie，资源来源及修改见 [PROVENANCE.md](../resources/robots/go2/mujoco/PROVENANCE.md)，许可证随模型保留；机器人质量、质心、惯量、关节、限位和碰撞体遵循训练 URDF。PhysX 与 MuJoCo 的接触求解器仍然不同，因此 sim2sim 是参数对齐后的交叉验证，不保证数值动力学逐位一致。
