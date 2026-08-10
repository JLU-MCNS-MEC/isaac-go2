# isaac-go2

Unitree Go2 四足机器人仿真验证记录。两部分内容：

1. **Project 1** — MuJoCo 自由落体动力学验证（深蓝学院课程作业）
2. **Go2 运动策略训练** — 在 Isaac Lab 中训练平地行走、翻越障碍、爬台阶三个场景

硬件：RTX 5090（Blackwell / sm_120）· Ubuntu 24.04 · Isaac Sim 5.1.0 · Isaac Lab 2.3.2

---

## 当前状态

> **完整进度见 [docs/PROGRESS.md](docs/PROGRESS.md)**（速度、续航、台阶、SCAN-Planner 联调）
> **最终验证见下方全地形结果**

---
## 全地形最终验证 (2026-08-10)

| 地形 | vx (m/s) | 存活率 | 判定 |
|------|----------|--------|------|
| 平地 | 0.76 | 100% | ✅ |
| 碎石 | 0.82 | 100% | ✅ |
| 斜坡 | 0.85 | 100% | ✅ |
| 连续攀爬 | — | at_top 100% | ✅ |
| 台阶行走 | 0.75 | **99.6%** | ✅ |
| 方块障碍 | 0.16 | 95% | ⚠️ |
| 台阶上行 | — | dz 负值 | ❌ |

**关键发现**：
- 盲策略 RL 无法发现离散台阶爬升——需高度感知（深度相机/高度图）
- 非对称架构（盲actor + 特权critic）是唯一从零训练不崩溃的方案
- 连续斜坡攀爬极容易（at_top=100%，几分钟收敛）
> **在别的机器上复现见 [docs/REPRODUCE.md](docs/REPRODUCE.md)**（补丁应用、训练/评测命令、基准数字）

平地行走已达标：600 秒连续行走、带标称扰动，**存活 99.2 %**，路径 456 m；最高速度 3.33 m/s。
台阶未通过（会下不会上）。SCAN-Planner 联调打通 3/4。

| 场景 | 配置来源 | 结论 |
|---|---|---|
| 平地 | unitree_rl_lab 官方（3000 迭代） | **通过**，9 工况详见下表 |
| 翻越障碍 | 通用 rough 任务（1500 迭代） | **通过**，地形等级 5.92/9，实际 0.78 / 指令 0.80 |
| 爬台阶 | 官方配置 + 台阶地形 + rough 奖励 | 进行中 |
| 爬台阶 | + 教师→盲学生蒸馏 | 待启动 |

早期用通用配置训的平地（300 迭代，误差 1.354）和台阶（1500 迭代，误差 0.709）都不通过，
已被重训取代。

### 平地：9 个工况

256 环境、课程关闭、20 秒、中位数：

| 工况 | 指令 | 实际 | 跟踪率 | 净位移 | 离地高 | 直立/存活 |
|---|---|---|---|---|---|---|
| 前进 | vx 0.8 | 0.756 | 95 % | 14.81 m | 0.336 | 100 % / 100 % |
| 慢速 | vx 0.3 | 0.271 | 90 % | 5.40 m | 0.324 | 100 % / 100 % |
| 满速 | vx 1.0 | 0.942 | 94 % | 18.37 m | 0.338 | 100 % / 100 % |
| 后退 | vx −0.5 | −0.470 | 94 % | 9.34 m | 0.327 | 100 % / 100 % |
| 侧移 | vy 0.4 | 0.349 | 87 % | 6.94 m | 0.330 | 100 % / 100 % |
| 原地转 | wz 1.0 | 0.981 | 98 % | 0.13 m | 0.328 | 100 % / 100 % |
| 站立 | 全零 | ~0.000 | — | 0.02 m | 0.322 | 100 % / 100 % |
| 标称噪声 | vx 0.8 | 0.755 | 95 % | 14.85 m | 0.336 | 100 % / 100 % |
| 噪声 ×5 | vx 0.8 | 0.686 | 86 % | 13.60 m | 0.336 | 100 % / **98 %** |

交叉耦合干净：指令侧移时 vx 仅 0.005，指令前进时 vy 仅 0.009；原地转 20 秒位移 0.13 m。

**仿真内已到位，剩下的差距在 sim2real**，以下未验证，仿真也给不出答案：
`unitree_rl_lab` 的 Go2 用理想 PD、**没有执行器网络**（Isaac Lab 的 Go1 反而有
`ActuatorNetMLPCfg`）；没有控制延迟建模；没测外力扰动；地形只有理想平面。

**判据说明**：训练日志里的 `Metrics/base_velocity/error_vel_xy` **只能在同一次训练内部比较**——
它是在"课程恰好走到的指令范围 + 恰好停留的地形等级"上测的，课程卡住的那次反而因为在考简单
卷子而看起来更好。跨配置比较必须用统一评测脚本
（[patches/unitree_rl_lab/eval_protocol.py](patches/unitree_rl_lab/eval_protocol.py)）。

平均回报和存活步数则完全会骗人——蜷在地上的机器狗不触发 `base_contact` 终止，存活步数照样
接近 1000 步，回报也是正数；直立率 100% 同样不代表在走。详见
[docs/FINDINGS.md](docs/FINDINGS.md)。

---

## 目录结构

```
├── docs/
│   ├── SETUP.md              环境搭建完整步骤（含所有踩过的坑）
│   ├── FINDINGS.md           验证结论与教训
│   └── go2_report.html       三场景验证报告（可直接用浏览器打开，内嵌录像）
├── patches/
│   ├── isaaclab/             Isaac Lab 的辅助脚本（跟随相机回放、观测探针）
│   └── unitree_rl_lab/
│       ├── 0001-*.patch                    让官方包在 Isaac Lab 2.3.2 上跑起来
│       ├── curriculum_fix.py               修速度指令课程锁死的 bug
│       ├── velocity_stairs_env_cfg.py      台阶任务（盲策略）
│       ├── velocity_stairs_teacher_env_cfg.py  台阶师生任务（多一个 height 观测组）
│       ├── agents_stairs.py                教师 PPO / 蒸馏两套 runner 配置
│       ├── go2_tasks__init__.py            三个任务的 gym 注册
│       └── eval_protocol.py                统一评测脚本
└── project_1_freefall_verification/   MuJoCo 自由落体验证
```

## 未包含的文件

以下是第三方课程资料，未上传，需自行从课程获取后放回原位：

- `project_1_freefall_verification/Project1：...作业说明.pdf`
- `project_1_freefall_verification/resources/xg/`（XG 机器人 URDF + STL 网格）
- `freefall_animation.gif`（渲染的是上述第三方模型）

`freefall_results.png` 保留（纯数据曲线，不含第三方模型）。

## 快速开始

环境搭建见 [docs/SETUP.md](docs/SETUP.md)。装好后：

```bash
conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES

# 用宇树官方配置训练平地
cd ~/Workspace/unitree_rl_lab
python scripts/rsl_rl/train.py --task Unitree-Go2-Velocity --headless \
  --num_envs 2048 --max_iterations 3000 \
  --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
```

> **RTX 50 系必读**：那两个 `multiGpu` 参数不能省。不加的话首次运行会卡死在
> `sim.reset()` 超过 30 分钟。原因见 [docs/FINDINGS.md](docs/FINDINGS.md)。

训练开始后先确认课程没锁死（`lin_vel_cmd_levels` 应约每 42 迭代 +0.1，见 SETUP 坑 8）：

```bash
grep -oE 'lin_vel_cmd_levels: *[0-9.]+' train.log | tail -5
```

评测（不要用训练日志里的 `error_vel_xy` 做跨配置比较）：

```bash
python scripts/rsl_rl/eval_protocol.py --task Unitree-Go2-Velocity-Stairs --headless \
  --num_envs 400 --vx 0.8 --rows 10 --tag stairs \
  --checkpoint logs/rsl_rl/<run>/model_2999.pt \
  --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
```

按台阶高度分档输出 vx / 净位移 / 路径 / 离地高 / 直立率 / 存活率，并写一份 json。

## 台阶方案：特权教师 → 盲学生蒸馏

台阶用两阶段方案，思路来自 [CTS (arXiv:2405.10830)](https://arxiv.org/abs/2405.10830)。
CTS 本身没开源，但它对标的那套两阶段基线 Isaac Lab 已内置（`DistillationRunner`）。
一个环境两个阶段，靠 `obs_groups` 切换谁看得见什么：

```
阶段一 教师PPO   {"actor":   ["policy","height"], "critic": ["policy","height"]}
阶段二 蒸馏      {"student": ["policy"],          "teacher": ["policy","height"]}
```

| 观测组 | 维度 | 谁看 |
|---|---|---|
| `policy` | 45 | 学生（实机真实拥有的本体感觉） |
| `height` | 187 | 只有老师 |
| `critic` | 247 | 评论家 |

学生用 LSTM（`rnn_hidden_dim=256`）承担时序记忆，所以不需要手工帧堆叠。
教师的 checkpoint 直接喂给蒸馏即可——`Distillation.load_state_dict` 会用
`teacher_state_dict or actor_state_dict` 兜底。
