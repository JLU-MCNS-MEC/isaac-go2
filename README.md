# unitee-sim

Unitree Go2 四足机器人仿真验证记录。两部分内容：

1. **Project 1** — MuJoCo 自由落体动力学验证（深蓝学院课程作业）
2. **Go2 运动策略训练** — 在 Isaac Lab 中训练平地行走、翻越障碍、爬台阶三个场景

硬件：RTX 5090（Blackwell / sm_120）· Ubuntu 24.04 · Isaac Sim 5.1.0 · Isaac Lab 2.3.2

---

## 当前状态

统一评测（指令强制 0.8 m/s 前进、课程与观测噪声关闭、20 秒、报中位数）：

| 场景 | 配置来源 | 实际 vx | 净位移 | 离地高 | 结论 |
|---|---|---|---|---|---|
| 平地 | unitree_rl_lab 官方（3000 迭代） | **0.755** | **14.81 m** | 0.335 m | **通过** |
| 翻越障碍 | 通用 rough 任务（1500 迭代） | 0.78 | — | — | **通过**，地形等级 5.92/9 |
| 爬台阶 | 官方配置 + 仅开台阶地形（3000 迭代） | 0.254 | 1.42 m | 0.334 m | 不通过，走到第一级立面停住 |
| 爬台阶 | + Isaac Lab rough 奖励（教师/盲基线） | 进行中 | — | — | — |
| 爬台阶 | + 教师→盲学生蒸馏 | 待启动 | — | — | — |

早期用通用配置训的平地（300 迭代，误差 1.354）和台阶（1500 迭代，误差 0.709）都不通过，
已被上面的重训取代。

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
