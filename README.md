# unitee-sim

Unitree Go2 四足机器人仿真验证记录。两部分内容：

1. **Project 1** — MuJoCo 自由落体动力学验证（深蓝学院课程作业）
2. **Go2 运动策略训练** — 在 Isaac Lab 中训练平地行走、翻越障碍、爬台阶三个场景

硬件：RTX 5090（Blackwell / sm_120）· Ubuntu 24.04 · Isaac Sim 5.1.0 · Isaac Lab 2.3.2

---

## 当前状态

| 场景 | 配置来源 | 速度跟踪误差 | 结论 |
|---|---|---|---|
| 平地 | 通用 velocity 任务（300 迭代） | 1.354 m/s | 不通过，蜷缩不走 |
| 翻越障碍 | 通用 rough 任务（1500 迭代） | 0.372 m/s | **通过**，实际 0.78 / 指令 0.80 m/s |
| 爬台阶 | 通用 rough 任务（1500 迭代） | 0.709 m/s | 不通过，卡在台阶立面 |
| 平地（重训） | unitree_rl_lab 官方配置 | 进行中 | — |
| 爬台阶（重训） | 官方配置 + 台阶地形 | 进行中 | — |

**判据说明**：只看 `Metrics/base_velocity/error_vel_xy`（越小越好，指令范围 ±1 m/s）。
平均回报和存活步数都会骗人——蜷在地上的机器狗不触发 `base_contact` 终止，存活步数照样接近
1000 步，回报也是正数。详见 [docs/FINDINGS.md](docs/FINDINGS.md)。

---

## 目录结构

```
├── docs/
│   ├── SETUP.md              环境搭建完整步骤（含所有踩过的坑）
│   ├── FINDINGS.md           验证结论与教训
│   └── go2_report.html       三场景验证报告（可直接用浏览器打开，内嵌录像）
├── patches/
│   ├── isaaclab/             Isaac Lab 的辅助脚本（跟随相机回放、观测探针）
│   └── unitree_rl_lab/       让官方包在 Isaac Lab 2.3.2 上跑起来的补丁 + 台阶任务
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
