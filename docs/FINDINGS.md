# 验证结论与教训

---

## 1. RTX 50 系（Blackwell / sm_120）必须关掉多 GPU 渲染

```bash
--kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
```

`apps/isaaclab.python.headless.kit` 第 67–68 行默认开启
`renderer.multiGpu.enabled` / `autoEnable`。单张 5090 上的表现：

| | 不加参数 | 加参数 |
|---|---|---|
| 冷缓存首次启动 | 卡在 `sim.reset()` 超过 30 分钟，515% CPU、96 线程，`isaacsim/kit/cache/` 停在 269 字节 | 3.68 秒启动 |
| 热缓存关闭阶段 | `simulation_app.close()` 挂死（timeout 124） | 正常退出 |

Kit 本身 5.98 秒就启动完成并持续心跳，所以不是启动失败，是渲染器初始化卡住。

相机是可用的：RGB、深度、语义分割在这张卡上都正常渲染（实测 240×320，深度有效像素
42174/76800）。只有 `TiledCamera` 存在[已知的 sm_120 挂起问题](https://github.com/isaac-sim/IsaacLab/issues/4951)需要避开。

---

## 2. 判断策略好坏只看速度跟踪误差

**用 `Metrics/base_velocity/error_vel_xy`**（m/s，越小越好，对照指令范围 ±1 m/s）。

实测三个策略：

| 策略 | error_vel_xy | 64 环境回放实际/指令速度 | 直立率 | 结论 |
|---|---|---|---|---|
| 平地 300 迭代 | 1.354 | 0.00 / 0.60 | 100 % | 蜷缩到 0.137 m 不动 |
| 越障 1500 迭代 | 0.372 | **0.78 / 0.80** | 98–100 % | 正常行走 |
| 台阶 1500 迭代 | 0.709 | 0.00 / 0.60 | 94–100 % | 卡在立面上 |

### 为什么回报和存活步数会骗人

一只蜷在地上的机器狗**不触发 `base_contact` 终止**，所以存活步数照样接近 1000 步上限；
而回报每步要乘 `step_dt = 0.02`，所以 11.12 的回合回报看着正常，其实每步只有 0.011。
我最初就是拿这两个指标判定"通过"，是错的。

**直立率高也不等于在走**——平地和台阶两个失败案例的直立率都是 94–100%，
姿态完全正常，但前向速度是 0。

### 第二个可靠指标：地形课程等级

`Curriculum/terrain_levels` 升级的判据是单回合位移必须超过 4 m
（地形块 8×8 m、回合 20 s），蜷着爬的机器人做不到。越障策略升到 5.92/9，
这是它确实会走的独立证据。

### 曲线会先跌后升，别在谷底停手

地形课程等级是 U 形的：策略早期太差被降级到最简单地形，学会走之后才重新爬升。

| | 起始 | 谷底 | 1500 迭代 |
|---|---|---|---|
| 越障 | 3.47 | 0.035 | **5.92** |
| 台阶 | 3.51 | 0.125 | 3.79 |

第一次只训 300 迭代，恰好停在谷底，误判为失败。Isaac Lab 这个 rough 配置的默认值是
`max_iterations = 1500`。

---

## 3. 评测方法：不要用单个环境

三段最初的录像都是 `--num_envs 1` 且速度指令随机采样，结果毫无统计意义：

- 平地那次抽到 `vx=-0.37, vy=-0.55`（后退加侧移）
- 越障那次单只机器人卡在方块上

**正确做法**：64 环境以上，强制一个已知的前进指令，报告中位数。

```bash
# 强制指令可通过修改 env_cfg.commands.base_velocity.ranges 实现
r.lin_vel_x = (0.8, 0.8); r.lin_vel_y = (0.0, 0.0); r.ang_vel_z = (0.0, 0.0)
env_cfg.commands.base_velocity.rel_standing_envs = 0.0
```

同时要分别看基座高度和直立率——Go2 正常站立约 0.32 m，掉到 0.10–0.13 m 就是趴着了。

---

## 4. 自己写推理脚本容易踩的坑

不要照抄 `scripts/tutorials/03_envs/policy_inference_in_usd.py` 里
`torch.jit.load(policy.pt)` + `policy(obs["policy"])` 的写法。

rsl-rl-lib 5.x 引入了 observation groups，导出走的是 `runner.export_policy_to_jit()`。
喂原始 `obs["policy"]` 不会报异常，只会让机器人**静默塌陷**：从 0.40 m 沉到 0.10 m 后冻住，
`terminations=0`、`actual_vx=0.00`，看起来完全像物理或场景问题。

正确做法是照抄 `scripts/reinforcement_learning/rsl_rl/play.py`：
`gym.make()` → `RslRlVecEnvWrapper` → `OnPolicyRunner` → `runner.get_inference_policy()`。

想要有界的可视化检查，最省事的是直接用官方 `play.py` 加 `--video --video_length N`，
它会自己跑完 N 步退出并写出 mp4。

相机默认是静态远景，机器人在画面里只有几个像素。要跟随机器人得在代码里设
（`env.viewer.asset_name` 是 `str | None` 类型，hydra 传字符串会被
`from_dict` 拒绝，报 `Expected NoneType, Received str`）：

```python
env_cfg.viewer.origin_type = "asset_root"
env_cfg.viewer.asset_name = "robot"
env_cfg.viewer.eye = (2.2, 2.2, 1.3)
```

见 `patches/isaaclab/play_track.py`。

---

## 5. 关于开源预训练模型

**宇树没有开源 Go2 的运动策略权重**（2026-08 实测）：

| 来源 | Go2 权重 | 说明 |
|---|---|---|
| Isaac Lab 自带 | 无 | Nucleus 上只有 ANYmal-C Blind 和 Agile |
| unitree_rl_gym | 无 | `deploy/pre_train/` 只有 g1 / h1 / h1_2，Go2 只有配置和 URDF |
| unitree_rl_lab | 无 | 只有 g1_29dof 的 ONNX |
| walk-these-ways-go2 | **有** | `ac_weights_019999.pt` + JIT 导出，已验证能在 torch 2.7.0+cu128 加载 |

walk-these-ways 的观测是 70 维 × 30 步历史 + 步态指令，与 Isaac Lab 的完全不同，
要接进来得写观测适配器。它的训练栈是 Isaac Gym，在 sm_120 上跑不了，但权重本身可用。

---

## 6. 官方配置 vs 通用配置

unitree_rl_lab 的 Go2 配置有两个关键设计：

- **策略是盲的**：观测里没有 `base_lin_vel`、没有高度扫描，只有角速度、重力投影、指令、
  关节位置/速度、上一步动作。critic 才拿特权信息。这是面向 sim2real 的做法。
- **默认地形只有 `flat`**：`COBBLESTONE_ROAD_CFG` 里 boxes、pyramid_stairs 全部注释掉了。

台阶任务因此需要新建（见 `patches/unitree_rl_lab/velocity_stairs_env_cfg.py`），改动三处，
全部是把宇树自己写好但注释掉的东西启用：台阶地形参数原样照抄、
`history_length = 5`（盲策略靠本体感觉历史推断台阶）、critic 高度扫描。
**actor 保持盲态，实机部署性不变。**

早期对比（同为平地）：

| 配置 | 迭代 | error_vel_xy |
|---|---|---|
| 通用 velocity 任务 | 300 | 1.354 |
| unitree_rl_lab 官方 | 129 | 0.238 |
