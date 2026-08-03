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

### 曲线会先跌后升，但"还在谷底"和"卡死了"要分清

地形课程等级是 U 形的：策略早期太差被降级到最简单地形，学会走之后才重新爬升。

| | 起始 | 谷底 | 1500 迭代 |
|---|---|---|---|
| 越障 | 3.47 | 0.035 | **5.92** |
| 台阶 | 3.51 | 0.125 | 3.79 |

第一次只训 300 迭代，恰好停在谷底，误判为失败。Isaac Lab 这个 rough 配置的默认值是
`max_iterations = 1500`。

**但"多训几轮就会好"不能当默认解释**。后来用宇树官方配置重训台阶，3000 迭代下来
地形等级从头到尾压在 0.03，那不是 U 形曲线的谷底，是两个具体故障
（见下面第 3 节的课程 bug 和第 7 节的奖励结构）。区分方法：看指令等级
`Curriculum/lin_vel_cmd_levels` 有没有在涨，以及跟踪奖励是否已经过了阈值却仍不升级。

---

## 3. 宇树的速度指令课程有个 bug，会把整轮训练锁在 ±0.1 m/s

`mdp/curriculums.py` 的 `lin_vel_cmd_levels`，两行代码两个问题：

```python
if env.common_step_counter % env.max_episode_length == 0:   # ← 问题 1
    if reward > reward_term.weight * 0.8:                   # ← 问题 2
```

1. **闸门要求某个环境恰好在这一步重置**。`CurriculumManager.compute` 只在 `_reset_idx`
   里被调用，所以这个取模只在"有环境终止"的那些步上被检验。哪些环境在哪些步终止由初始
   回合相位固定下来，于是每次采样到的都是**同一批约 2 个环境**（共 2048 个）。
2. **然后就拿这 2 个环境做决策**。`env_ids` 是正在重置的子集，`reward` 是个 2 样本均值。
   在崎岪地形上，两个倒霉的环境可以永远压在阈值下面。

实测（Go2 台阶教师）：27 次闸门机会 0 次提升，`Curriculum/lin_vel_cmd_levels` 连续 1148
迭代精确等于 `0.1000`，而同期 `Episode_Reward/track_lin_vel_xy` 稳定在 1.45，阈值只要 1.2。
平地那次能正常爬升纯属抽到的两个环境在平地上表现均匀。

**连带后果**：指令被锁在 ±0.1 m/s，20 秒最多走 2 m，而地形课程升级要求 4 m，
所以 `terrain_levels` 也永久锁死在 0。而且此时的 `error_vel_xy` 是拿近乎为零的指令算出来的，
**数值虚低，完全不能用**（0.1513 看着比平地的 0.1921 还好）。

修复见 `patches/unitree_rl_lab/curriculum_fix.py`：保留提升规则不变（跟踪奖励过权重的 80%
就 +0.1），只改两个输入的测量方式——闸门改成按回合计数器边沿触发，奖励改成对所有"已跑过
回合 1/4 以上"的环境取速率均值。修复后提升点出现在第 42、84、125 迭代，正好是
1000/24 ≈ 41.7 迭代一次的理论闸门周期。

---

## 4. 评测方法：不要用单个环境

三段最初的录像都是 `--num_envs 1` 且速度指令随机采样，结果毫无统计意义：

- 平地那次抽到 `vx=-0.37, vy=-0.55`（后退加侧移）
- 越障那次单只机器人卡在方块上

**正确做法**：256 环境以上，强制一个已知的前进指令，关掉课程和观测噪声，报告中位数。
脚本见 `patches/unitree_rl_lab/eval_protocol.py`。

要点：

- **课程必须关掉**（`terrain_levels`、`lin_vel_cmd_levels` 都设成 `None`）。训练日志里的
  `error_vel_xy` 是在"课程恰好走到的指令范围 + 恰好停留的地形等级"上测的，两次训练之间
  根本不可比；课程卡住的那次反而因为在考简单卷子而**看起来更好**。
- **环境要铺满所有地形难度**：`terrain_generator.num_rows = 10` 配
  `max_init_terrain_level = 9`，然后**按难度分档报告**。只看总体中位数会把"5 cm 台阶就过不去"
  和"只有 23 cm 过不去"混成一个数。
- **基座高度要用离地高度，不能用世界坐标 Z**。金字塔台阶上地面本身有高低，世界 Z 会给出
  1.378 / −0.592 这种毫无意义的值。用 `height_scanner` 的 `ray_hits_w` 取中位数再相减。
- 报**净位移**和**路径长度**两个量。只有净位移分不清"原地踏步"和"绕圈跑了 15 m"；
  两个都报就能分清（正常直线行走时两者应该接近）。

```python
r.lin_vel_x = (0.8, 0.8); r.lin_vel_y = (0.0, 0.0); r.ang_vel_z = (0.0, 0.0)
env_cfg.commands.base_velocity.rel_standing_envs = 0.0
env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
env_cfg.observations.policy.enable_corruption = False
```

同时要分别看离地高度和直立率——Go2 正常站立约 0.32 m，掉到 0.10–0.13 m 就是趴着了。

### 坑：生成器地形是有限的，长回合会走出边界

平地任务用的是地形生成器，尺寸 = `num_rows × num_cols` 块 8×8 m。评测时若传
`--rows 1`（平地只需一种难度），得到的是 **8 m × 160 m** 加 20 m 边界，沿短边从中心到边缘
只有约 **24 m**。复位航向是 ±π 随机的，机器狗沿直线走出去就掉下地形。

| 回合时长 | 0.76 m/s 走的距离 | 结果 |
|---|---|---|
| 20 秒 | 15 m | 在地形内，100 % 存活 |
| 600 秒 | 456 m | 大部分个体走出边界，存活率 2 % |

同一个策略换成无限平面后 600 秒存活 **100 %**（无推力）/ **99.2 %**（标称推力）。

**判据**：任何长于约 30 秒的评测，必须用 `--infinite_plane`（把 `terrain_type` 换成
`plane`），或者把地形放大到路程放不下为止。

这个陷阱危险在于它**不报错**、两组数据都"真实"：20 秒的 100 % 和 600 秒的 2 % 都是如实测量，
错的是把后者解读成"策略会自己摔倒"。当时还基于它算出自洽的单次推倒概率 4.6 %、
反推出"20 秒看不出、600 秒必然倒"的机制——**错误的前提配上正确的算术，会产出非常可信的
错误结论**。

**发现它的唯一办法是无扰动对照**：关掉推力后存活率仍是 2.0 %、路径中位仍是 33.8 m
（有推力时 2.3 %、35.9 m），几乎相同 → 摔倒与推力无关 → 问题不在扰动。
凡是怀疑"抗扰动能力不足"，先把扰动关掉跑一遍，这条对照几乎免费。

### 坑：地形生成器的 `curriculum` 默认是 `False`，地形等级会变成一个假指标

`TerrainGeneratorCfg.curriculum` 默认 **False**，此时每块地形的难度是**随机采样**的，
行号不再代表难度。于是 `Curriculum/terrain_levels`（行号均值）毫无意义——"0 级"可能就是
0.23 m 的台阶，被降级的机器人落在随机难度上，升级变成一直输的抛硬币。

宇树的 `RobotEnvCfg.__post_init__` 里确实有自动打开的逻辑：

```python
if getattr(self.curriculum, "terrain_levels", None) is not None:
    self.scene.terrain.terrain_generator.curriculum = True
```

但**它跑在子类替换地形生成器之前**，所以标志落在了被丢弃的 `COBBLESTONE_ROAD_CFG` 上。
子类里这样写就中招：

```python
def __post_init__(self):
    super().__post_init__()                       # 给旧生成器设了 True
    self.scene.terrain.terrain_generator = MY_CFG  # 然后整个扔掉，MY_CFG 还是默认 False
```

**要在生成器 cfg 里直接写 `curriculum=True`**，与调用顺序无关。同迭代实测差异：

| 迭代 | curriculum=False | curriculum=True |
|---|---|---|
| 450 | 0.0015 | **0.0229** |
| 550 | 0.0024 | **0.0743** |
| 601 | 0.0029 | **0.1513** |

601 迭代差 53 倍。False 的那次从第 250 迭代压在 0，到 815 迭代只爬到 0.0098。

这个坑还会**污染评测报告**：按难度分档的表格只在 `curriculum=True` 时有意义。
`curriculum=False` 下各行数字接近是随机难度的预期结果，不能据此推断"连最矮的台阶也过不去"。

### 坑：回合最后一步读到的是重置**之后**的状态

回合超时那一步，`env.step()` 内部已经完成了重置，返回的所有 buffer 都是新出生点的状态。
把它当轨迹终点，一次 15 m 的行走会被算成 0.5 m（出生点到新出生点的距离），
路径长度还会被那次瞬移多加一段——实测 3.2 m 的真实路径 + 2.9 m 的瞬移 = 6.1 m，
正好是观察到的"约 2 倍"。

累积时必须排除当步已重置的环境：

```python
live = alive & ~dones.bool().flatten()   # 本步存活 且 没有重置
```

这个 bug 让我先误判成"机器狗在绕圈"，逐帧打印轨迹才定位到。

### 观测噪声"看不出差别"不等于稳健

平地策略开标称噪声（`base_ang_vel` ±0.2 rad/s、`joint_vel_rel` ±1.5 rad/s、
`projected_gravity` ±0.05、`joint_pos_rel` ±0.01 rad）后，vx 从 0.756 变成 0.755，
位移 14.81 → 14.85。这**不能**当作稳健性证据——报的是 999 步时间均值再取 256 环境中位数，
零均值噪声在这种统计量里被平均掉了。

把噪声范围放大 5 倍才看出效果：vx 0.686（−9%）、位移 13.60 m、存活率 98%。
所以评测脚本带了 `--noise_scale`，用来确认开关真的起作用；
只报"开了噪声没变化"是自证不了任何东西的。

---

## 5. 自己写推理脚本容易踩的坑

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

## 6. 关于开源预训练模型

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

## 7. 官方配置 vs 通用配置

unitree_rl_lab 的 Go2 配置有两个关键设计：

- **策略是盲的**：观测里没有 `base_lin_vel`、没有高度扫描，只有角速度、重力投影、指令、
  关节位置/速度、上一步动作。critic 才拿特权信息。这是面向 sim2real 的做法。
- **默认地形只有 `flat`**：`COBBLESTONE_ROAD_CFG` 里 boxes、pyramid_stairs 全部注释掉了。

台阶任务因此需要新建（见 `patches/unitree_rl_lab/velocity_stairs_env_cfg.py`）：台阶地形参数
原样照抄宇树自己注释掉的那段、`history_length = 5`（盲策略靠本体感觉历史推断台阶）、
critic 高度扫描。**actor 保持盲态，实机部署性不变。**

早期对比（同为平地）：

| 配置 | 迭代 | error_vel_xy |
|---|---|---|
| 通用 velocity 任务 | 300 | 1.354 |
| unitree_rl_lab 官方 | 129 | 0.238 |

### 但光开地形不够：平地专用的惩罚项会直接阻止爬楼梯

只开地形、不动奖励，3000 迭代后的实测（256+ 环境标准评测）：

| 台阶高 | vx | 净位移 | 路径 | 离地高 | 直立率 |
|---|---|---|---|---|---|
| 0.05 m | 0.609 | 1.45 m | 1.71 m | 0.333 | 96 % |
| 0.13 m | 0.066 | 1.29 m | 1.95 m | 0.333 | 100 % |
| 0.23 m | 0.242 | 1.42 m | 1.88 m | 0.335 | 100 % |

**位移在所有难度上都是 1.4 m 左右，连 5 cm 台阶都一样**，而离地高 0.333、直立率 100%。
中心平台宽 3.0 m，出生点到第一级立面正好 1.5 m——它走出平台、撞上第一级就停住了。
如果是"看不见台阶"，5 cm 和 23 cm 该有区别；完全一样说明它根本没在尝试抬腿。

对照实验（同一套地形课程机制，3000 迭代）：

| 奖励来源 | 地形等级 |
|---|---|
| Isaac Lab 通用 rough | **5.92 / 9** |
| 宇树 Go2 平地配置 | 0.03 / 9 |

差别就在下面这几项，而且**全部是 Isaac Lab 官方 rough 配置里已经设好的值**，不是自拟权重：

| 项 | 宇树平地 | 改为 | 依据 |
|---|---|---|---|
| `flat_orientation_l2` | −2.5 | **0.0** | `LocomotionVelocityRoughEnvCfg`；−2.5 是 Isaac Lab 在 *flat* 配置里额外加上去的 |
| `dof_pos_limits` | −10.0 | **0.0** | 同上 |
| `undesired_contacts` | −1.0，含 `.*_calf` @1 N | **整项删除** | `UnitreeGo2RoughEnvCfg` |
| `feet_air_time` | 0.1 | **0.01** | 同上 |
| `bad_orientation` | 0.8 rad (46°) | **1.2 rad (69°)** | Isaac Lab rough 无此项；0.23 m 台阶配 0.3 m 踏面本身是 37° 坡，迈步中机身俯仰会超过 46° |

道理很直白：**惩罚机身保持水平就是在惩罚爬楼梯**；小腿碰台阶棱在 1 N 阈值下必然扣分；
抬腿需要关节打到接近极限。这套惩罚宇树本来只给平地用，把台阶地形打开却不关掉它们，
策略的最优解就是站在第一级前面不动。
