# 在另一台机器上复现

环境搭建见 [SETUP.md](SETUP.md)（Miniconda → Isaac Sim 5.1 + Isaac Lab 2.3.2 → unitree_rl_lab，
全程不需要 sudo）。装完后应用本仓库的补丁：

```bash
cd ~/Workspace/unitree_rl_lab
git apply ~/Workspace/unitee-sim/patches/unitree_rl_lab/0001-rsl_rl-5x-shim-and-go2-urdf.patch

P=~/Workspace/unitee-sim/patches/unitree_rl_lab
G=source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2
cp $P/curriculum_fix.py $P/velocity_stairs_env_cfg.py $P/velocity_stairs_teacher_env_cfg.py \
   $P/agents_stairs.py $P/velocity_fast_env_cfg.py $P/agents_fast.py $G/
cp $P/go2_tasks__init__.py $G/__init__.py
mkdir -p scripts/bridge
cp $P/eval_protocol.py $P/speed_sweep.py $P/play_track.py scripts/rsl_rl/
cp ~/Workspace/unitee-sim/patches/bridge/*.py scripts/bridge/
```

每次运行前：

```bash
conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
K="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"   # RTX 50 系必须
```

注册出来的任务：

| 任务 ID | 用途 |
|---|---|
| `Unitree-Go2-Velocity` | 宇树原版平地，指令上限 ±1.0 m/s |
| `Unitree-Go2-Velocity-Fast` | 高速平地，指令上限 −1.5~3.0 m/s |
| `Unitree-Go2-Velocity-Stairs` | 台阶，盲策略 |
| `Unitree-Go2-Velocity-Stairs-TS` | 台阶，特权教师 / 蒸馏共用 |

---

## 训练

```bash
# 平地（基线，约 2 小时 / 3000 迭代 @ 4096 环境）
python scripts/rsl_rl/train.py --task Unitree-Go2-Velocity --headless \
  --num_envs 4096 --max_iterations 3000 --kit_args "$K"

# 高速平地（从平地 checkpoint 续训更快）
python scripts/rsl_rl/train.py --task Unitree-Go2-Velocity-Fast --headless \
  --num_envs 4096 --max_iterations 3000 \
  --resume --load_run <平地run目录名> --checkpoint model_2999.pt --kit_args "$K"
```

`--resume` 是 store_true，**后面不要跟 `True`**，否则 hydra 会把它当成覆盖项报
`Error parsing override 'True'`。

**训练开始后第一件事**：确认指令课程没锁死。正常情况约每 42 迭代 +0.1。

```bash
grep -oE 'lin_vel_cmd_levels: *[0-9.]+' train.log | uniq | head
```

一直是 `0.1000` 说明中了上游那个 bug（[FINDINGS 第 3 节](FINDINGS.md)），
本仓库的 `curriculum_fix.py` 已修，台阶与高速任务默认启用；原版平地任务没有。

---

## 评测

### 短回合功能测试（20 秒）

```bash
python scripts/rsl_rl/eval_protocol.py --task Unitree-Go2-Velocity --headless \
  --num_envs 256 --rows 1 --vx 0.8 --tag flat --checkpoint <ckpt> --kit_args "$K"
```

### 长回合续航（必须用 `--infinite_plane`）

```bash
python scripts/rsl_rl/eval_protocol.py --task Unitree-Go2-Velocity --headless \
  --num_envs 256 --rows 1 --vx 0.8 --noise --steps 30000 --infinite_plane \
  --tag endur --checkpoint <ckpt> --kit_args "$K"
```

**`--infinite_plane` 不能省。** 生成器地形只有 8 m × 160 m，30 秒以上的回合机器狗会走出
边界掉下去，存活率会从 99 % 变成 2 %，而且不报任何错。详见
[FINDINGS](FINDINGS.md) 里"生成器地形是有限的"那一节。

配套开关：

| 开关 | 作用 |
|---|---|
| `--no_push` | 关掉 `push_robot` 扰动。**怀疑抗扰动能力不足时，先跑这个对照** |
| `--push_vel V` / `--push_interval lo,hi` | 改推力幅值与间隔。密集推力把"存活率"变成有分辨率的"单次推倒率" |
| `--tilt_limit R` | 改 `bad_orientation` 判死角（默认 0.8 rad 是瞬时判死，偏严） |
| `--noise` / `--noise_scale N` | 观测噪声。标称噪声在时间均值里看不出差别，要放大才验证得了开关是否生效 |
| `--subterrain NAME` | 只保留一种子地形。台阶必须这样测，否则上行和下行混在同一行里 |
| `--rows N` | 铺满 N 个难度等级并**分档报告** |

### 速度阶跃扫描

```bash
python scripts/rsl_rl/speed_sweep.py --task Unitree-Go2-Velocity-Fast --headless \
  --num_envs 128 --hold 4.0 --setpoints "0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0" \
  --tag fast --checkpoint <ckpt> --kit_args "$K"
```

输出每个设定点的稳态速度、跟踪率、上升时间、超调、关节峰值转速与力矩（后两者用于判断
是否已触及 Go2HV 执行器的 13.5 rad/s 拐点与 20.2 N·m 峰值力矩）。

### 录像

```bash
python scripts/rsl_rl/play_track.py --task Unitree-Go2-Velocity --headless \
  --num_envs 16 --vx 0.8 --video --video_length 400 --checkpoint <ckpt> --kit_args "$K"
```

`play_track.py` 相比官方 `play.py` 多了跟随相机和强制指令。默认相机是静态远景，机器人只有
几个像素；指令随机采样会让短片段看起来像"不会走"。

---

## 已验证的基准数字

平地策略（`Unitree-Go2-Velocity`，3000 迭代），供其他机器对照：

| 测试 | 结果 |
|---|---|
| 600 秒续航 · 无限平面 · 无推力 | 存活 **100.0 %**，路径中位 454 m |
| 600 秒续航 · 无限平面 · 标称推力 ±0.5 / 5–10 s | 存活 **99.2 %** |
| 600 秒续航 · 无限平面 · 推力 ±1.0 / 3–5 s | 存活 **0.0 %**（失效边界很陡） |
| 9 工况 20 秒扫描 | 跟踪率 87–98 %，零跌倒 |
| 速度阶跃（指令 1.0） | 实际 0.953，零超调 |

高速策略（`Unitree-Go2-Velocity-Fast`）：

| 测试 | 结果 |
|---|---|
| 最高实测速度 | **3.333 m/s**（指令 3.5，跟踪率 95 %） |
| 600 秒续航 · 标称推力 | 存活 **99.2 %**，路径中位 511 m |

台阶（未通过，见 [PROGRESS](PROGRESS.md)）：下行台阶位移 4.89 m / dz −1.0 m；
上行台阶位移 0.92–1.35 m / dz 为负，与台阶高度无关。

---

## SCAN-Planner 联调（可选，未打通）

需要另建一个 ROS 2 环境，见 [PROGRESS 第三节](PROGRESS.md)。要点：

```bash
conda create -n ros_humble python=3.11 -y -c conda-forge
conda activate ros_humble
conda config --env --add channels conda-forge
conda config --env --add channels robostack-staging
conda install -y -c robostack-staging -c conda-forge ros-humble-desktop \
  ros-humble-pcl-conversions ros-humble-pcl-ros ros-humble-cv-bridge ros-humble-tf2-ros \
  ros-humble-tf2-geometry-msgs ros-humble-message-filters ros-humble-xacro \
  ros-humble-robot-state-publisher
conda install -y -c conda-forge compilers cmake ninja make pkg-config \
  colcon-common-extensions armadillo eigen boost-cpp glm glew glfw libglu mesalib pyzmq

git clone -b ros2-community https://github.com/wuyi2121/SCAN-Planner.git
cd SCAN-Planner
git apply ~/Workspace/unitee-sim/patches/scan_planner/0001-ros2-humble-conda-forge-build.patch
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DPython3_ROOT_DIR="$CONDA_PREFIX" -DPython3_FIND_STRATEGY=LOCATION
```

`Python3_*` 那三个参数不能省，否则 CMake 会找到系统 Python 3.12 而不是环境里的 3.11。
补丁修的是 Boost/PCL 传递依赖和 `tf2/utils.hpp` 在 Humble 下不存在的问题。

三进程联调（Isaac Lab / ROS 桥接 / 规划器）：

```bash
# 终端 1（env_isaaclab）
python scripts/bridge/isaac_side.py --task Unitree-Go2-Velocity-Fast --headless \
  --obstacles 0 --checkpoint <ckpt> --kit_args "$K"
# 终端 2（ros_humble）
python scripts/bridge/ros_side.py
# 终端 3（ros_humble）
ros2 launch scripts/bridge/isaac_planner.launch.py navi_mode:=1
# 终端 4：发目标点
ros2 topic pub --once /move_base_simple/goal geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'world'}, pose: {position: {x: 8.0, y: 0.0, z: 0.3}, orientation: {w: 1.0}}}"
```

当前状态：位姿、点云、cmd_vel 三条链路都通，规划器用真实位姿规划成功，但
`closed_loop_controller` 的航向环不收敛，机器人原地打转。详见 PROGRESS。

**调试注意**：残留进程会污染结果。检查方法：

```bash
ps -eo pid,etime,args --no-headers | grep -E "isaac_side|ros_side|scan_planner|go2_kinematic" | grep -v grep
```

不要用 `pkill -f <pattern>`——它会匹配到发起它的那条 shell 命令行本身，把自己杀掉。
先 `pgrep` 列 PID 再单独 `kill`。
