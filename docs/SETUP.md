# 环境搭建

实测环境：Ubuntu 24.04.4 · RTX 5090 32 GB（驱动 580.159.03）· i9-14900KF · 62 GB 内存。
全程**不需要 sudo**。

---

## 1. Miniconda

系统自带 Python 3.12 且没有 pip，所以先装 Miniconda：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -u -p ~/miniconda3 && rm ~/miniconda.sh
~/miniconda3/bin/conda init --all && source ~/.bashrc
```

### 坑 1：Anaconda 默认频道要求接受服务条款

conda 26 在解析 `repo.anaconda.com/pkgs/{main,r}` 前会要求接受 ToS，非交互式直接报
`CondaToSNonInteractiveError`。改用 conda-forge 绕开（社区维护，无 ToS 限制）：

```bash
conda config --system --remove channels defaults
conda config --system --add channels conda-forge
conda config --add channels conda-forge
conda config --set channel_priority strict
```

注意 `defaults` 同时存在于 `~/.condarc` 和 `~/miniconda3/.condarc`，两处都要清。

---

## 2. Isaac Sim 5.1 + Isaac Lab 2.3.2

```bash
conda create -n env_isaaclab python=3.11 -y     # Isaac Sim 5.x 强制 3.11
conda activate env_isaaclab
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

git clone https://github.com/isaac-sim/IsaacLab.git --branch main
cd IsaacLab && ./isaaclab.sh --install
```

### 坑 2：torch 必须是 cu128 构建

`isaacsim[all]==5.1.0` 自带的 torch 2.7.0 是 **cu126** 构建，没有 sm_120 kernel，
在 RTX 50 系上根本跑不了。验证：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"
# 必须出现 sm_120，且版本号带 +cu128
```

### 坑 3：torchaudio 会被弄丢

`./isaaclab.sh --install` 会装 stable-baselines3 2.9.0，它要求 torch≥2.8，把 torch 顶到 2.13；
最后一步再 pin 回 2.7.0+cu128 时 torchaudio 没跟着装回来，而 `isaacsim-core` 依赖它：

```bash
pip install torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

### 坑 4：`./isaaclab.sh --install` 返回 EXIT=1 是假失败

所有 pip 步骤都成功了，它只是最后卡在 Omniverse EULA 交互提示上
（无 TTY → `Unable to bootstrap inner kit kernel: EOF when reading a line`）。
判断成败要看包是否装上，不要看 exit code。之后所有运行都需要：

```bash
export OMNI_KIT_ACCEPT_EULA=YES
```

### 已知无解冲突

stable-baselines3 2.9.0 要 torch≥2.8，与 Isaac Sim 的 2.7.0 死锁，**SB3 不可用**。
rsl_rl / rl_games / skrl 都正常，Unitree 任务用的是 rsl_rl，不受影响。
不要用升级 torch 去"修"它，那会搞坏 Isaac Sim。

---

## 3. unitree_rl_lab（宇树官方 Isaac Lab 环境）

版本要求 Isaac Sim 5.1.0 + Isaac Lab 2.3.0，与上面完全对得上。

```bash
cd ~/Workspace
git clone https://github.com/unitreerobotics/unitree_rl_lab.git
git clone https://github.com/unitreerobotics/unitree_ros.git      # 机器人 URDF，1.6 GB
conda activate env_isaaclab
cd unitree_rl_lab && ./unitree_rl_lab.sh -i
```

### 坑 5：安装脚本返回 EXIT=2，同样是假失败

包装好了（`unitree_rl_lab-0.2.1`），失败的是往 `/usr/local/share/zsh` 注册命令补全
（需要 sudo）以及一个不存在的 conda `activate.d` 目录。补上后者即可：

```bash
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
cat > $CONDA_PREFIX/etc/conda/activate.d/setenv.sh <<'EOF'
export ISAACLAB_PATH=$HOME/Workspace/IsaacLab
export RESOURCE_NAME="IsaacSim"
EOF
```

### 坑 6：改用 URDF 而不是 USD

`assets/robots/unitree.py` 默认走 `UNITREE_MODEL_DIR` 的 USD 文件（需从 HuggingFace 下载），
URDF 那行是注释掉的。Isaac Sim ≥5.0 支持直接读 URDF，改成这条更省事。
见 `patches/unitree_rl_lab/0001-*.patch`，同时把 `UNITREE_ROS_DIR` 指向 unitree_ros 的路径。

### 坑 7：rsl_rl schema 不兼容，训练直接崩

```
KeyError: 'class_name'   （ppo.py:477 construct_algorithm）
```

unitree_rl_lab 用旧的 `RslRlPpoActorCriticCfg` 写法，而环境里是 rsl-rl-lib **5.0.1**，
要求新的 `actor`/`critic` + `class_name` 结构。Isaac Lab 自己的 `train.py` 靠
`handle_deprecated_rsl_rl_cfg()` 兜底，unitree_rl_lab 的没调。补丁给它的 `train.py`
和 `play.py` 都补上了这个 shim，不改任何配置语义。

`play.py` 另外还有两处与 Isaac Lab 2.3.x 不兼容，补丁一并修了：

- `from isaaclab.utils.pretrained_checkpoint import ...` —— 该模块在 2.3.x 不存在，
  只有 `--use_pretrained_checkpoint` 才需要，改成 try/except 惰性报错。
- `runner.alg.policy` —— rsl-rl 5.x 里改名成 `alg.actor`，报
  `'PPO' object has no attribute 'policy'`。改成优先用
  `runner.export_policy_to_jit()`（5.x 官方导出接口），旧版本走原路径。

修完后 `play.py` 实测可以正常导出 `policy.pt` / `policy.onnx` 并录制视频。

### 坑 8：速度指令课程会锁死，整轮训练白跑

`mdp/curriculums.py` 的 `lin_vel_cmd_levels` 有可能让 `Curriculum/lin_vel_cmd_levels`
永久停在初始的 `0.1000`，机器狗全程只被要求走 ±0.1 m/s。此时 `error_vel_xy` 虚低到 0.15，
看起来比正常训练还好，而 `Curriculum/terrain_levels` 会跟着永久锁死在 0。
机制和修复见 [FINDINGS.md 第 3 节](FINDINGS.md)。

**训练开始后必查**：`lin_vel_cmd_levels` 是否在涨。正常情况约每 42 迭代 +0.1。

应用补丁：

```bash
cd ~/Workspace/unitree_rl_lab
git apply ~/Workspace/unitee-sim/patches/unitree_rl_lab/0001-rsl_rl-5x-shim-and-go2-urdf.patch

P=~/Workspace/unitee-sim/patches/unitree_rl_lab
G=source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2
# 课程修复 + 台阶任务 + 师生蒸馏任务
cp $P/curriculum_fix.py $P/velocity_stairs_env_cfg.py \
   $P/velocity_stairs_teacher_env_cfg.py $P/agents_stairs.py $G/
cp $P/go2_tasks__init__.py $G/__init__.py     # 注册三个任务
# 统一评测脚本
cp $P/eval_protocol.py scripts/rsl_rl/
```

注册出来的任务：

| 任务 ID | 用途 |
|---|---|
| `Unitree-Go2-Velocity` | 宇树原版平地 |
| `Unitree-Go2-Velocity-Stairs` | 台阶，盲策略 |
| `Unitree-Go2-Velocity-Stairs-TS` | 台阶，阶段一特权教师 / 阶段二蒸馏共用 |

`go2_tasks__init__.py` 会覆盖 `__init__.py`，它包含宇树原有的 `Unitree-Go2-Velocity`
注册，不会丢东西。

---

## 4. MuJoCo（Project 1 自由落体验证）

```bash
conda create -n freefall python=3.10 -y && conda activate freefall
pip install -r project_1_freefall_verification/requirements.txt
pip install "mujoco==3.2.7"        # 见下
```

### 坑 9：mujoco 必须锁 3.2.7

MuJoCo ≥3.3 把 `data.qM` 改名成 `data.M`，`mj_fullM` 签名也从
`mj_fullM(model, M, data.qM)` 变成 `mj_fullM(model, data, dst)`。
课程代码和讲义用的是老写法，装 3.11 会直接
`AttributeError: 'MjData' object has no attribute 'qM'`。

---

## 5. 运行前必设

```bash
conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
# RTX 50 系必须关多 GPU 渲染，否则首次运行卡死在 sim.reset()
KIT="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
```

机器无显示器（headless），所有命令都要带 `--headless`。
