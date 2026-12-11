<div align="right">

[English](README.md) | **中文**

</div>

# video2robot

**把单目真人视频变成机器人动作，并直接产出可训练的 [PartyMimic](https://github.com/27daiwu/PartyMimic) 动作片段。**

本仓库是对两个优秀开源项目的工程化封装：[PromptHMR](https://github.com/yufu-wang/PromptHMR) 从视频恢复三维人体姿态，[GMR](https://github.com/YanjieZe/GMR) 把人体动作重定向到机器人。在此之上，本仓库增加了一个统一的 shell 入口，把 MP4 直接转成 PartyMimic 原生的 50 Hz 动作片段，并提供交互式 MuJoCo 播放/剪辑器和用 PartyMimic 自身加载器做的校验。本项目 fork 自 [AIM-Intelligence/video2robot](https://github.com/AIM-Intelligence/video2robot)；PartyMimic 对接、播放器与剪辑器由我们添加。

```
视频 ──▶ PromptHMR ──▶ SMPL-X ──▶ GMR ──▶ 机器人动作 ──▶ PartyMimic NPZ
```

## 演示

<p align="center">
<video src="https://github.com/user-attachments/assets/a0f1bfb1-7e06-4672-8f6a-320ab60b0bfe" width="800" controls></video>
</p>

<table>
<tr>
<td align="center" width="50%">
<video src="https://github.com/user-attachments/assets/1d58bac8-173c-499d-b245-65013371d50f" width="400" controls></video>
<br><b>后空翻</b>
</td>
<td align="center" width="50%">
<video src="https://github.com/user-attachments/assets/94e6d12d-afae-4300-8c5c-c244ad208bdb" width="400" controls></video>
<br><b>舞蹈动作</b>
</td>
</tr>
</table>

## 1. 项目介绍

| 步骤 | 模型 / 工具 | 输出 |
|---|---|---|
| 视频（或 prompt 生成视频） | 可选：Google Veo / OpenAI Sora | `.mp4` |
| 人体姿态恢复 | PromptHMR | 每个 track 的 SMPL-X 参数 |
| 动作重定向 | GMR（IK） | 机器人关节轨迹，30 fps |
| 格式转换 | 本仓库 | PartyMimic 原生 NPZ，50 Hz |

链条两端分别运行在 `gmr` 与 `phmr` 两个 conda 环境中，入口脚本会按需自动激活，不需要手动切换。

## 2. 项目结构

```
video2robot/
├── video2robot.sh          # 统一入口：generate / preview / crop / verify
├── video2robot/            # 包：配置、流水线、视频生成、姿态、机器人
│   ├── pose/extractor.py       # PromptHMR 封装
│   ├── robot/retargeter.py     # GMR 封装
│   └── robot/partymimic_motion.py  # PKL -> PartyMimic NPZ、裁剪、校验
├── scripts/                # 命令行脚本（run_pipeline、generate_video、extract_pose、
│                           #  convert_to_robot、visualize、partymimic_player、verify_*）
├── configs/default.yaml    # Veo / 姿态 / 重定向默认配置
├── data/                   # 示例项目（大文件已被 git 忽略）
├── web/                    # FastAPI + viser Web UI
└── third_party/
    ├── PromptHMR/          # 子模块 —— 姿态提取（非商业许可）
    └── GMR/                # 子模块 —— 动作重定向（MIT）
```

## 3. 环境安装

```bash
git clone https://github.com/27daiwu/video2robot.git
cd video2robot
./install.sh
```

一个脚本完成其余步骤：初始化子模块、应用补丁、安装 Conda 环境、只补下缺失的模型权重，最后做一次
环境自检。脚本可重复执行，`git pull` 之后随时再跑一遍即可：

```bash
./install.sh --check                       # 只体检，不改文件；有问题时退出码非 0
./install.sh --model-cache ~/models/data   # 复用已有模型，不会重复下载
./install.sh --skip-models --skip-deps     # 只处理代码与子模块
```

然后转换视频：

```bash
./video2robot.sh /path/to/video.mp4
```

### 3.1 子模块：官方上游 + 补丁

两个子模块都指向**官方上游仓库**，各自锁定一个 commit：

| 子模块 | 上游仓库 | 锁定 commit |
|---|---|---|
| GMR（重定向） | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | `62ecdff` |
| PromptHMR（姿态提取） | [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR) | `b1147ba` |

本流水线依赖的少量改动放在 `patches/`，由 `install.sh` 自动应用（每个子模块一个补丁，清单见
`patches/series`）：

- `patches/0001-GMR-video2robot-customizations.patch`：`smplx_to_g1` 的 IK 权重，以及
  `utils/smpl.py` 中 betas / expression 的批次化加载。
- `patches/0001-PromptHMR-video2robot-customizations.patch`：DROID-SLAM 扩展的编译参数与新版
  torch 的 API 修正，以及 pipeline / 可视化脚本与 Blackwell 安装脚本。

补丁打在子模块工作区而不是提交里。两个子模块都声明了 `ignore = dirty`，因此 `git status` 保持干净，
补丁状态只由 `./install.sh --check` 统一核对：它同时校验「子模块处于锁定 commit」与「补丁已应用」。
重复应用是空操作。

### 3.2 Conda 环境

`install.sh` 使用 `gmr` 与 `phmr` 两个环境；已存在的 `phmr_pt2.6` 或 `phmr` 会被自动选用，也可用
`--gmr-env` / `--phmr-env` 指定（或在运行 `video2robot.sh` 前导出 `PHMR_ENV`）。

想手动搭建：

```bash
# GMR（重定向）
conda create -n gmr python=3.10 -y && conda activate gmr
cd third_party/GMR && pip install -e .

# PromptHMR（姿态提取）—— Blackwell（sm_120）：
conda create -n phmr python=3.11 -y && conda activate phmr
cd third_party/PromptHMR && bash scripts/install_blackwell.sh
# 其它 GPU（Ampere、Hopper 等）：
conda create -n phmr python=3.10 -y && conda activate phmr
cd third_party/PromptHMR && bash scripts/install.sh --pt_version=2.6
```

含机器人资产的完整说明：[GMR README](third_party/GMR/README.md)、
[PromptHMR README](third_party/PromptHMR/README.md)。

### 3.3 模型权重

权重**不纳入 Git**，位于 `third_party/PromptHMR/data/`（11 GB 以上），`install.sh` 只下载缺失的部分。
已有副本时把它指向该 `data/` 目录即可——命中的文件以硬链接复用，不重复下载、不额外占空间：

```bash
./install.sh --model-cache /另一个/PromptHMR/data
```

SMPL-X / SMPL 人体模型需在 MPI 官网注册后下载，无法自动获取：可执行
`cd third_party/PromptHMR && bash scripts/fetch_smplx.sh`，或把 `SMPLX_MODELS_ROOT` 指向含
`SMPLX_NEUTRAL.npz` 的目录，由 `install.sh` 软链到 `third_party/GMR/assets/body_models/smplx`。

### 3.4 API Key（只在 prompt 生成视频时需要）

```bash
cp .env.example .env
echo "GOOGLE_API_KEY=..." >> .env     # Veo
echo "OPENAI_API_KEY=..." >> .env     # Sora
```

始终从已有 MP4 开始时不需要。

### 3.5 路径

`video2robot.sh` 读取以下环境变量：

| 环境变量 | 默认值 | 含义 |
|---|---|---|
| `VIDEO2ROBOT_DATA_ROOT` | `$HOME/motion_datasets/video` | 项目目录所在位置，一个视频一个目录 |
| `PHMR_ENV` | `phmr_pt2.6` | PromptHMR 姿态提取所用的 Conda 环境名 |
| `GMR_ENV` | `gmr` | GMR 重定向所用的 Conda 环境名 |
| `PARTYMIMIC_ROOT` | 与本仓库同级的 `PartyMimic` 目录 | PartyMimic 仓库路径；只有可选的原生加载器校验（`verify`，以及 `generate`/`crop` 之后的检查）会用到它。checkout 在别处时覆盖它；不可用时校验会跳过并给出警告。 |
| `PARTYMIMIC_G1_XML` | PartyMimic 环境内的 30 刚体 G1 MJCF | 覆盖前向运动学使用的 MuJoCo 模型（仅在自动查找失败时需要） |
| `SUPERMIMIC_ROOT` | — | 仅旧版 `--format supermimic` 输出需要，指向一个 SuperMimic checkout；其它流程不用。 |

默认数据根目录与 PartyMimic 的数据集根目录相同，因此这里产出的动作片段可以直接用舞蹈名在 PartyMimic 中使用。

## 4. 快速开始

准备好一个视频文件，在仓库根目录执行一条命令：

```bash
./video2robot.sh input.mp4
```

默认输出：

```
<数据根>/input/partymimic/input/input.npz                       50 Hz 动作片段
<数据根>/input/partymimic/input_padded/input_padded.npz         前后各 1 s 保持的片段
<数据根>/input/robot_motion.pkl                                  GMR 原始输出，不被修改
```

选项：

| 参数 | 作用 |
|---|---|
| `--trim N\|auto\|0` | 剔除开头的跟踪器初始化异常帧；`auto`（默认）用内置检测器（关节 30 rad/s、根旋转 20 rad/s、根平移 6 m/s，最多剔 3 帧），`N` 剔除固定帧数，`0` 关闭 |
| `--no-padded` | 不生成 padded 训练片段 |
| `--no-verify` | 生成后不调用 PartyMimic 原生加载器校验 |
| `--overwrite` | 覆盖已有的 PartyMimic 输出（不会强制重跑已完成的 PromptHMR / GMR 结果） |
| `--format supermimic` | 旧版 SuperMimic 输出（NPZ + 50 Hz CSV）；需要外部 SuperMimic checkout，其路径是 `video2robot.sh` 顶部的常量 |

过程逐步打印；如果 PromptHMR 或 GMR 实际上没有产出有效的 `robot_motion.pkl`，脚本会明确报错退出。

## 5. 高级用法

### 5.1 动作预览

```bash
./video2robot.sh preview input                  # 按项目名
./video2robot.sh preview <名称>.npz             # 按文件
./video2robot.sh preview data/video_001         # 按项目目录
```

MuJoCo 窗口，支持播放/暂停、调速、逐帧、进度条拖动与起止帧显示。需要图形显示（`DISPLAY` / `WAYLAND_DISPLAY`）。

### 5.2 GUI 剪辑

```bash
./video2robot.sh crop input
```

`I` / `O` 设起止帧，`S` 保存。保存时同时写出 `<名称>_crop/` 与 `<名称>_crop_padded/`，在同一帧网格上切片全部逐帧字段并重算速度，不覆盖原始动作，并用 PartyMimic 原生加载器校验结果。

### 5.3 命令行剪辑

```bash
./video2robot.sh crop input --start 100 --end 600          # 按帧，含终点
./video2robot.sh crop input --start-time 8 --end-time 12    # 按秒
```

无需图形界面，适合 SSH 与脚本。目标已存在时，GUI 会自动追加 `_2`、`_3`……

### 5.4 数据校验

```bash
./video2robot.sh verify input
```

用 PartyMimic 的 `MotionLib.from_dir` 读取该片段（以及同名的 padded 片段），报告 PartyMimic 实际会看到的内容 —— 片段数与时长、根高度范围、关节速度峰值、PartyMimic 读取的每个字段是否都是有限值，以及它的训练 goal 查询能否成功。只读操作，不修改 PartyMimic 中的任何文件。

### 5.5 格式转换与单步执行

完整流水线是对各脚本的薄封装，也可以逐步单独运行：

```bash
python scripts/run_pipeline.py --video /path/to/video.mp4        # 视频 -> 机器人动作
python scripts/run_pipeline.py --project data/video_001          # 续跑已有项目
python scripts/run_pipeline.py --action "A person walks forward four steps."
python scripts/run_pipeline.py --action "..." -m sora            # veo | sora | sora-pro

python scripts/generate_video.py --action "..."                  # 只做 prompt -> 视频
python scripts/extract_pose.py   --project data/video_001        # 只做姿态提取
python scripts/convert_to_robot.py --project data/video_001       # 只做重定向
python scripts/visualize.py --project data/video_001 [--pose|--robot]
```

`run_pipeline.py` 还支持 `--robot`、`--robot-track`、`--static-camera`、`--skip-veo/--skip-pose/--skip-robot`、`--force`、`--gmr-env`、`--phmr-env`。用 `VIDEO2ROBOT_DATA_ROOT` 可以把项目放到别的位置。

PartyMimic 转换器也可以直接调用（`video2robot.sh` 内部就是它们）：

```bash
python scripts/partymimic_motion.py convert --input robot_motion.pkl --out-dir <目录> --name <名称> [--trim auto|N|0] [--no-padded] [--no-ground-align]
python scripts/partymimic_motion.py crop    --input <名称>.npz --start 100 --end 600 [--output <路径>]
python scripts/partymimic_motion.py info    --input <名称>.npz
```

### 5.6 Web UI

```bash
uvicorn web.app:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://localhost:8000
```

把 prompt 输入 → 视频生成 → 姿态提取 → 重定向串成一条引导流程，支持视频上传、Veo/Sora 选择、三维可视化（viser）以及视频与三维同步播放。

## 6. 支持机型与输出格式

`--robot` 选择目标机器人，列表来自 GMR：

| 机器人 | ID | 自由度 |
|---|---|---|
| Unitree G1 | `unitree_g1` | 29 |
| Unitree G1（带手） | `unitree_g1_with_hands` | 29 + 手 |
| Unitree H1 | `unitree_h1` | 19 |
| Unitree H1-2 | `unitree_h1_2` | 27 |
| Booster T1 | `booster_t1` | 23 |
| Booster T1 29 自由度 | `booster_t1_29dof` | 29 |
| Booster K1 | `booster_k1` | — |
| Stanford Toddy | `stanford_toddy` | — |
| Fourier N1 | `fourier_n1` | — |
| EngineAI PM01 | `engineai_pm01` | — |
| Kuavo S45 | `kuavo_s45` | — |
| HighTorque HI | `hightorque_hi` | — |
| Galaxea R1 Pro | `galaxea_r1pro` | — |

目前只有 **Unitree G1（29 自由度）** 有经过验证的 PartyMimic 端到端链路；其它机型只产出 `robot_motion.pkl`。

**`robot_motion.pkl`** —— GMR 原始输出，一个字典：

```python
{
    "fps": 30.0,
    "robot_type": "unitree_g1",
    "num_frames": 240,
    "root_pos": np.ndarray,    # (N, 3)
    "root_rot": np.ndarray,    # (N, 4)，四元数 xyzw
    "dof_pos": np.ndarray,     # (N, DOF)
}
```

**PartyMimic 原生 NPZ** —— PartyMimic 的 `MotionLib` 读取的格式，50 Hz，float32，pelvis 为第 0 刚体：

```python
{
    "fps": np.array([50.0]),
    "joint_names": np.ndarray,   # (J,) 机器人关节顺序（G1 为 SDK 顺序）
    "body_names": np.ndarray,    # (B,) 刚体名，index 0 = pelvis
    "joint_pos":       (T, J),
    "joint_vel":       (T, J),
    "body_pos_w":      (T, B, 3),
    "body_quat_w":     (T, B, 4),   # wxyz
    "body_lin_vel_w":  (T, B, 3),
    "body_ang_vel_w":  (T, B, 3),
}
```

padded 片段是同一动作在首尾各保持 50 帧（1 s）、保持段速度置零、中段逐位相同的结果 —— 也就是 PartyMimic 训练器期望的布局。

## 7. 与 PartyMimic 对接

原生格式的意义在于：另一端不需要再做任何转换。

```bash
# 1) 视频 -> 动作（本仓库）
./video2robot.sh input.mp4

# 2) 训练、验证、打包（PartyMimic 仓库）
cd ../PartyMimic
./partymimic.sh run input            # 舞蹈名 = 项目目录名
```

PartyMimic 的数据集根目录默认也是 `$HOME/motion_datasets/video`，所以不需要移动任何文件。若两个根目录分开，把项目目录链接进去：

```bash
ln -s <VIDEO2ROBOT_DATA_ROOT>/input ~/motion_datasets/video/mydance    # 目录名 = 舞蹈名
```

同时存在裁剪版与原始版时，PartyMimic 会优先使用裁剪版（`--use raw` 可强制原始版）；你的 padded 片段如果与原始片段一致就直接复用；非 50 Hz 文件一律拒绝。想把某一小段单独训成一个模型，就在这里裁剪，然后用独立名字训练：

```bash
./video2robot.sh crop input --start-time 8 --end-time 12
cd ../PartyMimic && ./partymimic.sh run input --use crop --name input_intro
```

完整流水线、打包、部署与排错见 [PartyMimic README](https://github.com/27daiwu/PartyMimic)。

## 8. 致谢

没有这些被封装的工作，本项目不会存在：

- **[AIM-Intelligence/video2robot](https://github.com/AIM-Intelligence/video2robot)** —— 本仓库 fork 的上游项目：PromptHMR / GMR 流水线、配置、Web UI 与命令行结构都来自他们。
- **[PromptHMR](https://github.com/yufu-wang/PromptHMR)**（Meshcapade）—— 从视频恢复三维人体网格，以子模块形式引入。
- **[GMR](https://github.com/YanjieZe/GMR)**（Yanjie Ze 等）—— 通用动作重定向框架，机器人资产与 IK 配置来自其中。
- **[PartyMimic](https://github.com/27daiwu/PartyMimic)** —— 原生动作格式、校验所用的加载器，以及下游的训练与部署工具链。
- MuJoCo 用于播放器与运动学转换；SMPL-X 人体模型由原作者按其条款提供。

## 9. 许可证

| 范围 | 条款 |
|---|---|
| `video2robot` 核心代码（含 PartyMimic 对接部分） | MIT —— 见 [LICENSE](LICENSE) |
| [GMR](third_party/GMR/LICENSE) | MIT |
| [PromptHMR](third_party/PromptHMR/LICENSE) | **Non-Commercial Scientific Research Use Only**（仅限非商业科研用途） |
| SMPL-X 人体模型 | 原作者自有许可；本仓库不分发 |

> 端到端使用本仓库就意味着使用 PromptHMR，因此整条链路都受 PromptHMR 的**仅限非商业科研用途**限制，尽管核心代码是 MIT。商业使用需向 PromptHMR 作者（以及 SMPL-X 权利方）取得授权。
