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
├── assets/g1/              # install.sh 获取的 G1 MuJoCo 模型（固定 mjlab v1.6.0；Git 只跟踪 manifest.txt）
├── configs/default.yaml    # Veo / 姿态 / 重定向默认配置
├── data/                   # 示例项目（大文件已被 git 忽略）
├── web/                    # FastAPI + viser Web UI
└── third_party/
    ├── PromptHMR/          # 子模块 —— 姿态提取（非商业许可）
    └── GMR/                # 子模块 —— 动作重定向（MIT）
```

## 3. 环境安装

本工程已在**两个不同系统、相同配置**下跑通：原生 Ubuntu 22.04 与 WSL Ubuntu 22.04
（RTX 4090、Python 3.11、PyTorch 2.4.0+cu121、Conda 环境 `phmr`）。两套环境的部署教程完全相同，
按下面这一条路径安装即可。

RTX 4090 **不要**使用 PromptHMR 的 `scripts/install_blackwell.sh`（它只面向 sm_120 / RTX 50 系）。

> 机器上已经有可用的 `phmr` 环境时不必重装：`install.sh` 会直接复用它，
> 不重装、不降级 torch，也不改驱动 / CUDA / 模型权重。

```bash
git clone https://github.com/27daiwu/video2robot.git && cd video2robot
./install.sh --skip-deps --skip-models        # 只做子模块 + 补丁（可重复执行）

# 1) GMR（重定向）
conda create -n gmr python=3.10 -y && conda activate gmr
pip install -e third_party/GMR

# 2) PromptHMR（姿态提取）：Python 3.11 + PyTorch 2.4.0+cu121 + 预编译扩展
cd third_party/PromptHMR
bash scripts/install.sh --pt_version=2.4 --world-video=true
conda rename -n phmr_pt2.4 phmr               # 统一环境名为 phmr
cd -

# 3) 模型权重（见 3.3；已从旧机器复制 data/ 时可跳过）
cd third_party/PromptHMR
bash scripts/fetch_smplx.sh                   # SMPL-X / SMPL，需官网注册账号
bash scripts/fetch_data.sh                    # PromptHMR 权重（Google Drive）
cd -

# 4) 自检 + 运行
./install.sh --check
./video2robot.sh /path/to/video.mp4
```

第一步带 `--skip-deps --skip-models`，只处理代码与子模块，此时提示「环境 / 模型缺失」属正常；
按 1–3 步做完后再跑第 4 步自检即为通过。

不想手动建环境时直接 `./install.sh`：默认 `--pt-version 2.4`（Python 3.11 + torch 2.4.0+cu121），
只补缺失的权重和固定版本的 G1 MuJoCo 模型（下载到 `assets/g1/`），结束时做一次自检 —— 其中包含
G1 模型的加载校验，模型缺失或损坏会在安装阶段就报出来，而不是等到视频推理结束后才发现。脚本可重复
执行，`git pull` 之后随时再跑一遍。

```bash
./install.sh --check                       # 只体检，不改文件；有问题时退出码非 0
./install.sh --model-cache ~/models/data   # 复用已有模型，不会重复下载
./install.sh --skip-models --skip-deps     # 只处理代码与子模块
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

两个环境，名字全仓库统一：`gmr`（Python 3.10）与 `phmr`（姿态提取）。`video2robot.sh`、
`scripts/run_pipeline.py`、`web/tasks.py` 默认都用 `phmr`；需要别的名字时用 `--phmr-env` /
`--gmr-env`，或运行前 `export PHMR_ENV=...`。

- **复用优先，绝不降级**：`install.sh` 不会动已有的环境。`phmr` 存在且能导入
  `torch / prompt_hmr / torch_scatter / xformers / droid_backends_intr` 时直接复用，并在自检里打印
  实际的 python / torch / CUDA 版本；`phmr` 不存在但 `phmr_pt2.4` / `phmr_pt2.6` 已装好时同样复用它，
  并提示 `conda rename` 统一名字（`video2robot.sh` 在未显式指定 `PHMR_ENV` 时也做同样的回退）。
  **不会为了对齐 `--pt-version` 而降级或重装 PyTorch**；依赖不全时只补缺失的包，torch 始终不动；
  只有完全没有可用环境时才新建。
- **优先用预编译扩展**：`data/wheels/` 里的 `lietorch` / `droid_backends_intr` / `detectron2` /
  `sam2`（cp311）由 `--world-video=true` 或手动 `pip install` 装入。因此**不需要编译 lietorch、
  不需要升级系统 CUDA Toolkit、也不需要更换显卡驱动**——机器上没有 `nvcc` 也能跑；WSL 下驱动来自
  Windows 宿主，`nvidia-smi` 正常即可。
- 其它 GPU：只有 RTX 50 系（sm_120）才用 `scripts/install_blackwell.sh`；`--pt_version=2.6`
  对应 Python 3.12 + torch 2.6.0+cu126 与 cp312 轮子。
- **兼容性**：已在原生 Ubuntu 22.04 与 WSL Ubuntu 22.04 两套系统上以**相同配置**（Python 3.11 +
  torch 2.4.0+cu121 + cp311 预编译扩展）跑通，部署步骤完全相同。依赖侧同样已核对：cu121 索引提供
  torch 2.4.0 / torchvision 0.19.0 / torchaudio 2.4.0 / xformers 0.0.27.post2 的 cp311 轮子，
  `data.pyg.org` 提供 torch_scatter 2.1.2+pt24cu121，仓库内 cp311 预编译扩展齐备；本仓库补丁不改动
  torch 相关 API，`requirements.txt` 也没有钉 torch——若它把 torch 升走了，按第 10 节装回
  2.4.0+cu121。

含机器人资产的完整说明：[GMR README](third_party/GMR/README.md)、
[PromptHMR README](third_party/PromptHMR/README.md)。

### 3.3 模型权重

权重**不纳入 Git**，全部位于 `third_party/PromptHMR/data/`（约 11 GB）。三种获取方式：

1. **从已部署的机器复制**（最省事，权重与 `data/wheels/` 预编译轮子一起复用）：

   ```bash
   rsync -a --info=progress2 用户@旧机器:/path/video2robot/third_party/PromptHMR/data/ third_party/PromptHMR/data/
   cp -a /mnt/备份/PromptHMR/data/. third_party/PromptHMR/data/      # 本机 / 移动硬盘
   ./install.sh --model-cache /mnt/备份/PromptHMR/data               # 或让 install.sh 硬链接复用
   ```

2. **脚本下载**（在 `third_party/PromptHMR` 下执行）：

   ```bash
   bash scripts/fetch_smplx.sh    # SMPL-X / SMPL 人体模型
   bash scripts/fetch_data.sh     # PromptHMR 权重（Google Drive + SAM）
   ```

   `fetch_smplx.sh` 需要先在 <https://smpl-x.is.tue.mpg.de> 与 <https://smpl.is.tue.mpg.de>
   注册并通过邮件确认，脚本会交互式询问用户名 / 密码，末尾再用 gdown 补 `smplx2smpl.pkl` 等文件。
   Google Drive 下载失败见第 10 节。

3. **只补缺失项**：`./install.sh` 会逐个核对，只下载缺的权重。

复制来的 `data/body_models/smplx/SMPLX_NEUTRAL.npz` 若是断链（软链指向旧机器路径），重跑
`fetch_smplx.sh`，或把 `SMPLX_MODELS_ROOT` 指向含该文件的目录，由 `install.sh` 重建
`third_party/GMR/assets/body_models/smplx` 软链。

必要文件清单（相对 `third_party/PromptHMR/`，`./install.sh --check` 逐项核对）：

| 路径 | 说明 |
|---|---|
| `data/pretrain/phmr/checkpoint.ckpt`、`config.yaml` | PromptHMR 主权重 |
| `data/pretrain/phmr_vid/prhmr_release_002.ckpt`、`.yaml` | 视频头 |
| `data/pretrain/camcalib_sa_biased_l2.ckpt` | 相机标定，缺失会在推理时报错 |
| `data/pretrain/droidcalib.pth` | DROID-SLAM |
| `data/pretrain/vitpose-h-coco_25.pth` | ViTPose 2D 关键点 |
| `data/pretrain/sam_vit_h_4b8939.pth` | SAM |
| `data/pretrain/sam2_ckpts/sam2_hiera_tiny.pt`、`keypoint_rcnn_5ad38f.pkl` | SAM2 跟踪 / 检测 |
| `data/body_models/smplx/SMPLX_NEUTRAL.npz` | SMPL-X（需注册；GMR 也用它） |
| `data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz` | SMPL-X 精简版 |
| `data/body_models/smpl/SMPL_NEUTRAL.pkl` | SMPL（需注册） |
| `data/body_models/smplx2smpl.pkl`、`smplx2smpl_joints.npy`、`J_regressor_h36m.npy`、`smpl_mean_params.npz` | 转换辅助文件 |
| `data/wheels/*cp311*.whl` | 预编译扩展：lietorch / droid_backends_intr / detectron2 / sam2 |

GMR 侧还需要 `third_party/GMR/assets/body_models/smplx/SMPLX_NEUTRAL.npz`，`install.sh` 会自动软链到上面的目录。

PKL → NPZ 转换与播放器使用的 G1 MuJoCo 模型由 `install.sh` **纳入本工程**，不再依赖其它 checkout：
`assets/g1/g1.xml` 及其引用的 35 个 STL 网格，固定到 **mjlab v1.6.0**（即 PartyMimic 的 `g1mj` 训练
所用模型的同一份文件，29 自由度关节名称、顺序与运动学结构一致）。只下载 `assets/g1/manifest.txt`
列出的文件，逐个校验 SHA-256，并在安装时用 `scripts/check_g1_model.py` 加载校验。模型文件不纳入 Git。
转换不再要求存在 PartyMimic 仓库或其虚拟环境；仅当该环境存在时才额外调用其原生加载器校验生成的 NPZ。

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
| `PHMR_ENV` | `phmr` | PromptHMR 姿态提取所用的 Conda 环境名 |
| `GMR_ENV` | `gmr` | GMR 重定向所用的 Conda 环境名 |
| `PARTYMIMIC_ROOT` | 与本仓库同级的 `PartyMimic` 目录 | PartyMimic 仓库路径；只有可选的原生加载器校验（`verify`，以及 `generate`/`crop` 之后的检查）会用到它。checkout 在别处时覆盖它；不可用时校验会跳过并给出警告。 |
| `PARTYMIMIC_G1_XML` | `assets/g1/g1.xml`（由 `install.sh` 获取，固定 mjlab v1.6.0） | 可选覆盖前向运动学使用的 MuJoCo 模型；不设置即使用工程自带模型 |
| `SUPERMIMIC_ROOT` | — | 仅旧版 `--format supermimic` 输出需要，指向一个 SuperMimic checkout；其它流程不用。 |

默认数据根目录与 PartyMimic 的数据集根目录相同，因此这里产出的动作片段可以直接用舞蹈名在 PartyMimic 中使用。

### 3.6 最简验证

```bash
./install.sh --check     # 子模块、补丁、两个 Conda 环境、全部模型权重一次性核对
```

只想确认 PromptHMR 环境与 GPU 可用时：

```bash
cd third_party/PromptHMR && conda run -n phmr python -c \
  "import torch, torch_scatter, xformers, lietorch, droid_backends_intr, prompt_hmr; \
   print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

输出形如 `2.4.0+cu121 12.1 True` 即表示环境就绪（原生 Ubuntu 与 WSL 两套系统都一样）。
机器上原本就装有别的 torch 版本时，`install.sh` 会复用该环境并在自检里打印实际版本，同样可用。
报错时见第 10 节。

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

## 10. 常见故障

安装与运行中最常遇到的问题，按报错信息查表；`./install.sh --check` 会先告诉你缺什么。

| 现象 / 报错 | 原因 | 处理 |
|---|---|---|
| `ImportError: libcudnn*.so.*: cannot open shared object file` | cuDNN 缺失：torch 轮子自带的 `nvidia-cudnn-cu12` 没装全，或 `LD_LIBRARY_PATH` 指向没有 cuDNN 的系统 CUDA 目录 | 先 `unset LD_LIBRARY_PATH`（或去掉 `/usr/local/cuda*/lib64`）重试；仍报错则 `pip install nvidia-cudnn-cu12`，或按 cu121 索引重装 torch 把依赖拉齐 |
| `ImportError: libcusparseLt.so.0: cannot open shared object file` | cuSPARSELt 缺失（torch 2.4.0+cu121 的依赖，安装时被跳过） | `pip install nvidia-cusparselt-cu12`（不要用 apt 的系统包）；或重装 torch 把依赖拉齐 |
| `The detected CUDA version (x.y) mismatches the version that was used to compile PyTorch (z.w)` | 用系统 `nvcc` 编译扩展时，CUDA 版本与 torch 不一致 | 不要编译，直接装预编译轮子：`pip install third_party/PromptHMR/data/wheels/*cp311*.whl`。本流程不需要升级系统 CUDA Toolkit，也不需要换显卡驱动 |
| `EnvironmentNameNotFound: Could not find conda environment: phmr` | 环境名不统一：上游脚本建的是 `phmr_pt2.4` | `conda env list` 确认后 `conda rename -n phmr_pt2.4 phmr`；或临时 `PHMR_ENV=phmr_pt2.4 ./video2robot.sh …`（未显式指定时，`install.sh` 与 `video2robot.sh` 会自动复用已存在的 `phmr_pt*`） |
| `conda: command not found` | 非交互 shell 没有加载 conda | `source ~/miniconda3/etc/profile.d/conda.sh`（或 `conda init bash`）后重试 |
| `FileNotFoundError: data/pretrain/…` 或 `SMPLX_NEUTRAL.npz` 缺失 | 权重没下全，或复制来的软链指向旧机器路径 | `./install.sh --check` 列出缺哪个；用 `fetch_data.sh` / `fetch_smplx.sh` 补齐，或从已部署机器复制 `data/`，或 `./install.sh --model-cache <data 目录>` |
| gdown 报「无法取得公开链接 / 配额超限」，或下到的是 HTML 页面 | Google Drive 限流 | `pip install -U gdown` 后重跑 `fetch_data.sh`；或浏览器下载后放到对应路径；或从已部署机器复制 `data/`。`install.sh` 会识别并删除 HTML 坏文件 |
| 「缺少 GPU 扩展 droid_backends_intr」 | 预编译轮子没装上 | `pip install third_party/PromptHMR/data/wheels/droid_backends_intr-0.3-*cp311*.whl`（lietorch / detectron2 / sam2 同理），无需 nvcc |
| 装完 `requirements.txt` 后 torch 版本不是 2.4.0+cu121 | 某个依赖把 torch 升 / 降了 | 装回：`pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121`，再 `pip install -U xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121 --no-deps` |
| 已有 `phmr` 的 torch 与教程版本不同（例如更高版本） | 机器上原本装过别的版本 | 不用处理：`install.sh` 按兼容复用，不降级、不重装。需要严格按教程版本复现时另建环境（`--phmr-env 新名字`） |
### WSL 下 Tkinter 播放器中文乱码 / 方块

MuJoCo 播放器或剪辑器的中文显示成 `□□□` 或乱码时，请分别核对下面 **三项**。缺字体和 locale 不是
UTF-8 是两个不同的问题：只安装中文字体，不能修复 Tcl 编码导致的乱码。

1. **Tcl/Tk 存在，且系统编码是 UTF-8。** Tk 控件通过 Tcl 接收文本，它的编码独立于 Python 的标准输出
   编码。用播放器实际使用的解释器检查：

   ```bash
   conda run -n gmr python -c 'import tkinter; print(tkinter.Tcl().eval("encoding system"))'
   ```

   输出必须是 `utf-8`。如果输出 `iso8859-1` 等旧编码，说明当前 shell 的 locale 不是 UTF-8 —— 即使
   已经安装中文字体，Tk 仍会显示乱码。先修正 locale，然后**重开终端**让播放器继承新的环境变量：

   ```bash
   locale -a | grep -iE 'zh_CN\.utf-?8|en_US\.utf-?8'
   sudo locale-gen zh_CN.UTF-8
   echo 'export LANG=zh_CN.UTF-8' >> ~/.bashrc
   echo 'export LC_ALL=zh_CN.UTF-8' >> ~/.bashrc
   ```

   （用 `en_US.UTF-8` 也可以，关键是 UTF-8。）`./install.sh --check` 会在当前 locale 非 UTF-8 时报告问题。

2. **已安装中文字体。** 如果文字顺序正常、只是中文变成空方块，说明编码没有问题，是字体缺失：

   ```bash
   fc-list :lang=zh | head
   sudo apt-get install -y fonts-noto-cjk fontconfig && fc-cache -f
   ```

3. **GMR 环境里有 Tcl/Tk 绑定。** 出现 `ModuleNotFoundError: No module named '_tkinter'` 说明该 Python
   环境缺少 Tk：

   ```bash
   conda install -y --no-update-deps -n gmr tk
   ```

`./install.sh` 会检查这三项：报告当前 locale；在 `gmr` 环境缺少 Tk 时尝试安装 `tk`；当前用户可非交互
提权时用 `apt-get` 自动安装 `fontconfig` 与 `fonts-noto-cjk`。它无法修改已经打开的 shell 的 locale；
若自检提示 locale 非 UTF-8，请按上面的命令设置并重开终端。
