<div align="right">

**English** | [中文](README_CN.md)

</div>

# video2robot

**Turn a monocular human video into robot motion — and into a ready-to-train [PartyMimic](https://github.com/27daiwu/PartyMimic) motion clip.**

This repository is an engineering wrapper around two excellent open-source projects: [PromptHMR](https://github.com/yufu-wang/PromptHMR) recovers 3D human pose from video, and [GMR](https://github.com/YanjieZe/GMR) retargets it onto a robot. On top of them this repo adds one shell entry point that turns an MP4 into a PartyMimic-native 50 Hz motion clip, an interactive MuJoCo player/cropper, and a validator that loads the result with PartyMimic's own motion loader. It is a fork of [AIM-Intelligence/video2robot](https://github.com/AIM-Intelligence/video2robot); the PartyMimic integration, the player and the cropper are ours.

```
Video ──▶ PromptHMR ──▶ SMPL-X ──▶ GMR ──▶ robot motion ──▶ PartyMimic NPZ
```

## Demo

<p align="center">
<video src="https://github.com/user-attachments/assets/a0f1bfb1-7e06-4672-8f6a-320ab60b0bfe" width="800" controls></video>
</p>

<table>
<tr>
<td align="center" width="50%">
<video src="https://github.com/user-attachments/assets/1d58bac8-173c-499d-b245-65013371d50f" width="400" controls></video>
<br><b>Backflip</b>
</td>
<td align="center" width="50%">
<video src="https://github.com/user-attachments/assets/94e6d12d-afae-4300-8c5c-c244ad208bdb" width="400" controls></video>
<br><b>Dance motion</b>
</td>
</tr>
</table>

## 1. Introduction

| Step | Model / tool | Output |
|---|---|---|
| Video (or prompt → video) | optional: Google Veo / OpenAI Sora | `.mp4` |
| Human pose recovery | PromptHMR | SMPL-X parameters per track |
| Motion retargeting | GMR (IK) | robot joint trajectory, 30 fps |
| Format conversion | this repo | PartyMimic-native NPZ, 50 Hz |

Both halves of the chain are separate conda environments (`gmr`, `phmr`) and the entry script activates whichever it needs, so you never switch manually.

## 2. Project structure

```
video2robot/
├── video2robot.sh          # the entry point: generate / preview / crop / verify
├── video2robot/            # package: config, pipeline, video generation, pose, robot
│   ├── pose/extractor.py       # PromptHMR wrapper
│   ├── robot/retargeter.py     # GMR wrapper
│   └── robot/partymimic_motion.py  # PKL -> PartyMimic NPZ, crop, validation
├── scripts/                # CLI scripts (run_pipeline, generate_video, extract_pose,
│                           #  convert_to_robot, visualize, partymimic_player, verify_*)
├── assets/g1/              # G1 MuJoCo model fetched by install.sh (pinned mjlab v1.6.0; only manifest.txt in Git)
├── configs/default.yaml    # Veo / pose / retargeting defaults
├── data/                   # example projects (large artifacts are git-ignored)
├── web/                    # FastAPI + viser Web UI
└── third_party/
    ├── PromptHMR/          # submodule — pose extraction (non-commercial license)
    └── GMR/                # submodule — motion retargeting (MIT)
```

## 3. Installation

The project runs on **two different systems with the same configuration**: native Ubuntu 22.04 and
WSL Ubuntu 22.04 (RTX 4090, Python 3.11, PyTorch 2.4.0+cu121, conda environment `phmr`). The
deployment steps are identical for both — follow the single path below.

Do **not** use PromptHMR's `scripts/install_blackwell.sh` on a 4090 — it targets sm_120 (RTX 50 series) only.

> If the machine already has a usable `phmr` environment, there is nothing to reinstall:
> `install.sh` reuses it as is — no reinstall, no torch downgrade, no driver / CUDA / weight changes.

```bash
git clone https://github.com/27daiwu/video2robot.git && cd video2robot
./install.sh --skip-deps --skip-models        # submodules + patches only (idempotent)

# 1) GMR (retargeting)
conda create -n gmr python=3.10 -y && conda activate gmr
pip install -e third_party/GMR

# 2) PromptHMR (pose extraction): Python 3.11 + PyTorch 2.4.0+cu121 + prebuilt extensions
cd third_party/PromptHMR
bash scripts/install.sh --pt_version=2.4 --world-video=true
conda rename -n phmr_pt2.4 phmr               # unify the environment name to phmr
cd -

# 3) Model weights (see 3.3; skip if you copied data/ from another machine)
cd third_party/PromptHMR
bash scripts/fetch_smplx.sh                   # SMPL-X / SMPL, registration required
bash scripts/fetch_data.sh                    # PromptHMR weights (Google Drive)
cd -

# 4) Self-check + run
./install.sh --check
./video2robot.sh /path/to/video.mp4
```

The first line runs with `--skip-deps --skip-models`, so it only touches code and submodules —
"environment / weights missing" reports are expected at that point; the self-check in step 4 passes
once steps 1–3 are done.

If you would rather not build the environments by hand, just run `./install.sh`: it defaults to
`--pt-version 2.4` (Python 3.11 + torch 2.4.0+cu121), downloads only the missing weights and the pinned
G1 MuJoCo model (into `assets/g1/`), and runs a self-check at the end — including a load test of the
G1 model, so a missing model is reported at install time rather than after video inference. The script
is idempotent, so re-run it after any `git pull`.

```bash
./install.sh --check                       # report only, never touches files; non-zero exit on problems
./install.sh --model-cache ~/models/data   # reuse weights you already have, no re-download
./install.sh --skip-models --skip-deps     # code and submodules only
```

### 3.1 Submodules: official upstream + patches

Both submodules point at the **official upstream repositories**, each pinned to one commit:

| Submodule | Upstream | Pinned commit |
|---|---|---|
| GMR (retargeting) | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | `62ecdff` |
| PromptHMR (pose) | [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR) | `b1147ba` |

The few local changes this pipeline depends on are kept in `patches/` and applied by `install.sh`
(one patch per submodule, listed in `patches/series`):

- `patches/0001-GMR-video2robot-customizations.patch` — the `smplx_to_g1` IK weights and
  `utils/smpl.py` batched betas/expression loading.
- `patches/0001-PromptHMR-video2robot-customizations.patch` — DROID-SLAM extension build flags and
  newer-torch API fixes, plus the pipeline/visualisation scripts and the Blackwell installer.

Patches are applied to the working tree instead of being committed. Both submodules are declared
with `ignore = dirty`, so `git status` stays clean and the patch state lives in one place:
`./install.sh --check` verifies that each submodule sits on its pinned commit *and* that its patch
is applied. Applying a patch twice is a no-op.

### 3.2 Conda environments

Two environments with names used consistently everywhere: `gmr` (Python 3.10) and `phmr` (pose
extraction). `video2robot.sh`, `scripts/run_pipeline.py` and `web/tasks.py` all default to `phmr`;
override with `--phmr-env` / `--gmr-env`, or `export PHMR_ENV=...` before running.

- **Reuse first, never downgrade**: `install.sh` leaves existing environments alone. If `phmr` exists
  and can import `torch / prompt_hmr / torch_scatter / xformers / droid_backends_intr`, it is reused
  as is and the self-check prints the actual python / torch / CUDA versions; if `phmr` is missing but
  `phmr_pt2.4` / `phmr_pt2.6` is already installed, that one is reused too, with a hint to
  `conda rename` it (`video2robot.sh` falls back the same way when `PHMR_ENV` is not set explicitly).
  **PyTorch is never downgraded or reinstalled to match `--pt-version`**; when dependencies are
  incomplete only the missing packages are added and torch stays untouched. A new environment is
  created only when no usable one exists.
- **Prebuilt extensions first**: `lietorch`, `droid_backends_intr`, `detectron2` and `sam2` (cp311)
  from `data/wheels/` are installed by `--world-video=true` or by a plain `pip install`. You therefore
  **do not need to compile lietorch, upgrade the system CUDA Toolkit, or change the graphics driver** —
  the machine works even without `nvcc`, and under WSL the driver comes from the Windows host, so
  `nvidia-smi` working is enough.
- Other GPUs: only RTX 50 series (sm_120) needs `scripts/install_blackwell.sh`; `--pt_version=2.6`
  means Python 3.12 + torch 2.6.0+cu126 with the cp312 wheels.
- **Compatibility**: verified on two systems — native Ubuntu 22.04 and WSL Ubuntu 22.04 — with the
  **same configuration** (Python 3.11 + torch 2.4.0+cu121 + the cp311 prebuilt extensions), and the
  deployment steps are identical for both. The dependency side is checked as well: the cu121 index
  carries the cp311 wheels of torch 2.4.0 / torchvision 0.19.0 / torchaudio 2.4.0 /
  xformers 0.0.27.post2, `data.pyg.org` carries torch_scatter 2.1.2+pt24cu121, and the cp311 prebuilt
  extensions are present in the repository. This repository's patches touch no torch-version-dependent
  API and `requirements.txt` does not pin torch — if it moves torch away from 2.4.0+cu121, restore it
  per section 10.

Full details, including robot assets: [GMR README](third_party/GMR/README.md) and
[PromptHMR README](third_party/PromptHMR/README.md).

### 3.3 Model weights

Weights are **not** tracked by git and all live under `third_party/PromptHMR/data/` (~11 GB).
Three ways to get them:

1. **Copy from a machine that already works** (fastest; the weights *and* the prebuilt wheels in
   `data/wheels/` come along):

   ```bash
   rsync -a --info=progress2 user@old-host:/path/video2robot/third_party/PromptHMR/data/ third_party/PromptHMR/data/
   cp -a /mnt/backup/PromptHMR/data/. third_party/PromptHMR/data/      # local disk / USB drive
   ./install.sh --model-cache /mnt/backup/PromptHMR/data               # or hard-link them in
   ```

2. **Fetch scripts** (run inside `third_party/PromptHMR`):

   ```bash
   bash scripts/fetch_smplx.sh    # SMPL-X / SMPL body models
   bash scripts/fetch_data.sh     # PromptHMR weights (Google Drive + SAM)
   ```

   `fetch_smplx.sh` requires an account at <https://smpl-x.is.tue.mpg.de> and
   <https://smpl.is.tue.mpg.de> (confirmed by e-mail); it asks for the username / password
   interactively and then pulls supplementary files such as `smplx2smpl.pkl` with gdown.
   See section 10 if Google Drive downloads fail.

3. **Top up what is missing**: `./install.sh` checks every file and downloads only the absent ones.

If a copied `data/body_models/smplx/SMPLX_NEUTRAL.npz` is a broken symlink (pointing at the old
machine), re-run `fetch_smplx.sh`, or point `SMPLX_MODELS_ROOT` at a directory that contains the
file and let `install.sh` rebuild the `third_party/GMR/assets/body_models/smplx` symlink.

Required files (relative to `third_party/PromptHMR/`; `./install.sh --check` verifies each one):

| Path | What it is |
|---|---|
| `data/pretrain/phmr/checkpoint.ckpt`, `config.yaml` | PromptHMR main weights |
| `data/pretrain/phmr_vid/prhmr_release_002.ckpt`, `.yaml` | video head |
| `data/pretrain/camcalib_sa_biased_l2.ckpt` | camera calibration; inference fails without it |
| `data/pretrain/droidcalib.pth` | DROID-SLAM |
| `data/pretrain/vitpose-h-coco_25.pth` | ViTPose 2D keypoints |
| `data/pretrain/sam_vit_h_4b8939.pth` | SAM |
| `data/pretrain/sam2_ckpts/sam2_hiera_tiny.pt`, `keypoint_rcnn_5ad38f.pkl` | SAM2 tracking / detection |
| `data/body_models/smplx/SMPLX_NEUTRAL.npz` | SMPL-X (registration required; GMR uses it too) |
| `data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz` | slim SMPL-X |
| `data/body_models/smpl/SMPL_NEUTRAL.pkl` | SMPL (registration required) |
| `data/body_models/smplx2smpl.pkl`, `smplx2smpl_joints.npy`, `J_regressor_h36m.npy`, `smpl_mean_params.npz` | conversion helpers |
| `data/wheels/*cp311*.whl` | prebuilt extensions: lietorch / droid_backends_intr / detectron2 / sam2 |

GMR additionally needs `third_party/GMR/assets/body_models/smplx/SMPLX_NEUTRAL.npz`; `install.sh`
symlinks it to the directory above.

The G1 MuJoCo model used by the PKL → NPZ conversion and the player is **bundled by `install.sh`**, not
borrowed from another checkout: `assets/g1/g1.xml` plus the 35 STL meshes it references, pinned to
**mjlab v1.6.0** (the exact model PartyMimic's `g1mj` robot trains with — same 29 DoF joint names/order
and kinematics). Only files listed in `assets/g1/manifest.txt` are downloaded, each is checked against
its SHA-256, and `scripts/check_g1_model.py` loads the model during installation. These model files are
not tracked in Git. No PartyMimic checkout or virtual environment is required for conversion; the
generated NPZ is validated with PartyMimic's native loader only when its environment happens to exist.

### 3.4 API keys (only for prompt → video)

```bash
cp .env.example .env
echo "GOOGLE_API_KEY=..." >> .env     # Veo
echo "OPENAI_API_KEY=..." >> .env     # Sora
```

Not needed if you always start from an existing MP4.

### 3.5 Paths

`video2robot.sh` reads these environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `VIDEO2ROBOT_DATA_ROOT` | `$HOME/motion_datasets/video` | where project directories live, one per video |
| `PHMR_ENV` | `phmr` | conda environment for PromptHMR pose extraction |
| `GMR_ENV` | `gmr` | conda environment for GMR retargeting |
| `PARTYMIMIC_ROOT` | the `PartyMimic` directory next to this repository | path to a PartyMimic checkout; only the optional native-loader validation (`verify`, and the check after `generate`/`crop`) uses it. Override it if your checkout lives elsewhere; validation is skipped with a warning if it is not runnable. |
| `PARTYMIMIC_G1_XML` | `assets/g1/g1.xml` (fetched by `install.sh`, pinned to mjlab v1.6.0) | optional override of the MuJoCo model used for forward kinematics; unset to use the project's own copy |
| `SUPERMIMIC_ROOT` | — | only for the legacy `--format supermimic` output: a SuperMimic checkout. Nothing else uses it. |

The default data root is the same directory PartyMimic uses as its dataset root, so a clip produced here is immediately addressable there by dance name.

### 3.6 Minimal verification

```bash
./install.sh --check     # submodules, patches, both conda environments and every weight file
```

To check just the PromptHMR environment and the GPU:

```bash
cd third_party/PromptHMR && conda run -n phmr python -c \
  "import torch, torch_scatter, xformers, lietorch, droid_backends_intr, prompt_hmr; \
   print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Printing something like `2.4.0+cu121 12.1 True` means the environment is ready (the same on native
Ubuntu and on WSL). If the machine already had a different torch version installed, `install.sh`
reuses that environment and prints its actual versions in the self-check — equally usable. On errors,
see section 10.

## 4. Quick start

Make sure a video file exists, then run a single command from the repository root:

```bash
./video2robot.sh input.mp4
```

Output (default):

```
<data root>/input/partymimic/input/input.npz                       50 Hz motion clip
<data root>/input/partymimic/input_padded/input_padded.npz         1 s hold + clip + 1 s hold
<data root>/input/robot_motion.pkl                                 raw GMR output, never modified
```

Options:

| Flag | Effect |
|---|---|
| `--trim N\|auto\|0` | Drop leading tracker-init glitch frames; `auto` (default) runs the built-in detector (30 rad/s joint, 20 rad/s root rotation, 6 m/s root translation, at most 3 frames), `N` drops exactly N frames, `0` disables it |
| `--no-padded` | Do not write the padded training clip |
| `--no-verify` | Do not validate with PartyMimic's native loader afterwards |
| `--overwrite` | Overwrite existing PartyMimic output (never re-runs finished PromptHMR/GMR results) |
| `--format supermimic` | Legacy SuperMimic output (NPZ + 50 Hz CSV); needs an external SuperMimic checkout, whose paths are constants at the top of `video2robot.sh` |

Progress is reported step by step, and the run aborts with a clear message if PromptHMR or GMR did not actually produce a valid `robot_motion.pkl`.

## 5. Advanced usage

### 5.1 Preview the motion

```bash
./video2robot.sh preview input                  # by project name
./video2robot.sh preview <name>.npz             # by file
./video2robot.sh preview data/video_001         # by project directory
```

A MuJoCo window with playback/pause, speed control, frame stepping, a timeline scrubber and start/end frame display. Needs a display (`DISPLAY` / `WAYLAND_DISPLAY`).

### 5.2 Crop — GUI

```bash
./video2robot.sh crop input
```

Press `I` / `O` to set the in/out frames, `S` to save. The save writes both `<name>_crop/` and `<name>_crop_padded/`, slices every per-frame field on the same frame grid, recomputes velocities, never overwrites the original clip, and validates the result with PartyMimic's native loader.

### 5.3 Crop — headless

```bash
./video2robot.sh crop input --start 100 --end 600          # frames, end inclusive
./video2robot.sh crop input --start-time 8 --end-time 12    # seconds
```

No GUI required; useful over SSH and in scripts. If the target already exists, the GUI appends `_2`, `_3`, …

### 5.4 Verify a clip

```bash
./video2robot.sh verify input
```

Loads the clip (and its padded twin, if present) with PartyMimic's `MotionLib.from_dir` and reports what PartyMimic itself would see: clip length and duration, root height range, peak joint speed, whether every field PartyMimic reads is finite, and whether its training goal query succeeds. Read-only: nothing in the PartyMimic checkout is modified.

### 5.5 Format conversion and individual steps

The full pipeline is a thin wrapper over the individual scripts, which you can also run one at a time:

```bash
python scripts/run_pipeline.py --video /path/to/video.mp4        # video -> robot motion
python scripts/run_pipeline.py --project data/video_001          # resume an existing project
python scripts/run_pipeline.py --action "A person walks forward four steps."
python scripts/run_pipeline.py --action "..." -m sora            # veo | sora | sora-pro

python scripts/generate_video.py --action "..."                  # prompt -> video only
python scripts/extract_pose.py   --project data/video_001        # pose only
python scripts/convert_to_robot.py --project data/video_001       # retargeting only
python scripts/visualize.py --project data/video_001 [--pose|--robot]
```

`run_pipeline.py` also takes `--robot`, `--robot-track`, `--static-camera`, `--skip-veo/--skip-pose/--skip-robot`, `--force`, `--gmr-env` and `--phmr-env`. Use `VIDEO2ROBOT_DATA_ROOT` to place projects elsewhere.

The PartyMimic converters can also be driven directly (they are what `video2robot.sh` calls):

```bash
python scripts/partymimic_motion.py convert --input robot_motion.pkl --out-dir <dir> --name <name> [--trim auto|N|0] [--no-padded] [--no-ground-align]
python scripts/partymimic_motion.py crop    --input <name>.npz --start 100 --end 600 [--output <path>]
python scripts/partymimic_motion.py info    --input <name>.npz
```

### 5.6 Web UI

```bash
uvicorn web.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

Prompt input → video generation → pose extraction → retargeting as a single guided flow, with video upload, Veo/Sora selection, 3D visualization (viser) and synchronised video/3D playback.

## 6. Supported robots and output formats

`--robot` selects the target robot; the list is GMR's:

| Robot | ID | DoF |
|---|---|---|
| Unitree G1 | `unitree_g1` | 29 |
| Unitree G1 with hands | `unitree_g1_with_hands` | 29 + hands |
| Unitree H1 | `unitree_h1` | 19 |
| Unitree H1-2 | `unitree_h1_2` | 27 |
| Booster T1 | `booster_t1` | 23 |
| Booster T1 29-DoF | `booster_t1_29dof` | 29 |
| Booster K1 | `booster_k1` | — |
| Stanford Toddy | `stanford_toddy` | — |
| Fourier N1 | `fourier_n1` | — |
| EngineAI PM01 | `engineai_pm01` | — |
| Kuavo S45 | `kuavo_s45` | — |
| HighTorque HI | `hightorque_hi` | — |
| Galaxea R1 Pro | `galaxea_r1pro` | — |

Only **Unitree G1 (29 DoF)** has a verified end-to-end PartyMimic path today; other robots produce `robot_motion.pkl` only.

**`robot_motion.pkl`** — the raw GMR output, one dict:

```python
{
    "fps": 30.0,
    "robot_type": "unitree_g1",
    "num_frames": 240,
    "root_pos": np.ndarray,    # (N, 3)
    "root_rot": np.ndarray,    # (N, 4), quaternion xyzw
    "dof_pos": np.ndarray,     # (N, DOF)
}
```

**PartyMimic native NPZ** — what PartyMimic's `MotionLib` reads, 50 Hz, float32, pelvis as body 0:

```python
{
    "fps": np.array([50.0]),
    "joint_names": np.ndarray,   # (J,) robot joint order (G1: SDK order)
    "body_names": np.ndarray,    # (B,) body names, index 0 = pelvis
    "joint_pos":       (T, J),
    "joint_vel":       (T, J),
    "body_pos_w":      (T, B, 3),
    "body_quat_w":     (T, B, 4),   # wxyz
    "body_lin_vel_w":  (T, B, 3),
    "body_ang_vel_w":  (T, B, 3),
}
```

The padded clip is the same clip with 50 held frames (1 s) at each end, hold velocities zeroed and the interior bit-identical — the layout PartyMimic's trainer expects.

## 7. Integration with PartyMimic

The point of the native format is that the output needs no conversion on the other side.

```bash
# 1) video -> motion (this repo)
./video2robot.sh input.mp4

# 2) train, verify and package (PartyMimic repo)
cd ../PartyMimic
./partymimic.sh run input            # dance name = project directory name
```

PartyMimic's dataset root defaults to the same `$HOME/motion_datasets/video`, so nothing has to be moved. If you keep the two roots apart, link the project directory in:

```bash
ln -s <VIDEO2ROBOT_DATA_ROOT>/input ~/motion_datasets/video/mydance    # directory name = dance name
```

PartyMimic picks the cropped variant over the raw one when both exist (`--use raw` overrides), reuses your padded clip when it is consistent, and refuses anything that is not 50 Hz. To keep a shortened version as its own model, crop here and train it under a distinct name:

```bash
./video2robot.sh crop input --start-time 8 --end-time 12
cd ../PartyMimic && ./partymimic.sh run input --use crop --name input_intro
```

Full pipeline, packaging, deployment and troubleshooting: [PartyMimic README](https://github.com/27daiwu/PartyMimic).

## 8. Acknowledgements

This project would not exist without the work it wraps:

- **[AIM-Intelligence/video2robot](https://github.com/AIM-Intelligence/video2robot)** — the upstream project this repository is forked from: the PromptHMR/GMR pipeline, configuration, Web UI and CLI layout are theirs.
- **[PromptHMR](https://github.com/yufu-wang/PromptHMR)** (Meshcapade) — 3D human mesh recovery from video, used as a submodule.
- **[GMR](https://github.com/YanjieZe/GMR)** (Yanjie Ze et al.) — the general motion retargeting framework (robot assets and IK configs come from it).
- **[PartyMimic](https://github.com/27daiwu/PartyMimic)** — the native motion format, the loader used for validation, and the downstream training/deployment toolchain.
- MuJoCo for the player and the kinematic conversion; SMPL-X body models are provided by their authors under their own terms.

## 9. License

| Scope | Terms |
|---|---|
| Core `video2robot` code (this repository, including the PartyMimic integration) | MIT — see [LICENSE](LICENSE) |
| [GMR](third_party/GMR/LICENSE) | MIT |
| [PromptHMR](third_party/PromptHMR/LICENSE) | **Non-Commercial Scientific Research Use Only** |
| SMPL-X body models | their authors' own license; not distributed here |

> Using this repository end to end means using PromptHMR, so the **Non-Commercial Scientific Research Use Only** restriction applies to the whole chain even though the core code is MIT. Commercial use requires permission from the PromptHMR authors (and from the SMPL-X rights holders for the body models).

## 10. Troubleshooting

The problems that come up most often during installation and the first run, keyed by the error
message; `./install.sh --check` tells you what is missing before you get here.

| Symptom / error | Cause | Fix |
|---|---|---|
| `ImportError: libcudnn*.so.*: cannot open shared object file` | cuDNN missing: the `nvidia-cudnn-cu12` wheel that ships with torch was not fully installed, or `LD_LIBRARY_PATH` points at a system CUDA directory without cuDNN | `unset LD_LIBRARY_PATH` (or drop `/usr/local/cuda*/lib64`) and retry; if it persists, `pip install nvidia-cudnn-cu12`, or reinstall torch from the cu121 index so the dependencies are pulled in |
| `ImportError: libcusparseLt.so.0: cannot open shared object file` | cuSPARSELt missing (a torch 2.4.0+cu121 dependency that was skipped during install) | `pip install nvidia-cusparselt-cu12` (not the apt system package); or reinstall torch to pull the dependencies in |
| `The detected CUDA version (x.y) mismatches the version that was used to compile PyTorch (z.w)` | building an extension with the system `nvcc` whose CUDA version differs from torch's | Do not compile. Install the prebuilt wheels: `pip install third_party/PromptHMR/data/wheels/*cp311*.whl`. This pipeline needs neither a system CUDA Toolkit upgrade nor a driver change |
| `EnvironmentNameNotFound: Could not find conda environment: phmr` | environment name mismatch: the upstream script creates `phmr_pt2.4` | Check with `conda env list`, then `conda rename -n phmr_pt2.4 phmr`; or run `PHMR_ENV=phmr_pt2.4 ./video2robot.sh …` for a one-off (when `PHMR_ENV` is not set explicitly, `install.sh` and `video2robot.sh` reuse an existing `phmr_pt*` automatically) |
| `conda: command not found` | conda is not loaded in the non-interactive shell | `source ~/miniconda3/etc/profile.d/conda.sh` (or `conda init bash`) and retry |
| `FileNotFoundError: data/pretrain/…` or a missing `SMPLX_NEUTRAL.npz` | weights not fully downloaded, or a copied symlink still points at the old machine | `./install.sh --check` lists exactly what is missing; fill in with `fetch_data.sh` / `fetch_smplx.sh`, copy `data/` from a working machine, or use `./install.sh --model-cache <data dir>` |
| gdown reports "cannot retrieve the public link / quota exceeded", or the downloaded file is an HTML page | Google Drive rate limiting | `pip install -U gdown` and re-run `fetch_data.sh`; or download in a browser and place the file at the expected path; or copy `data/` from a working machine. `install.sh` detects and deletes broken HTML files |
| "missing GPU extension droid_backends_intr" | the prebuilt wheel was not installed | `pip install third_party/PromptHMR/data/wheels/droid_backends_intr-0.3-*cp311*.whl` (same for lietorch / detectron2 / sam2); no `nvcc` needed |
| torch is no longer 2.4.0+cu121 after `requirements.txt` | some dependency moved torch up or down | Restore it: `pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121`, then `pip install -U xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121 --no-deps` |
| the existing `phmr` has a torch version different from the tutorial (e.g. a newer one) | the machine already had another version installed | Nothing to do: `install.sh` reuses it as compatible and never downgrades or reinstalls. Create a separate environment (`--phmr-env <new name>`) only if you want to reproduce the tutorial version exactly |
### Tkinter Chinese text in WSL (boxes / garbled labels)

If the MuJoCo player or cropper shows `□□□` or garbled Chinese, check **all three** dependencies below.
Missing fonts and a non-UTF-8 locale are different problems: installing fonts alone will not fix
mojibake caused by the Tcl encoding.

1. **Tcl/Tk is present and its system encoding is UTF-8.** The Tk widgets receive text through Tcl, so
   their encoding matters independently of Python's stdout encoding. Run the player's own interpreter:

   ```bash
   conda run -n gmr python -c 'import tkinter; print(tkinter.Tcl().eval("encoding system"))'
   ```

   It must print `utf-8`. If it prints `iso8859-1` (or another legacy encoding), the shell locale is
   not UTF-8 — Tk will produce garbled text even when a CJK font is installed. Check and fix the
   locale, then reopen the terminal so the player inherits it:

   ```bash
   locale -a | grep -iE 'zh_CN\.utf-?8|en_US\.utf-?8'
   sudo locale-gen zh_CN.UTF-8
   echo 'export LANG=zh_CN.UTF-8' >> ~/.bashrc
   echo 'export LC_ALL=zh_CN.UTF-8' >> ~/.bashrc
   ```

   (`en_US.UTF-8` works too; what matters is that the locale is UTF-8.) `./install.sh --check` reports
   the active locale as a problem when it is not UTF-8.

2. **A CJK font is installed.** If Chinese renders as empty boxes while the text is otherwise in order,
   the encoding is fine and the font is missing:

   ```bash
   fc-list :lang=zh | head
   sudo apt-get install -y fonts-noto-cjk fontconfig && fc-cache -f
   ```

3. **Tcl/Tk bindings exist in the GMR environment.** `ModuleNotFoundError: No module named '_tkinter'`
   means the Python environment has no Tk wrapper:

   ```bash
   conda install -y --no-update-deps -n gmr tk
   ```

`./install.sh` checks these three items: it reports the active locale, installs `tk` into the `gmr`
environment when missing, and installs `fontconfig` + `fonts-noto-cjk` with `apt-get` when the current
user can do so non-interactively. It cannot change the locale of your already-open shell; use the
commands above and reopen the terminal if the check reports a non-UTF-8 locale.
