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
├── configs/default.yaml    # Veo / pose / retargeting defaults
├── data/                   # example projects (large artifacts are git-ignored)
├── web/                    # FastAPI + viser Web UI
└── third_party/
    ├── PromptHMR/          # submodule — pose extraction (non-commercial license)
    └── GMR/                # submodule — motion retargeting (MIT)
```

## 3. Installation

```bash
git clone https://github.com/27daiwu/video2robot.git
cd video2robot
./install.sh
```

One script does the rest: it initialises the submodules, applies the patches, installs the conda
environments, fetches only the model weights you are missing, and ends with an environment
self-check. It is idempotent, so run it again whenever you pull:

```bash
./install.sh --check                       # report only; changes nothing, exits non-zero on problems
./install.sh --model-cache ~/models/data   # reuse weights you already have
./install.sh --skip-models --skip-deps     # code and submodules only
```

Then convert a video:

```bash
./video2robot.sh /path/to/video.mp4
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

`install.sh` uses two environments, `gmr` and `phmr`. It picks an existing `phmr_pt2.6` or `phmr`
automatically; override with `--gmr-env` / `--phmr-env` (or export `PHMR_ENV` before running
`video2robot.sh`).

If you prefer to build them by hand:

```bash
# GMR (retargeting)
conda create -n gmr python=3.10 -y && conda activate gmr
cd third_party/GMR && pip install -e .

# PromptHMR (pose extraction) — Blackwell (sm_120):
conda create -n phmr python=3.11 -y && conda activate phmr
cd third_party/PromptHMR && bash scripts/install_blackwell.sh
# PromptHMR on other GPUs (Ampere, Hopper, ...):
conda create -n phmr python=3.10 -y && conda activate phmr
cd third_party/PromptHMR && bash scripts/install.sh --pt_version=2.6
```

Full details, including robot assets: [GMR README](third_party/GMR/README.md) and
[PromptHMR README](third_party/PromptHMR/README.md).

### 3.3 Model weights

Weights are **not** tracked by git. They live under `third_party/PromptHMR/data/` (11 GB+) and
`install.sh` only downloads what is missing. To reuse a copy you already have, point it at that
`data/` directory — matching files are hard-linked, so nothing is downloaded or duplicated:

```bash
./install.sh --model-cache /path/to/another/PromptHMR/data
```

SMPL-X and SMPL body models are gated behind registration at the MPI websites and cannot be fetched
automatically. Either run `cd third_party/PromptHMR && bash scripts/fetch_smplx.sh`, or point
`SMPLX_MODELS_ROOT` at a directory containing `SMPLX_NEUTRAL.npz` and let `install.sh` symlink it
into `third_party/GMR/assets/body_models/smplx`.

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
| `PHMR_ENV` | `phmr_pt2.6` | conda environment for PromptHMR pose extraction |
| `GMR_ENV` | `gmr` | conda environment for GMR retargeting |
| `PARTYMIMIC_ROOT` | the `PartyMimic` directory next to this repository | path to a PartyMimic checkout; only the optional native-loader validation (`verify`, and the check after `generate`/`crop`) uses it. Override it if your checkout lives elsewhere; validation is skipped with a warning if it is not runnable. |
| `PARTYMIMIC_G1_XML` | the 30-body G1 MJCF inside the PartyMimic environment | override the MuJoCo model used for forward kinematics (only needed if the automatic lookup fails) |
| `SUPERMIMIC_ROOT` | — | only for the legacy `--format supermimic` output: a SuperMimic checkout. Nothing else uses it. |

The default data root is the same directory PartyMimic uses as its dataset root, so a clip produced here is immediately addressable there by dance name.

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
