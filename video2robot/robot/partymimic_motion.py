"""PartyMimic native motion format: GMR ``robot_motion.pkl`` -> 50 Hz NPZ, validation and cropping.

PartyMimic's reference-motion loader (``partymimic.motion.MotionLib.from_dir`` / ``load_npz``) reads a
directory of clips.  For a clip it needs

    body_pos_w[:, 0]   pelvis position           (T, 30, 3)  -> root position
    body_quat_w[:, 0]  pelvis quaternion, wxyz   (T, 30, 4)  -> root orientation
    joint_pos          29 joints, G1 SDK order   (T, 29)
    fps                scalar (stored as shape (1,))

and then re-derives velocities and the tracked-body kinematics itself.  The dance data PartyMimic
was actually trained on (``results/<dance>/motions/<dance>/<dance>.npz`` and the ``*_padded``
training clip) additionally carries ``joint_vel``, ``body_lin_vel_w``, ``body_ang_vel_w`` and the
name tables, which the rest of the PartyMimic tooling (QA, clip packaging, deployment) reads.
This module writes exactly that schema, with no dependency on SuperMimic:

    fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w,
    joint_names, body_names, source, input_fps, root_z_offset_m

(Note: PartyMimic's ``*.csv`` loader for G1 is the 30 fps LAFAN1 layout; a 50 Hz CSV placed in a
motion directory would be played 0.6x slow, so no CSV is written.)

Conventions (all identical to the reference dance NPZs, verified numerically in the tests):
  * resampling: linear for positions / joints, slerp for the root quaternion;
  * ``joint_vel`` and root linear velocity: ``np.gradient`` along time;
  * root angular velocity: central SO(3) difference in the world frame, ends repeated;
  * body link velocities from MuJoCo ``cvel`` (origin velocity, world frame);
  * a single constant root-Z offset lifts the clip so collision geometry never penetrates z = 0.

The functions here are pure numpy + MuJoCo so the same code serves the PKL conversion, the cropper
and the player.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # MuJoCo is only needed for FK / ground alignment, not for pure-array helpers.
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None

PARTYMIMIC_FPS = 50.0
PAD_FRAMES = 50  # 1 s hold before / after the dance (padded training clip, same as `pm prepare`)

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
NUM_JOINTS = len(G1_JOINT_NAMES)

# Per-frame keys of the schema, by role.
POS_KEYS = ("joint_pos", "body_pos_w", "body_quat_w")  # held on padding
VEL_KEYS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")  # zeroed on padding
# Keys that are metadata even when their length happens to equal the frame count.
META_KEYS = frozenset(
    {"fps", "joint_names", "body_names", "source", "input_fps", "root_z_offset_m", "crop_source", "crop_range",
     "crop_input_frames", "trimmed_leading_frames"}
)
REQUIRED_KEYS = ("fps", "joint_names", "body_names", *POS_KEYS, *VEL_KEYS)

PM_ROOT_ENV = "PARTYMIMIC_ROOT"
MODEL_ENV = "PARTYMIMIC_G1_XML"
DEFAULT_PM_ROOT = Path(__file__).resolve().parents[2].parent / "PartyMimic"   # sibling of this repository
# Bundled, version-pinned G1 MJCF (fetched by install.sh from mjlab v1.6.0, see assets/g1/manifest.txt).
DEFAULT_G1_XML = Path(__file__).resolve().parents[2] / "assets" / "g1" / "g1.xml"


# --------------------------------------------------------------------------- paths


def partymimic_root() -> Path:
    return Path(os.environ.get(PM_ROOT_ENV, DEFAULT_PM_ROOT)).expanduser()


def partymimic_python() -> Path:
    return partymimic_root() / ".venv" / "bin" / "python"


def resolve_model_xml(override: str | os.PathLike | None = None) -> Path:
    """MJCF used for forward kinematics.

    By default this is the project's own pinned copy of the 30-body G1 model that PartyMimic's
    ``g1mj`` robot trains with (mjlab v1.6.0), so no PartyMimic checkout or virtual environment is
    needed.  ``--model-xml`` or ``$PARTYMIMIC_G1_XML`` optionally overrides it.
    """
    if override:
        path = Path(override).expanduser()
    elif os.environ.get(MODEL_ENV):
        path = Path(os.environ[MODEL_ENV]).expanduser()
    else:
        path = DEFAULT_G1_XML
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 G1 MuJoCo 模型：{path}。请运行 ./install.sh 获取 assets/g1 资源，"
            f"或设置 {MODEL_ENV} / 使用 --model-xml 覆盖。"
        )
    return path.resolve()


def load_g1_model(xml_path: str | os.PathLike | None = None):
    if mujoco is None:
        raise RuntimeError("需要 mujoco：pip install mujoco")
    model = mujoco.MjModel.from_xml_path(str(resolve_model_xml(xml_path)))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("G1 模型的第一个关节必须是 free joint")
    if tuple(names[1:]) != G1_JOINT_NAMES or model.nq != 7 + NUM_JOINTS:
        raise ValueError(f"G1 模型关节顺序与 PartyMimic 不一致：{names[1:]}")
    return model


class VerificationError(RuntimeError):
    """The files were written, but PartyMimic's own loader could not read them."""


def verify_native(dirs, robot: str = "g1mj", log=print) -> bool | None:
    """Load motion directories with PartyMimic's native ``MotionLib.from_dir`` (current PartyMimic checkout,
    ``$PARTYMIMIC_ROOT``; read-only).  True = loaded; None = skipped (no PartyMimic venv); raises
    :class:`VerificationError` when the loader rejects the data."""
    py = partymimic_python()
    if not py.exists():
        log(f"警告：找不到 PartyMimic Python（{py}），跳过原生加载器校验。")
        return None
    script = Path(__file__).resolve().parents[2] / "scripts" / "verify_partymimic_motion.py"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env[PM_ROOT_ENV] = str(partymimic_root())
    r = subprocess.run([str(py), str(script), "--robot", robot, *map(str, dirs)], capture_output=True, text=True, env=env)
    log((r.stdout + r.stderr).rstrip())
    if r.returncode:
        raise VerificationError("已保存，但 PartyMimic 原生加载器校验失败（见上方输出）")
    return True


# A leading frame is a tracker-init glitch when ANY of these is exceeded by the motion from that frame to the next.
# Thresholds are identical to the former ``pmpipe.prepare.detect_leading_glitch`` (removed from PartyMimic in 2a6aa21).
GLITCH = dict(joint_vel_rad_s=30.0, root_ang_vel_rad_s=20.0, root_lin_vel_m_s=6.0)


def detect_leading_glitch(d: dict, max_trim: int = 3) -> tuple[int, list[dict]]:
    """Number of leading source frames to drop (tracker-init glitch) + per-frame evidence."""
    fps = float(d["fps"])
    jv = np.abs(np.diff(np.asarray(d["dof_pos"], np.float64), axis=0)).max(-1) * fps
    lv = np.linalg.norm(np.diff(np.asarray(d["root_pos"], np.float64), axis=0), axis=-1) * fps
    q = np.asarray(d["root_rot"], np.float64)  # xyzw
    av = 2 * np.arccos(np.abs(np.sum(q[1:] * q[:-1], -1)).clip(0, 1)) * fps
    ev, n = [], 0
    for k in range(min(max_trim, len(jv))):
        row = dict(frame=k, joint_vel=float(jv[k]), root_lin_vel=float(lv[k]), root_ang_vel=float(av[k]))
        bad = jv[k] > GLITCH["joint_vel_rad_s"] or av[k] > GLITCH["root_ang_vel_rad_s"] or lv[k] > GLITCH["root_lin_vel_m_s"]
        row["glitch"] = bool(bad)
        ev.append(row)
        if bad and n == k:
            n = k + 1
        else:
            break
    return n, ev


def leading_glitch_trim(pkl: str | os.PathLike, log=print) -> tuple[int, list]:
    """Number of leading tracker-init glitch frames of a GMR PKL, using the detector above (self-contained)."""
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    miss = {"fps", "root_pos", "root_rot", "dof_pos"} - set(d)
    if miss:
        raise RuntimeError(f"{pkl}: PKL 缺少字段 {sorted(miss)}")
    n, ev = detect_leading_glitch(d)
    return int(n), ev


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- quaternions (wxyz)


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return q[..., [3, 0, 1, 2]]


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(s, q[..., 0])
    scale = np.where(s > 1e-9, angle / np.where(s > 1e-9, s, 1.0), 2.0)
    return v * scale[..., None]


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q)^T v for wxyz quaternions."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(-xyz, v)
    return v + w * t + np.cross(-xyz, t)


def so3_derivative(q: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity by central differences; first / last sample repeated."""
    n = q.shape[0]
    if n < 3:
        return np.zeros((n, 3), dtype=q.dtype)
    omega = rotvec_from_quat(quat_mul(q[2:], quat_conjugate(q[:-2]))) / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]], axis=0)


# --------------------------------------------------------------------------- motion container


@dataclass
class Motion:
    fps: float
    root_pos: np.ndarray  # (T, 3)
    root_quat: np.ndarray  # (T, 4) wxyz
    joint_pos: np.ndarray  # (T, 29)
    root_lin_vel_w: np.ndarray
    root_ang_vel_w: np.ndarray
    joint_vel: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(self.root_pos.shape[0])


def motion_from_arrays(root_pos, root_quat_wxyz, joint_pos, fps: float) -> Motion:
    """Attach derived velocities (PartyMimic / mjlab convention) to a pose trajectory at ``fps``."""
    root_pos = np.asarray(root_pos, np.float64)
    quat = np.asarray(root_quat_wxyz, np.float64)
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    joint_pos = np.asarray(joint_pos, np.float64)
    dt = 1.0 / fps
    if len(root_pos) >= 2:
        lin = np.gradient(root_pos, dt, axis=0)
        jvel = np.gradient(joint_pos, dt, axis=0)
    else:
        lin, jvel = np.zeros_like(root_pos), np.zeros_like(joint_pos)
    return Motion(fps, root_pos, quat, joint_pos, lin, so3_derivative(quat, dt), jvel)


def resample(raw: np.ndarray, input_fps: float, output_fps: float = PARTYMIMIC_FPS) -> Motion:
    """``raw`` is (N, 36): root pos, root quat **xyzw**, 29 joints (the GMR PKL / LAFAN1 layout)."""
    if not (np.isfinite(input_fps) and input_fps > 0 and np.isfinite(output_fps) and output_fps > 0):
        raise ValueError("input_fps / output_fps 必须为有限正数")
    if raw.ndim != 2 or raw.shape[1] != 7 + NUM_JOINTS or raw.shape[0] < 2:
        raise ValueError(f"动作应为 (N>=2, {7 + NUM_JOINTS})，实际 {raw.shape}")
    n_in = raw.shape[0]
    duration = (n_in - 1) / input_fps
    n_out = math.floor(duration * output_fps + 1e-6) + 1
    times = np.arange(n_out, dtype=np.float64) / output_fps
    phase = times / duration
    idx0 = np.clip(np.floor(phase * (n_in - 1)).astype(np.int64), 0, n_in - 1)
    idx1 = np.minimum(idx0 + 1, n_in - 1)
    blend = (phase * (n_in - 1) - idx0)[:, None]

    pos_in = raw[:, 0:3]
    quat_in = quat_xyzw_to_wxyz(raw[:, 3:7])
    quat_in = quat_in / np.linalg.norm(quat_in, axis=-1, keepdims=True)
    dof_in = raw[:, 7:]
    root_pos = pos_in[idx0] * (1 - blend) + pos_in[idx1] * blend
    joint_pos = dof_in[idx0] * (1 - blend) + dof_in[idx1] * blend

    q0, q1 = quat_in[idx0], quat_in[idx1]
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    lin = dot > 0.9995
    w0 = np.where(lin, 1 - blend, np.sin((1 - blend) * theta) / np.where(lin, 1.0, sin_theta))
    w1 = np.where(lin, blend, np.sin(blend * theta) / np.where(lin, 1.0, sin_theta))
    root_quat = w0 * q0 + w1 * q1
    return motion_from_arrays(root_pos, root_quat, joint_pos, output_fps)


# --------------------------------------------------------------------------- MuJoCo kinematics


def forward_kinematics(model, motion: Motion) -> dict[str, np.ndarray]:
    """Link poses and world-frame velocities of every body (world excluded), via CPU MuJoCo."""
    data = mujoco.MjData(model)
    T = motion.num_frames
    nb = model.nbody - 1
    pos_w, quat_w = np.empty((T, nb, 3)), np.empty((T, nb, 4))
    lin_w, ang_w = np.empty((T, nb, 3)), np.empty((T, nb, 3))
    root_id = model.jnt_bodyid[0]
    ang_vel_b = quat_rotate_inverse(motion.root_quat, motion.root_ang_vel_w)  # free-joint qvel is body-frame
    for t in range(T):
        data.qpos[0:3] = motion.root_pos[t]
        data.qpos[3:7] = motion.root_quat[t]
        data.qpos[7:] = motion.joint_pos[t]
        data.qvel[0:3] = motion.root_lin_vel_w[t]
        data.qvel[3:6] = ang_vel_b[t]
        data.qvel[6:] = motion.joint_vel[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        pos_w[t] = data.xpos[1:]
        quat_w[t] = data.xquat[1:]
        cvel = data.cvel[1:]
        offset = data.subtree_com[root_id][None, :] - data.xpos[1:]
        lin_w[t] = cvel[:, 3:6] - np.cross(cvel[:, 0:3], offset)
        ang_w[t] = cvel[:, 0:3]
    return dict(body_pos_w=pos_w, body_quat_w=quat_w, body_lin_vel_w=lin_w, body_ang_vel_w=ang_w)


def body_names(model) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]


def ground_clearance(model, motion: Motion) -> tuple[float, tuple[int, str]]:
    """Lowest collision sphere / capsule point (geom group 3) over the clip, relative to z = 0."""
    data = mujoco.MjData(model)
    geoms = [g for g in range(model.ngeom)
             if model.geom_group[g] == 3
             and int(model.geom_type[g]) in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE))]
    if not geoms:
        return float("inf"), (-1, "")
    minimum, worst = np.inf, (-1, "")
    for t in range(motion.num_frames):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = motion.root_pos[t], motion.root_quat[t], motion.joint_pos[t]
        mujoco.mj_kinematics(model, data)
        for g in geoms:
            radius = model.geom_size[g, 0]
            if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
                c, half = data.geom_xpos[g], model.geom_size[g, 1]
                z = min((c + half * axis)[2], (c - half * axis)[2]) - radius
            else:
                z = data.geom_xpos[g, 2] - radius
            if z < minimum:
                minimum, worst = float(z), (t, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g))
    return float(minimum), worst


# --------------------------------------------------------------------------- NPZ fields


def fields_from_motion(model, motion: Motion, extra: dict | None = None) -> dict[str, np.ndarray]:
    """Assemble the PartyMimic NPZ schema (float32 per-frame arrays, name tables, metadata)."""
    bodies = forward_kinematics(model, motion)
    out: dict[str, np.ndarray] = {
        "fps": np.array([motion.fps], dtype=np.float32),
        "joint_pos": motion.joint_pos.astype(np.float32),
        "joint_vel": motion.joint_vel.astype(np.float32),
        "body_pos_w": bodies["body_pos_w"].astype(np.float32),
        "body_quat_w": bodies["body_quat_w"].astype(np.float32),
        "body_lin_vel_w": bodies["body_lin_vel_w"].astype(np.float32),
        "body_ang_vel_w": bodies["body_ang_vel_w"].astype(np.float32),
        "joint_names": np.array(G1_JOINT_NAMES),
        "body_names": np.array(body_names(model)),
    }
    out.update(extra or {})
    return out


def save_npz(path: str | os.PathLike, fields: dict[str, np.ndarray]) -> None:
    """Uncompressed NPZ (compress_type=0): readable by numpy and by the C++/cnpy deploy chain."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **fields)
    os.replace(tmp, path)


def load_npz_fields(path: str | os.PathLike) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def frame_count(fields: dict[str, np.ndarray]) -> int:
    return int(np.asarray(fields["joint_pos"]).shape[0])


def is_per_frame(key: str, arr: np.ndarray, frames: int) -> bool:
    return key not in META_KEYS and arr.ndim >= 1 and arr.shape[0] == frames


def validate_fields(fields: dict[str, np.ndarray], expected_bodies: tuple[str, ...] | None = None,
                    label: str = "NPZ") -> int:
    """Structural validation of a PartyMimic NPZ; returns the frame count."""
    missing = [k for k in REQUIRED_KEYS if k not in fields]
    if missing:
        raise ValueError(f"{label}: 缺少字段 {missing}")
    if tuple(str(n) for n in fields["joint_names"]) != G1_JOINT_NAMES:
        raise ValueError(f"{label}: 关节顺序与 PartyMimic G1 不一致")
    names = tuple(str(n) for n in fields["body_names"])
    if names[0] != "pelvis":
        raise ValueError(f"{label}: 第 0 个刚体必须是 pelvis（PartyMimic 以其为根）")
    if expected_bodies is not None and names != tuple(expected_bodies):
        raise ValueError(f"{label}: 刚体顺序与 G1 模型不一致")
    fps = np.asarray(fields["fps"]).reshape(-1)
    if fps.size != 1 or not np.isclose(float(fps[0]), PARTYMIMIC_FPS, atol=1e-3):
        raise ValueError(f"{label}: PartyMimic 训练数据应为 {PARTYMIMIC_FPS:g} Hz，实际 {fps.tolist()}")
    T, nb = frame_count(fields), len(names)
    shapes = {"joint_pos": (T, NUM_JOINTS), "joint_vel": (T, NUM_JOINTS),
              "body_pos_w": (T, nb, 3), "body_quat_w": (T, nb, 4),
              "body_lin_vel_w": (T, nb, 3), "body_ang_vel_w": (T, nb, 3)}
    for key, shape in shapes.items():
        arr = np.asarray(fields[key])
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"{label}: {key} 形状应为 {shape} 且全为有限值，实际 {arr.shape}")
    if T < 2:
        raise ValueError(f"{label}: 至少需要 2 帧")
    if not np.allclose(np.linalg.norm(fields["body_quat_w"], axis=-1), 1.0, atol=1e-3):
        raise ValueError(f"{label}: body_quat_w 必须是归一化 wxyz 四元数")
    return T


# --------------------------------------------------------------------------- PKL -> NPZ


def load_pkl(path: str | os.PathLike) -> dict:
    with open(path, "rb") as f:
        src = pickle.load(f)
    missing = {"fps", "root_pos", "root_rot", "dof_pos"} - set(src)
    if missing:
        raise ValueError(f"PKL 缺少字段：{sorted(missing)}")
    return src


def pkl_to_raw(src: dict, model=None) -> tuple[np.ndarray, float]:
    fps = float(src["fps"])
    root_pos = np.asarray(src["root_pos"], np.float64)
    root_rot = np.asarray(src["root_rot"], np.float64)  # GMR: xyzw
    dof_pos = np.asarray(src["dof_pos"], np.float64)
    frames = root_pos.shape[0]
    if root_pos.shape != (frames, 3) or root_rot.shape != (frames, 4) or dof_pos.shape != (frames, NUM_JOINTS):
        raise ValueError(f"PKL 形状异常：root_pos={root_pos.shape} root_rot={root_rot.shape} dof_pos={dof_pos.shape}")
    if "num_frames" in src and int(src["num_frames"]) != frames:
        raise ValueError("PKL num_frames 与轨迹长度不一致")
    if not (np.isfinite(fps) and fps > 0) or frames < 2:
        raise ValueError("PKL 需要正帧率且至少 2 帧")
    if not all(np.isfinite(a).all() for a in (root_pos, root_rot, dof_pos)):
        raise ValueError("PKL 含 NaN/Inf")
    if not np.allclose(np.linalg.norm(root_rot, axis=-1), 1.0, atol=1e-3):
        raise ValueError("PKL root_rot 必须是归一化 xyzw 四元数")
    if model is not None:
        limits = model.jnt_range[1:]
        violation = np.maximum(limits[:, 0] - dof_pos, dof_pos - limits[:, 1])
        if np.any(violation > 0.05):
            raise ValueError(f"关节角超出 G1 限位，最大越界 {violation.max():.4g} rad")
    return np.concatenate([root_pos, root_rot, dof_pos], axis=1), fps


def pad_fields(fields: dict[str, np.ndarray], n: int = PAD_FRAMES) -> dict[str, np.ndarray]:
    """Padded training clip: hold the first / last pose for ``n`` frames, velocities zero (``pm prepare`` recipe)."""
    T = frame_count(fields)
    out = {k: np.asarray(v).copy() for k, v in fields.items()}
    for k in POS_KEYS:
        a = np.asarray(fields[k])
        out[k] = np.concatenate([np.repeat(a[:1], n, 0), a, np.repeat(a[-1:], n, 0)], 0)
    for k in VEL_KEYS:
        a = np.asarray(fields[k])
        out[k] = np.concatenate([np.zeros_like(a[:1]).repeat(n, 0), a, np.zeros_like(a[:1]).repeat(n, 0)], 0)
    for k, v in fields.items():  # any further per-frame arrays: hold ends
        v = np.asarray(v)
        if k not in POS_KEYS and k not in VEL_KEYS and is_per_frame(k, v, T):
            out[k] = np.concatenate([np.repeat(v[:1], n, 0), v, np.repeat(v[-1:], n, 0)], 0)
    return out


@dataclass
class ConvertResult:
    npz: Path
    padded_npz: Path | None
    frames: int
    input_frames: int
    input_fps: float
    root_z_offset: float
    initial_clearance: float
    final_clearance: float


def convert_pkl(pkl: str | os.PathLike, out_npz: str | os.PathLike, *, padded_npz: str | os.PathLike | None = None,
                ground_align: bool = True, overwrite: bool = False, model_xml: str | os.PathLike | None = None,
                trim: int | str = "auto", verify: bool = True, log=print) -> ConvertResult:
    """GMR ``robot_motion.pkl`` -> PartyMimic 50 Hz NPZ (+ optional padded training clip). The PKL is never modified."""
    pkl, out_npz = Path(pkl).expanduser().resolve(), Path(out_npz).expanduser().resolve()
    padded_npz = Path(padded_npz).expanduser().resolve() if padded_npz else None
    for dest in (out_npz, padded_npz):
        if dest is not None and dest.exists() and not overwrite:
            raise FileExistsError(f"输出已存在，默认不覆盖（--overwrite）：{dest}")
    model = load_g1_model(model_xml)
    src = load_pkl(pkl)
    n_trim = 0
    if trim == "auto":
        n_trim, evidence = leading_glitch_trim(pkl, log)
        if n_trim:
            log(f"异常首帧：剔除前 {n_trim} 帧（pm prepare 同一检测，证据 {json.dumps(evidence)}）")
    elif str(trim).lower() not in ("none", "0"):
        n_trim = int(trim)
    if n_trim < 0 or n_trim >= len(src["root_pos"]) - 1:
        raise ValueError(f"--trim {n_trim} 无效")
    if n_trim:  # same slicing as pm prepare; the PKL file itself is never modified
        for k in ("root_pos", "root_rot", "dof_pos", "local_body_pos"):
            if k in src:
                src[k] = src[k][n_trim:]
        src["num_frames"] = len(src["root_pos"])
    raw, input_fps = pkl_to_raw(src, model)
    motion = resample(raw, input_fps)
    clearance0, worst0 = ground_clearance(model, motion)
    z_offset = 0.0
    if ground_align and np.isfinite(clearance0) and clearance0 < 0.0:
        z_offset = -clearance0
        raw = raw.copy()
        raw[:, 2] += z_offset
        motion = resample(raw, input_fps)
    clearance1, worst1 = ground_clearance(model, motion)
    if np.isfinite(clearance1) and clearance1 < -1e-6 and ground_align:
        raise ValueError(f"地面对齐后仍穿地 {clearance1:.6g} m")
    fields = fields_from_motion(model, motion, {
        "source": np.array(str(pkl)),
        "input_fps": np.array([input_fps], dtype=np.float32),
        "root_z_offset_m": np.array([z_offset], dtype=np.float64),
        **({"trimmed_leading_frames": np.array([n_trim], dtype=np.int64)} if n_trim else {}),
    })
    validate_fields(fields, tuple(body_names(model)), str(out_npz))
    save_npz(out_npz, fields)
    if padded_npz is not None:
        save_npz(padded_npz, pad_fields(fields))
    log(f"输入：{raw.shape[0]} 帧 @ {input_fps:g} Hz -> 输出：{motion.num_frames} 帧 @ {PARTYMIMIC_FPS:g} Hz")
    log(f"地面间隙：{clearance0:.6g} m @ {worst0} -> 根部 Z 偏移 {z_offset:.6g} m，最终 {clearance1:.6g} m")
    log(f"最大 |joint_vel|：{np.abs(motion.joint_vel).max():.4g} rad/s")
    if verify:
        verify_native([d.parent for d in (padded_npz, out_npz) if d is not None], log=log)
    return ConvertResult(out_npz, padded_npz, motion.num_frames, int(raw.shape[0]), input_fps, z_offset, clearance0, clearance1)


# --------------------------------------------------------------------------- cropping


def crop_fields(fields: dict[str, np.ndarray], start: int, end_inclusive: int, model=None, *,
                recompute: bool = True) -> dict[str, np.ndarray]:
    """Crop frames [start, end_inclusive] of a PartyMimic NPZ.

    Every per-frame field is sliced; with ``recompute`` the velocities and all derived body states are
    re-derived from the cropped poses with the PartyMimic conventions (gradient velocities, one-sided at the
    new ends; world-frame body velocities from MuJoCo), so the clip is self-consistent exactly like a fresh
    conversion.  Metadata keeps provenance; ``fps`` and the root-Z offset are unchanged.  The input dict is not
    modified.
    """
    T = frame_count(fields)
    if not 0 <= start <= end_inclusive < T:
        raise ValueError(f"裁剪区间 [{start}, {end_inclusive}] 超出 [0, {T - 1}]")
    if end_inclusive - start + 1 < 2:
        raise ValueError("裁剪后至少需要 2 帧")
    out: dict[str, np.ndarray] = {}
    for k, v in fields.items():
        v = np.asarray(v)
        out[k] = v[start:end_inclusive + 1].copy() if is_per_frame(k, v, T) else v.copy()
    if recompute:
        model = model or load_g1_model()
        if tuple(str(n) for n in fields["body_names"]) != tuple(body_names(model)):
            raise ValueError("NPZ 刚体顺序与模型不一致，无法重算速度；请用 --model-xml 指定对应模型")
        fps = float(np.asarray(fields["fps"]).reshape(-1)[0])
        root = 0  # PartyMimic uses body 0 (pelvis) as the root
        motion = motion_from_arrays(out["body_pos_w"][:, root], out["body_quat_w"][:, root], out["joint_pos"], fps)
        fresh = fields_from_motion(model, motion)
        for k in VEL_KEYS:
            out[k] = fresh[k]
        # Poses of non-root bodies are FK of (root, joints): refresh them too so everything is consistent.
        for k in ("body_pos_w", "body_quat_w"):
            out[k] = fresh[k]
        # Keep the stored (float32) joint angles / root pose bit-exact where they were the FK inputs.
    out["crop_source"] = np.array(str(np.asarray(fields["source"])) if "source" in fields else "")
    out["crop_range"] = np.array([start, end_inclusive], dtype=np.int64)
    out["crop_input_frames"] = np.array([T], dtype=np.int64)
    return out


def save_cropped(src_npz: str | os.PathLike, out_npz: str | os.PathLike, start: int, end_inclusive: int, *,
                 padded_npz: str | os.PathLike | None = None, overwrite: bool = False,
                 model_xml: str | os.PathLike | None = None, verify: bool = True, log=print) -> Path:
    """Crop ``src_npz`` into a new file. The original is never touched; ``out_npz`` must differ from it."""
    src, dst = Path(src_npz).expanduser().resolve(), Path(out_npz).expanduser().resolve()
    padded = Path(padded_npz).expanduser().resolve() if padded_npz else None
    if dst == src or (padded is not None and padded == src):
        raise ValueError("输出路径不能与原始 NPZ 相同（不覆盖原始动作）")
    for dest in (dst, padded):
        if dest is not None and dest.exists() and not overwrite:
            raise FileExistsError(f"输出已存在，默认不覆盖：{dest}")
    fields = load_npz_fields(src)
    validate_fields(fields, label=str(src))
    model = load_g1_model(model_xml)
    cropped = crop_fields(fields, start, end_inclusive, model)
    cropped["crop_source"] = np.array(str(src))
    validate_fields(cropped, tuple(body_names(model)), str(dst))
    save_npz(dst, cropped)
    if padded is not None:
        save_npz(padded, pad_fields(cropped))
    n = end_inclusive - start + 1
    log(f"已裁剪：[{start}, {end_inclusive}] 共 {n} 帧 ({n / PARTYMIMIC_FPS:.3f} s) -> {dst}")
    if padded is not None:
        log(f"训练用 padded 片段（首尾各保持 {PAD_FRAMES} 帧）：{padded}")
    if verify:
        verify_native([d.parent for d in (padded, dst) if d is not None], log=log)
    return dst


def default_crop_paths(src_npz: str | os.PathLike) -> tuple[Path, Path]:
    """``<dir>/<stem>.npz`` -> (``<dir>/../<stem>_crop/<stem>_crop.npz``, its padded twin).

    PartyMimic loads a *directory* of clips, so every clip gets its own directory (the ``pm`` layout) and a
    crop never ends up next to the original in the same motion directory."""
    src = Path(src_npz).expanduser().resolve()
    stem = src.stem[:-len("_padded")] if src.stem.endswith("_padded") else src.stem
    base = src.parent.parent if src.parent.name in (stem, src.stem) else src.parent
    name = f"{stem}_crop"
    return base / name / f"{name}.npz", base / f"{name}_padded" / f"{name}_padded.npz"
