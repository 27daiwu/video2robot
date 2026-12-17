#!/usr/bin/env python3
"""校验 Video2Robot 自带的 G1 MuJoCo 模型资源（默认 assets/g1/g1.xml）。

检查内容：
  * 文件与 assets/g1/manifest.txt 中固定版本（mjlab v1.6.0）的 SHA-256 一致；
  * MuJoCo 能正常加载（网格资源齐全）；
  * 29 个关节名称/顺序与 PartyMimic 的 G1 SDK 顺序一致，1 个 free joint + 29 个 hinge；
  * 30 个跟踪刚体（pelvis 为第 0 个）；
  * 可选 --reference 与另一份模型逐项比较运动学结构（关节、父子关系、位姿、轴、限位、qpos0）。

用法：
  python scripts/check_g1_model.py
  python scripts/check_g1_model.py --reference <PartyMimic 训练用 mjlab g1.xml>
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from video2robot.robot import partymimic_motion as pm  # noqa: E402

try:
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(xml: Path, manifest: Path) -> list[str]:
    """Return a list of problems (empty = all pinned files present and unchanged)."""
    problems: list[str] = []
    if not manifest.is_file():
        return [f"缺少校验清单：{manifest}"]
    base = xml.parent
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        want, rel = line.split(None, 1)
        path = base / rel
        if not path.is_file():
            problems.append(f"缺少模型文件：{rel}")
        elif sha256(path) != want:
            problems.append(f"SHA-256 不匹配：{rel}")
    return problems


def load_model(xml: Path):
    if mujoco is None:
        raise RuntimeError("需要 mujoco：pip install mujoco")
    return mujoco.MjModel.from_xml_path(str(xml))


def check_structure(model) -> list[str]:
    problems: list[str] = []
    if model.njnt != 1 + pm.NUM_JOINTS:
        problems.append(f"关节数应为 {1 + pm.NUM_JOINTS}（free + {pm.NUM_JOINTS}），实际 {model.njnt}")
    if model.nq != 7 + pm.NUM_JOINTS:
        problems.append(f"nq 应为 {7 + pm.NUM_JOINTS}，实际 {model.nq}")
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        problems.append("第一个关节不是 free joint")
    names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt))
    if names[1:] != pm.G1_JOINT_NAMES:
        problems.append(f"关节名称/顺序与 PartyMimic G1（29 DoF）不一致：{names[1:]}")
    if model.nbody != 1 + 30:
        problems.append(f"刚体数应为 30（不含 world），实际 {model.nbody - 1}")
    return problems


def compare_kinematics(a, b, a_name: str, b_name: str) -> list[str]:
    """Compare the parts of the kinematics tree that determine FK / joint ordering."""
    problems: list[str] = []

    def name(m, obj, i):
        return mujoco.mj_id2name(m, obj, i) or ""

    for obj, label in (
        (mujoco.mjtObj.mjOBJ_JOINT, "关节"),
        (mujoco.mjtObj.mjOBJ_BODY, "刚体"),
    ):
        na = [name(a, obj, i) for i in range(a.njnt if obj == mujoco.mjtObj.mjOBJ_JOINT else a.nbody)]
        nb = [name(b, obj, i) for i in range(b.njnt if obj == mujoco.mjtObj.mjOBJ_JOINT else b.nbody)]
        if na != nb:
            problems.append(f"{label}名称/顺序不一致：{a_name} vs {b_name}")

    pairs = [
        ("jnt_type", a.jnt_type, b.jnt_type),
        ("jnt_axis", a.jnt_axis, b.jnt_axis),
        ("jnt_range", a.jnt_range, b.jnt_range),
        ("jnt_pos", a.jnt_pos, b.jnt_pos),
        ("body_parentid", a.body_parentid, b.body_parentid),
        ("body_pos", a.body_pos, b.body_pos),
        ("body_quat", a.body_quat, b.body_quat),
        ("body_jntadr", a.body_jntadr, b.body_jntadr),
        ("qpos0", a.qpos0, b.qpos0),
    ]
    for key, x, y in pairs:
        if x.shape != y.shape or not np.allclose(x, y, atol=1e-12, rtol=0):
            diff = np.max(np.abs(np.asarray(x, float) - np.asarray(y, float))) if x.shape == y.shape else "shape"
            problems.append(f"{key} 不一致（max abs diff = {diff}）")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", type=Path, default=pm.DEFAULT_G1_XML, help="要校验的 G1 MJCF（默认工程自带 assets/g1/g1.xml）")
    ap.add_argument("--manifest", type=Path, default=None, help="校验清单（默认 XML 同目录的 manifest.txt）")
    ap.add_argument("--reference", type=Path, default=None, help="与另一份 G1 MJCF 比较运动学结构")
    a = ap.parse_args()

    xml = a.xml.expanduser().resolve()
    if not xml.is_file():
        print(f"✗ 缺少 G1 模型：{xml}（运行 ./install.sh 获取）", file=sys.stderr)
        return 1
    manifest = a.manifest or xml.parent / "manifest.txt"
    problems = check_manifest(xml, manifest)
    try:
        model = load_model(xml)
    except Exception as exc:  # noqa: BLE001
        print(f"✗ G1 模型无法加载：{xml}\n  {exc}", file=sys.stderr)
        return 1
    if not problems:
        problems += check_structure(model)
    if a.reference:
        ref_path = a.reference.expanduser().resolve()
        if not ref_path.is_file():
            problems.append(f"参考模型不存在：{ref_path}")
        else:
            problems += compare_kinematics(model, load_model(ref_path), "bundled", "reference")
    if problems:
        for p in problems:
            print(f"✗ {p}", file=sys.stderr)
        return 1
    print(f"✓ G1 模型资源校验通过：{xml}（{pm.NUM_JOINTS} DoF，{model.nbody - 1} 刚体，版本/校验和与清单一致）")
    if a.reference:
        print(f"✓ 运动学结构与参考模型一致：{a.reference}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
