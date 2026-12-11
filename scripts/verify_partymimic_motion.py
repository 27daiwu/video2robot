#!/usr/bin/env python3
"""用当前 PartyMimic 工程的原生加载器（partymimic.motion.MotionLib.from_dir）读取动作目录。

由 video2robot.sh（generate / crop / verify）内部调用，必须用 PartyMimic 的 venv 解释器运行。
只读：不修改 PartyMimic，不训练。始终使用 $PARTYMIMIC_ROOT（默认当前 PartyMimic 工程）；
拒绝历史归档目录（路径含 archive）。
"""
import argparse
import os
import sys
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parents[1].parent / "PartyMimic"   # sibling of this repository
ROOT = Path(os.environ.get("PARTYMIMIC_ROOT") or _DEFAULT_ROOT).expanduser().resolve()
if "archive" in ROOT.name.lower():
    sys.exit(f"错误：PARTYMIMIC_ROOT 指向归档目录（{ROOT}），请使用当前 PartyMimic 工程。")
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("motion_dirs", nargs="+", help="含 *.npz 的目录（如 <项目>/partymimic/<名称>_padded）")
    ap.add_argument("--robot", default="g1mj", help="PartyMimic 机器人配置（g1 / g1mj）")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    import torch
    import partymimic.motion as motion_mod
    from partymimic.kinematics import Kinematics
    from partymimic.robot import get_robot

    if not Path(motion_mod.__file__).resolve().is_relative_to(ROOT):
        print(f"错误：加载到的 PartyMimic 不在 {ROOT}：{motion_mod.__file__}", file=sys.stderr)
        return 1
    robot = get_robot(a.robot)
    kin = Kinematics(robot, a.device)
    print(f"[PartyMimic 原生加载器] {motion_mod.__file__}  robot={a.robot}")
    for d in a.motion_dirs:
        lib = motion_mod.MotionLib.from_dir(d, robot, kin, a.device)
        if lib.num_frames == 0 or not lib.names:
            print(f"错误：{d} 中没有 PartyMimic 可读取的动作", file=sys.stderr)
            return 1
        bad = [n for n in ("root_p", "root_R", "root_v", "root_w", "q", "qd", "body_p", "body_R", "body_v", "body_w")
               if not bool(torch.isfinite(getattr(lib, n)).all())]
        if bad:
            print(f"错误：{d} 加载后的字段含非有限值：{bad}", file=sys.stderr)
            return 1
        goal = lib.goal(lib.clip_start.clone(), 5)  # 与训练循环相同的 goal 查询
        print(f"  OK {d}")
        print(f"     clips={lib.names} clip_len={lib.clip_len.tolist()} "
              f"duration={[round(n / 50, 2) for n in lib.clip_len.tolist()]} s  goal(K=5)={tuple(goal.shape)}")
        print(f"     root z [{float(lib.root_p[:, 2].min()):.3f}, {float(lib.root_p[:, 2].max()):.3f}] m  "
              f"max|qd|={float(lib.qd.abs().max()):.2f} rad/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
