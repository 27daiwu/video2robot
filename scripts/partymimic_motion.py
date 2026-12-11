#!/usr/bin/env python3
"""PartyMimic 原生动作格式：转换 / 裁剪 / 信息（无需 SuperMimic）。内部脚本，用户入口是 ./video2robot.sh。

  convert  robot_motion.pkl -> <out_dir>/<name>/<name>.npz  (+ <out_dir>/<name>_padded/<name>_padded.npz)
  crop     <name>.npz -> 无 GUI 裁剪（同步所有逐帧字段并重算速度），不覆盖原始文件
  info     打印 NPZ 字段与时长

在 gmr conda 环境（含 mujoco）中运行。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from video2robot.robot import partymimic_motion as pm  # noqa: E402


def cmd_convert(a: argparse.Namespace) -> int:
    out_dir = Path(a.out_dir).expanduser().resolve()
    name = a.name or Path(a.input).resolve().parent.name
    npz = out_dir / name / f"{name}.npz"
    padded = None if a.no_padded else out_dir / f"{name}_padded" / f"{name}_padded.npz"
    r = pm.convert_pkl(a.input, npz, padded_npz=padded, ground_align=not a.no_ground_align,
                       overwrite=a.overwrite, model_xml=a.model_xml, trim=a.trim, verify=not a.no_verify)
    print(f"PartyMimic NPZ：{r.npz}  ({r.frames} 帧, {r.frames / pm.PARTYMIMIC_FPS:.2f} s)")
    if r.padded_npz:
        print(f"PartyMimic 训练用 padded NPZ：{r.padded_npz}")
    return 0


def cmd_crop(a: argparse.Namespace) -> int:
    src = Path(a.input).expanduser().resolve()
    T = pm.frame_count(pm.load_npz_fields(src))
    if a.start is None and a.end is None and a.start_time is None and a.end_time is None:
        raise SystemExit("错误：请至少指定 --start/--end（帧）或 --start-time/--end-time（秒）")
    fps = pm.PARTYMIMIC_FPS
    start = a.start if a.start is not None else (round(a.start_time * fps) if a.start_time is not None else 0)
    end = a.end if a.end is not None else (round(a.end_time * fps) if a.end_time is not None else T - 1)
    out, padded = pm.default_crop_paths(src)
    if a.output:
        out = Path(a.output).expanduser().resolve()
        padded = out.parent.parent / f"{out.stem}_padded" / f"{out.stem}_padded.npz"
    pm.save_cropped(src, out, start, end, padded_npz=None if a.no_padded else padded,
                    overwrite=a.overwrite, model_xml=a.model_xml, verify=not a.no_verify)
    return 0


def cmd_info(a: argparse.Namespace) -> int:
    f = pm.load_npz_fields(a.input)
    T = pm.validate_fields(f, label=a.input)
    print(f"{a.input}: {T} 帧 @ {float(f['fps'][0]):g} Hz = {T / float(f['fps'][0]):.3f} s")
    for k, v in f.items():
        print(f"  {k:18s} shape={np.asarray(v).shape!s:14s} dtype={np.asarray(v).dtype}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="PKL -> PartyMimic NPZ")
    c.add_argument("--input", required=True, help="robot_motion.pkl")
    c.add_argument("--out-dir", required=True, help="输出根目录（其下 <name>/<name>.npz）")
    c.add_argument("--name", default=None, help="动作名，默认取 PKL 所在目录名")
    c.add_argument("--no-padded", action="store_true", help="不生成 1 s 首尾保持的 padded 训练片段")
    c.add_argument("--no-ground-align", action="store_true", help="不做根部 Z 地面对齐")
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--trim", default="auto", help="剔除开头 N 帧；auto = 内置异常首帧检测（与 PartyMimic 原检测器同阈值）；0 = 不剔除")
    c.add_argument("--no-verify", action="store_true", help="不调用 PartyMimic 原生加载器校验")
    c.add_argument("--model-xml", default=None)
    c.set_defaults(func=cmd_convert)

    k = sub.add_parser("crop", help="无 GUI 裁剪 NPZ（帧号含首尾）")
    k.add_argument("--input", required=True)
    k.add_argument("--start", type=int, default=None)
    k.add_argument("--end", type=int, default=None, help="终点帧（包含）")
    k.add_argument("--start-time", type=float, default=None)
    k.add_argument("--end-time", type=float, default=None)
    k.add_argument("--output", default=None, help="默认 <父目录>/<名称>_crop/<名称>_crop.npz")
    k.add_argument("--no-padded", action="store_true")
    k.add_argument("--overwrite", action="store_true")
    k.add_argument("--no-verify", action="store_true", help="不调用 PartyMimic 原生加载器校验")
    k.add_argument("--model-xml", default=None)
    k.set_defaults(func=cmd_crop)

    i = sub.add_parser("info", help="校验并打印 NPZ 信息")
    i.add_argument("input")
    i.set_defaults(func=cmd_info)
    a = p.parse_args()
    try:
        return a.func(a)
    except (FileExistsError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
