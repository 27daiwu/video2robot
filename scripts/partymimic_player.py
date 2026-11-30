#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PartyMimic NPZ 动作播放器 + 裁剪器（MuJoCo 版）

由 npz_player_cropper_gui.py 改造，直接读取 PartyMimic 原生训练格式
（video2robot.sh 生成的 <名称>.npz / <名称>_padded.npz，与 PartyMimic MotionLib.load_npz 相同）：
    根位置 = body_pos_w[:, 0]、根姿态 = body_quat_w[:, 0]（wxyz，第 0 个刚体为 pelvis）、
    joint_pos（G1 29 关节，按 NPZ 内 joint_names 映射）、fps（50 Hz）。

功能：
  * MuJoCo 播放 / 暂停 / 调速 / 逐帧 / 进度条拖动 / 循环
  * 设置起止帧（含首尾），裁剪后保存为新 NPZ，**不覆盖原始动作**
  * 裁剪同步切片所有逐帧字段，并按 PartyMimic 约定重算 joint_vel、body_lin_vel_w、
    body_ang_vel_w 与全部刚体位姿（fps、根部 Z 偏移等元数据保持，记录 crop_source / crop_range）
  * 默认同时写出 1 s 首尾保持的 padded 训练片段（PartyMimic 训练用）；--no-padded 关闭
  * 输出为未压缩 NPZ（C++/cnpy 兼容）

内部脚本，用户入口是 ./video2robot.sh preview|crop <视频|项目|npz>。

快捷键：
    Space       播放/暂停
    Left/Right  前一帧/后一帧
    A / D       后退/前进 10 帧
    J / L       后退/前进 1 秒
    [ / ]       降低/提高播放速度
    I / O       将当前帧设为裁剪起点 / 终点（包含当前帧）
    C           清除裁剪区间
    S           保存裁剪后的 NPZ
    R           回到第 0 帧
    Home/End    跳到首帧/末帧
    H           打印帮助
    Esc         退出
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from video2robot.robot import partymimic_motion as pm

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except ImportError:
    tk = None
    ttk = None
    messagebox = None

try:
    import mujoco
    import mujoco.viewer
except ImportError as exc:
    raise SystemExit("未安装 mujoco。请执行：pip install mujoco glfw") from exc


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.asarray(q)[[3, 0, 1, 2]]


def normalize_quaternion_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).copy()
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


class MotionData:
    """一个 PartyMimic NPZ。root = 第 ``root_body_index`` 个刚体（默认 0 = pelvis，同 PartyMimic load_npz）。"""

    def __init__(self, path: Path, args: argparse.Namespace):
        self.path = path
        self.data = pm.load_npz_fields(path)
        try:
            self.num_frames = pm.validate_fields(self.data, label=str(path))
        except ValueError as exc:
            raise ValueError(
                f"{exc}\n该文件不是 PartyMimic 原生 NPZ（需由 video2robot.sh 生成，"
                "含 fps/joint_pos/body_pos_w/body_quat_w 等字段）。"
            ) from exc

        self.joint_key = "joint_pos"
        self.joint_pos = np.asarray(self.data["joint_pos"], dtype=np.float64)
        self.num_joints = int(self.joint_pos.shape[1])
        self.root_body_index = args.root_body_index
        nb = self.data["body_pos_w"].shape[1]
        if not 0 <= self.root_body_index < nb:
            raise ValueError(f"--root-body-index={self.root_body_index} 超出刚体范围 [0, {nb - 1}]")
        self.root_pos_key, self.root_quat_key = "body_pos_w", "body_quat_w"
        self.root_pos = np.asarray(self.data["body_pos_w"][:, self.root_body_index], dtype=np.float64)
        self.root_quat = np.asarray(self.data["body_quat_w"][:, self.root_body_index], dtype=np.float64)
        self.fps = float(np.asarray(self.data["fps"]).reshape(-1)[0])
        self.frame_dt = 1.0 / self.fps

    def print_summary(self) -> None:
        names = [str(n) for n in np.asarray(self.data["body_names"]).reshape(-1)]
        print("\n========== PartyMimic NPZ 信息 ==========")
        print(f"文件       : {self.path}")
        print(f"总帧数     : {self.num_frames}")
        print(f"关节数     : {self.num_joints}")
        print(f"帧率       : {self.fps:.6g} FPS")
        print(f"时长       : {self.num_frames / self.fps:.3f} s")
        print(f"根刚体     : [{self.root_body_index}] {names[self.root_body_index]}")
        if "root_z_offset_m" in self.data:
            print(f"根部 Z 偏移: {float(np.asarray(self.data['root_z_offset_m']).reshape(-1)[0]):.4f} m")
        if "crop_range" in self.data:
            print(f"裁剪来源   : {self.data.get('crop_source')} 帧 {self.data['crop_range'].tolist()}")
        print("\n全部字段：")
        for key, value in self.data.items():
            print(f"  {key:20s} shape={np.asarray(value).shape!s:18s} dtype={np.asarray(value).dtype}")
        print("=========================================\n")

    def crop(self, start: int, end_inclusive: int, model) -> dict[str, np.ndarray]:
        """裁剪 [start, end_inclusive]：同步所有逐帧字段并重算速度/刚体状态（见 partymimic_motion.crop_fields）。"""
        return pm.crop_fields(self.data, start, end_inclusive, model)


class FloatingController:
    """独立浮动控制窗口。

    不启动 Tk mainloop，而是在 MuJoCo 主循环中调用 update()，保证所有
    MotionPlayer 状态修改均发生在同一线程，避免快速点击造成并发崩溃。
    """

    def __init__(self, player: "MotionPlayer"):
        if tk is None or ttk is None:
            raise RuntimeError(
                "系统缺少 tkinter。Ubuntu 可执行：sudo apt install python3-tk"
            )

        self.player = player
        self.closed = False
        self.dragging = False
        self.updating_scale = False

        self.root = tk.Tk()
        self.root.title("PartyMimic Motion Controller")
        self.root.geometry("820x310")
        self.root.minsize(700, 290)
        self.root.attributes("-topmost", bool(player.args.controller_topmost))
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.frame_var = tk.IntVar(value=0)
        self.status_var = tk.StringVar(value="暂停")
        self.time_var = tk.StringVar(value="0.000 s")
        self.speed_var = tk.StringVar(value=f"{player.speed:.2f}x")
        self.crop_var = tk.StringVar(value="裁剪区间：未设置")

        self._build_widgets()
        self.refresh(force=True)

    def _build_widgets(self) -> None:
        root = self.root
        root.columnconfigure(0, weight=1)

        info = ttk.Frame(root, padding=(10, 8, 10, 2))
        info.grid(row=0, column=0, sticky="ew")
        info.columnconfigure(1, weight=1)

        ttk.Label(info, textvariable=self.status_var, width=8).grid(row=0, column=0)
        ttk.Label(info, textvariable=self.time_var, anchor="center").grid(
            row=0, column=1, sticky="ew"
        )
        ttk.Label(info, textvariable=self.speed_var, width=10).grid(row=0, column=2)

        self.scale = ttk.Scale(
            root,
            from_=0,
            to=max(0, self.player.motion.num_frames - 1),
            orient="horizontal",
            variable=self.frame_var,
            command=self._on_scale_move,
        )
        self.scale.grid(row=1, column=0, padx=12, pady=(4, 0), sticky="ew")
        self.scale.bind("<ButtonPress-1>", self._on_drag_start)
        self.scale.bind("<ButtonRelease-1>", self._on_drag_end)

        self.frame_label = ttk.Label(root, anchor="center")
        self.frame_label.grid(row=2, column=0, padx=10, pady=(2, 7), sticky="ew")

        controls = ttk.Frame(root, padding=(10, 0, 10, 4))
        controls.grid(row=3, column=0, sticky="ew")
        for i in range(9):
            controls.columnconfigure(i, weight=1)

        ttk.Button(controls, text="|< 首帧", command=lambda: self._jump(0)).grid(row=0, column=0, padx=2, sticky="ew")
        ttk.Button(controls, text="-1 秒", command=lambda: self._step(-round(self.player.motion.fps))).grid(row=0, column=1, padx=2, sticky="ew")
        ttk.Button(controls, text="-10 帧", command=lambda: self._step(-10)).grid(row=0, column=2, padx=2, sticky="ew")
        ttk.Button(controls, text="< 前一帧", command=lambda: self._step(-1)).grid(row=0, column=3, padx=2, sticky="ew")
        self.play_button = ttk.Button(controls, text="▶ 播放", command=self._toggle_play)
        self.play_button.grid(row=0, column=4, padx=4, sticky="ew")
        ttk.Button(controls, text="后一帧 >", command=lambda: self._step(1)).grid(row=0, column=5, padx=2, sticky="ew")
        ttk.Button(controls, text="+10 帧", command=lambda: self._step(10)).grid(row=0, column=6, padx=2, sticky="ew")
        ttk.Button(controls, text="+1 秒", command=lambda: self._step(round(self.player.motion.fps))).grid(row=0, column=7, padx=2, sticky="ew")
        ttk.Button(controls, text="末帧 >|", command=lambda: self._jump(self.player.motion.num_frames - 1)).grid(row=0, column=8, padx=2, sticky="ew")

        speed = ttk.Frame(root, padding=(10, 4, 10, 4))
        speed.grid(row=4, column=0, sticky="ew")
        speed.columnconfigure(6, weight=1)
        ttk.Label(speed, text="速度").grid(row=0, column=0, padx=(0, 5))
        for col, value in enumerate((0.25, 0.5, 1.0, 1.5, 2.0, 4.0), start=1):
            ttk.Button(
                speed,
                text=f"{value:g}x",
                command=lambda v=value: self._set_speed(v),
                width=6,
            ).grid(row=0, column=col, padx=2)

        crop = ttk.LabelFrame(root, text="裁剪", padding=(8, 6))
        crop.grid(row=5, column=0, padx=10, pady=(2, 8), sticky="ew")
        crop.columnconfigure(5, weight=1)
        ttk.Button(crop, text="设为起点 I", command=self._set_crop_start).grid(row=0, column=0, padx=2)
        ttk.Button(crop, text="设为终点 O", command=self._set_crop_end).grid(row=0, column=1, padx=2)
        ttk.Button(crop, text="清除 C", command=self._clear_crop).grid(row=0, column=2, padx=2)
        ttk.Button(crop, text="保存 S", command=self._save).grid(row=0, column=3, padx=2)
        ttk.Label(crop, textvariable=self.crop_var, anchor="center").grid(row=0, column=5, padx=8, sticky="ew")
        ttk.Button(crop, text="退出", command=self._exit).grid(row=0, column=6, padx=2)

    def _on_drag_start(self, _event: Any) -> None:
        self.dragging = True
        self.player.playing = False
        self.player.accumulator = 0.0

    def _on_drag_end(self, _event: Any) -> None:
        self.dragging = False
        self._seek_from_scale()

    def _on_scale_move(self, _value: str) -> None:
        if self.updating_scale:
            return
        # 拖动过程中实时预览；所有回调都由主线程 root.update() 触发。
        self._seek_from_scale()

    def _seek_from_scale(self) -> None:
        frame = int(round(float(self.frame_var.get())))
        self.player.playing = False
        self.player.accumulator = 0.0
        self.player._set_frame(frame)

    def _toggle_play(self) -> None:
        self.player.playing = not self.player.playing
        self.player.accumulator = 0.0

    def _step(self, delta: int) -> None:
        self.player.playing = False
        self.player.accumulator = 0.0
        self.player._set_frame(self.player.frame + delta)

    def _jump(self, frame: int) -> None:
        self.player.playing = False
        self.player.accumulator = 0.0
        self.player._set_frame(frame)

    def _set_speed(self, value: float) -> None:
        self.player.speed = max(0.05, min(8.0, float(value)))

    def _set_crop_start(self) -> None:
        self.player.crop_start = self.player.frame

    def _set_crop_end(self) -> None:
        self.player.crop_end = self.player.frame

    def _clear_crop(self) -> None:
        self.player.crop_start = None
        self.player.crop_end = None

    def _save(self) -> None:
        try:
            self.player._save_crop()
            if messagebox is not None:
                note = "（同时已生成 padded 训练片段）" if not self.player.args.no_padded else ""
                messagebox.showinfo("保存成功", f"已保存到：\n{self.player.last_saved}{note}", parent=self.root)
        except Exception as exc:
            title = "已保存，但校验失败" if isinstance(exc, pm.VerificationError) else "保存失败"
            if messagebox is not None:
                messagebox.showerror(title, str(exc), parent=self.root)
            else:
                print(f"\n保存失败：{exc}", file=sys.stderr)

    def _exit(self) -> None:
        self.player.exit_requested = True
        self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def process_events(self) -> bool:
        if self.closed:
            return False
        try:
            self.root.update_idletasks()
            self.root.update()
            return True
        except tk.TclError:
            self.closed = True
            return False

    def refresh(self, force: bool = False) -> None:
        if self.closed:
            return

        player = self.player
        if not self.dragging or force:
            self.updating_scale = True
            try:
                self.frame_var.set(player.frame)
            finally:
                self.updating_scale = False

        state = "播放中" if player.playing else "已暂停"
        self.status_var.set(state)
        self.play_button.configure(text="⏸ 暂停" if player.playing else "▶ 播放")
        self.time_var.set(
            f"{player.frame / player.motion.fps:.3f} s / "
            f"{(player.motion.num_frames - 1) / player.motion.fps:.3f} s"
        )
        self.speed_var.set(f"{player.speed:.2f}x")
        self.frame_label.configure(
            text=f"frame {player.frame} / {player.motion.num_frames - 1}"
        )

        start = "-" if player.crop_start is None else str(player.crop_start)
        end = "-" if player.crop_end is None else str(player.crop_end)
        if player.crop_start is not None and player.crop_end is not None:
            lo, hi = sorted((player.crop_start, player.crop_end))
            duration = (hi - lo + 1) / player.motion.fps
            self.crop_var.set(f"裁剪区间：[{lo}, {hi}]，{duration:.3f} s")
        else:
            self.crop_var.set(f"裁剪区间：[{start}, {end}]")


class MotionPlayer:
    def __init__(self, motion: MotionData, args: argparse.Namespace):
        self.motion = motion
        self.args = args

        self.model_xml = pm.resolve_model_xml(args.model_xml)
        print(f"MuJoCo 模型：{self.model_xml}")
        self.model = self._load_model_with_scene(self.model_xml)
        self.data = mujoco.MjData(self.model)
        self.z_offset = 0.0  # 默认直接显示数据真实高度（PartyMimic NPZ 已做地面对齐）

        self.frame = 0
        self.playing = not args.start_paused
        self.speed = float(args.speed)
        self.loop = not args.no_loop
        self.crop_start: int | None = None
        self.crop_end: int | None = None
        self.exit_requested = False
        self.last_wall_time = time.perf_counter()
        self.accumulator = 0.0
        self.controller: FloatingController | None = None

        self.free_joint_qpos_adr = self._find_free_joint_qpos_address()
        self.joint_qpos_addresses = self._build_joint_qpos_mapping()

        if args.output is not None:
            self.output_path = args.output.expanduser().resolve()
            self.padded_path = (
                self.output_path.parent.parent / f"{self.output_path.stem}_padded" / f"{self.output_path.stem}_padded.npz"
            )
        else:
            self.output_path, self.padded_path = pm.default_crop_paths(motion.path)
        if self.output_path == motion.path.resolve():
            raise ValueError("裁剪输出路径不能与原始 NPZ 相同")
        self.last_saved: Path | None = None

    @staticmethod
    def _load_model_with_scene(xml_path: Path) -> "mujoco.MjModel":
        """加载模型，并补充天空盒、棋盘格地面和灯光（若模型本身没有）。"""
        spec = mujoco.MjSpec.from_file(str(xml_path))
        has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms)
        has_skybox = any(t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for t in spec.textures)

        if not has_skybox:
            spec.add_texture(
                name="_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                rgb1=[0.3, 0.5, 0.7], rgb2=[0.0, 0.0, 0.0], width=512, height=3072,
            )
        if not has_plane:
            spec.add_texture(
                name="_groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                mark=mujoco.mjtMark.mjMARK_EDGE,
                rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                width=300, height=300,
            )
            mat = spec.add_material(name="_groundplane")
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "_groundplane"
            mat.texuniform = True
            mat.texrepeat = [5, 5]
            mat.reflectance = 0.2
            spec.worldbody.add_geom(
                name="_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[0, 0, 0.05], material="_groundplane",
                pos=[0, 0, 0], contype=1, conaffinity=1,
            )
        if not any(True for _ in spec.lights):
            spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
        return spec.compile()

    def _lowest_point_z(self) -> float:
        """当前姿态下，所有非地面几何体的最低点 z。"""
        m, d = self.model, self.data
        lowest = np.inf
        for gid in range(m.ngeom):
            gtype = m.geom_type[gid]
            if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0:
                continue
            pos = d.geom_xpos[gid]
            rot = d.geom_xmat[gid].reshape(3, 3)
            size = m.geom_size[gid]
            if gtype == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[gid]
                adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                v = m.mesh_vert[adr : adr + n]
                z = float((v @ rot.T)[:, 2].min() + pos[2])
            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                z = pos[2] - size[0]
            elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                z = pos[2] - abs(rot[2, 2]) * size[1] - size[0]
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                z = pos[2] - abs(rot[2, 2]) * size[1] - size[0] * math.sqrt(max(0.0, 1 - rot[2, 2] ** 2))
            elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
                z = pos[2] - float(np.abs(rot[2, :]) @ size[:3])
            else:
                z = pos[2] - m.geom_rbound[gid]
            lowest = min(lowest, z)
        return float(lowest)

    def _compute_ground_offset(self) -> None:
        """以第 0 帧最低点对齐到 z=0，使机器人起始站在平地上。"""
        if self.free_joint_qpos_adr is None or self.motion.root_pos is None:
            return
        self.z_offset = 0.0
        step = max(1, self.motion.num_frames // 300)
        lows = []
        for f in range(0, self.motion.num_frames, step):
            self.frame = f
            self._apply_frame_to_model()
            lows.append(self._lowest_point_z())
        lows = [x for x in lows if np.isfinite(x)]
        if not lows:
            return
        # 以第 0 帧的最低点为基准，使起始帧脚底贴地。
        self.z_offset = -lows[0]
        print(f"地面对齐：z 偏移 {self.z_offset:+.4f} m（第 0 帧最低点对齐到 z=0）")
        self.frame = 0

    def _find_free_joint_qpos_address(self) -> int | None:
        for joint_id in range(self.model.njnt):
            if int(self.model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return int(self.model.jnt_qposadr[joint_id])
        return None

    def _build_joint_qpos_mapping(self) -> list[int]:
        raw_names = np.asarray(self.motion.data["joint_names"]).reshape(-1)
        names: list[str] | None = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_names
        ]
        print("使用 NPZ joint_names 按名称映射模型关节。")

        if names is not None:
            if len(names) != self.motion.num_joints:
                raise ValueError(
                    f"关节名称数量 {len(names)} 与 NPZ 关节数 "
                    f"{self.motion.num_joints} 不一致"
                )
            if len(set(names)) != len(names):
                raise ValueError("关节名称中存在重复项")

            addresses: list[int] = []
            for name in names:
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
                if joint_id < 0:
                    raise ValueError(f"MuJoCo 模型中不存在关节：{name}")
                jnt_type = int(self.model.jnt_type[joint_id])
                if jnt_type not in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    raise ValueError(f"关节 {name} 不是单自由度关节")
                addresses.append(int(self.model.jnt_qposadr[joint_id]))
            return addresses

        # 自动选择所有单自由度关节，按 XML 中的关节顺序。
        addresses = []
        names = []
        for joint_id in range(self.model.njnt):
            jnt_type = int(self.model.jnt_type[joint_id])
            if jnt_type in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                addresses.append(int(self.model.jnt_qposadr[joint_id]))
                name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
                )
                names.append(name or f"joint_{joint_id}")

        if len(addresses) != self.motion.num_joints:
            raise ValueError(
                "自动关节映射失败：\n"
                f"  NPZ 关节数          = {self.motion.num_joints}\n"
                f"  模型单自由度关节数  = {len(addresses)}\n"
                "请通过 --joint-names 按 NPZ 列顺序指定关节名称，"
                "多个名称使用逗号分隔。\n"
                f"模型中的单自由度关节：{names}"
            )

        print("自动关节顺序：")
        for index, name in enumerate(names):
            print(f"  [{index:02d}] {name}")
        return addresses

    def _set_frame(self, frame: int) -> None:
        self.frame = max(0, min(frame, self.motion.num_frames - 1))
        self._apply_frame_to_model()

    def _apply_frame_to_model(self) -> None:
        qpos = self.data.qpos

        if self.free_joint_qpos_adr is not None:
            adr = self.free_joint_qpos_adr

            if self.motion.root_pos is not None:
                qpos[adr : adr + 3] = self.motion.root_pos[self.frame, :3]
                qpos[adr + 2] += self.z_offset

            if self.motion.root_quat is not None:
                quat = self.motion.root_quat[self.frame, :4]  # PartyMimic NPZ: wxyz
                qpos[adr + 3 : adr + 7] = normalize_quaternion_wxyz(quat)

        joint_values = self.motion.joint_pos[self.frame]
        for qpos_adr, value in zip(self.joint_qpos_addresses, joint_values):
            qpos[qpos_adr] = float(value)

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _print_status(self) -> None:
        start = "-" if self.crop_start is None else str(self.crop_start)
        end = "-" if self.crop_end is None else str(self.crop_end)
        state = "播放" if self.playing else "暂停"
        print(
            f"\r[{state}] frame={self.frame:6d}/{self.motion.num_frames - 1:6d} "
            f"time={self.frame / self.motion.fps:8.3f}s "
            f"speed={self.speed:4.2f}x crop=[{start},{end}]      ",
            end="",
            flush=True,
        )

    def _resolve_outputs(self) -> tuple[Path, Path]:
        """输出路径；未显式 --output 且已存在时自动加 _2、_3… 后缀，绝不覆盖已有文件。"""
        out, padded = self.output_path, self.padded_path
        if self.args.overwrite or self.args.output is not None:
            return out, padded
        k = 1
        stem = out.stem
        while out.exists() or (not self.args.no_padded and padded.exists()):
            k += 1
            name = f"{stem}_{k}"
            out = out.parent.parent / name / f"{name}.npz"
            padded = out.parent.parent / f"{name}_padded" / f"{name}_padded.npz"
        return out, padded

    def _save_crop(self) -> None:
        start = self.crop_start if self.crop_start is not None else 0
        end = (
            self.crop_end
            if self.crop_end is not None
            else self.motion.num_frames - 1
        )

        if start > end:
            start, end = end, start

        out, padded = self._resolve_outputs()
        # 同步裁剪所有逐帧字段并按 PartyMimic 约定重算速度/刚体状态；未压缩 NPZ（C++/cnpy 兼容）；
        # 原始 NPZ 不被修改（save_cropped 拒绝与输入相同的输出路径）。
        pm.save_cropped(
            self.motion.path, out, start, end,
            padded_npz=None if self.args.no_padded else padded,
            overwrite=self.args.overwrite, model_xml=self.model_xml, verify=not self.args.no_verify,
        )
        self.last_saved = out
        print(
            f"\n已保存裁剪文件：{out}\n"
            f"帧范围：[ {start}, {end} ]，共 {end - start + 1} 帧，"
            f"时长 {(end - start + 1) / self.motion.fps:.3f} 秒"
        )

    def _print_help(self) -> None:
        print(
            """
快捷键：
  Space       播放/暂停
  Left/Right  前一帧/后一帧
  A / D       后退/前进 10 帧
  J / L       后退/前进 1 秒
  [ / ]       降低/提高播放速度
  I           设置裁剪起点
  O           设置裁剪终点
  C           清除裁剪区间
  S           保存裁剪 NPZ
  R           回到第 0 帧
  Home/End    跳到首帧/末帧
  H           显示帮助
  Esc         退出
"""
        )

    def key_callback(self, keycode: int) -> None:
        # GLFW 键码。
        KEY_SPACE = 32
        KEY_LEFT = 263
        KEY_RIGHT = 262
        KEY_HOME = 268
        KEY_END = 269
        KEY_ESCAPE = 256

        if keycode == KEY_SPACE:
            self.playing = not self.playing
            self.accumulator = 0.0

        elif keycode == KEY_LEFT:
            self.playing = False
            self._set_frame(self.frame - 1)

        elif keycode == KEY_RIGHT:
            self.playing = False
            self._set_frame(self.frame + 1)

        elif keycode in (ord("A"), ord("a")):
            self.playing = False
            self._set_frame(self.frame - 10)

        elif keycode in (ord("D"), ord("d")):
            self.playing = False
            self._set_frame(self.frame + 10)

        elif keycode in (ord("J"), ord("j")):
            self.playing = False
            self._set_frame(self.frame - round(self.motion.fps))

        elif keycode in (ord("L"), ord("l")):
            self.playing = False
            self._set_frame(self.frame + round(self.motion.fps))

        elif keycode in (ord("I"), ord("i")):
            self.crop_start = self.frame
            print(f"\n裁剪起点设为 frame={self.frame}")

        elif keycode in (ord("O"), ord("o")):
            self.crop_end = self.frame
            print(f"\n裁剪终点设为 frame={self.frame}")

        elif keycode in (ord("C"), ord("c")):
            self.crop_start = None
            self.crop_end = None
            print("\n已清除裁剪区间")

        elif keycode in (ord("S"), ord("s")):
            try:
                self._save_crop()
            except Exception as exc:  # 键盘线程中不能让异常终止查看器
                print(f"\n保存失败：{exc}", file=sys.stderr)

        elif keycode in (ord("R"), ord("r")):
            self.playing = False
            self._set_frame(0)

        elif keycode in (ord("H"), ord("h")):
            self._print_help()

        elif keycode in (ord("["),):
            self.speed = max(0.05, self.speed / 1.25)
            print(f"\n播放速度：{self.speed:.3f}x")

        elif keycode in (ord("]"),):
            self.speed = min(8.0, self.speed * 1.25)
            print(f"\n播放速度：{self.speed:.3f}x")

        elif keycode == KEY_HOME:
            self.playing = False
            self._set_frame(0)

        elif keycode == KEY_END:
            self.playing = False
            self._set_frame(self.motion.num_frames - 1)

        elif keycode == KEY_ESCAPE:
            self.exit_requested = True

    def run(self) -> None:
        if self.args.auto_ground_align:
            self._compute_ground_offset()
        self._set_frame(0)
        self._print_help()

        if not self.args.no_controller:
            self.controller = FloatingController(self)

        threads_before = set(threading.enumerate())
        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=self.key_callback,
            show_left_ui=True,
            show_right_ui=True,
        ) as viewer:
            # launch_passive 在 daemon 线程里跑渲染循环，并且不返回线程句柄。
            viewer_threads = [t for t in threading.enumerate() if t not in threads_before]
            if self.free_joint_qpos_adr is not None:
                adr = self.free_joint_qpos_adr
                viewer.cam.lookat[:] = self.data.qpos[adr : adr + 3]
            while viewer.is_running() and not self.exit_requested:
                if self.controller is not None:
                    self.controller.process_events()

                now = time.perf_counter()
                wall_dt = now - self.last_wall_time
                self.last_wall_time = now

                if self.playing:
                    self.accumulator += wall_dt * self.speed

                    while self.accumulator >= self.motion.frame_dt:
                        self.accumulator -= self.motion.frame_dt
                        next_frame = self.frame + 1

                        if next_frame >= self.motion.num_frames:
                            if self.loop:
                                next_frame = 0
                            else:
                                next_frame = self.motion.num_frames - 1
                                self.playing = False

                        self._set_frame(next_frame)

                        if not self.playing:
                            break

                self._apply_frame_to_model()
                viewer.sync()
                if self.controller is not None:
                    self.controller.refresh()
                self._print_status()

                # 避免主循环占满 CPU。
                time.sleep(0.001)

        # 退出段错误的根因：viewer.close() 只是请求渲染线程退出（异步）。主线程随即结束，
        # 解释器退出时 atexit 的 glfw.terminate() 与仍在销毁窗口/GL 上下文的渲染线程竞争，
        # 导致 SIGSEGV（退出码 139）。因此必须等渲染线程真正结束后再继续退出流程。
        for t in viewer_threads:
            t.join(timeout=10)
            if t.is_alive():
                print("警告：MuJoCo 渲染线程 10 s 内未退出。", file=sys.stderr)
        if self.controller is not None:
            self.controller.close()
        print("\n播放器已退出。")



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PartyMimic NPZ 动作播放器与裁剪器（MuJoCo）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="PartyMimic NPZ（<名称>.npz 或 <名称>_padded.npz）")
    parser.add_argument(
        "--model-xml", type=Path, default=None,
        help="MuJoCo G1 XML；默认使用 PartyMimic 训练所用的 mjlab G1 模型（自动查找）",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="裁剪输出 NPZ；默认 <上级目录>/<名称>_crop/<名称>_crop.npz（目录布局同 PartyMimic）",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的裁剪输出（永不覆盖输入）")
    parser.add_argument("--no-verify", action="store_true", help="保存后不调用 PartyMimic 原生加载器校验")
    parser.add_argument("--no-padded", action="store_true", help="不同时保存 1 s 首尾保持的 padded 训练片段")
    parser.add_argument("--root-body-index", type=int, default=0, help="根刚体索引（默认 0 = pelvis）")
    parser.add_argument("--speed", type=float, default=1.0, help="初始播放倍率")
    parser.add_argument("--start-paused", action="store_true", help="启动后保持暂停")
    parser.add_argument("--no-loop", action="store_true", help="播放到末尾后停止，不循环")
    parser.add_argument(
        "--auto-ground-align", action="store_true",
        help="仅显示用：把第 0 帧最低点对齐到 z=0（默认关闭，直接显示数据真实高度）",
    )
    parser.add_argument("--no-controller", action="store_true", help="不显示浮动控制器，仅用键盘")
    parser.add_argument(
        "--controller-topmost", action=argparse.BooleanOptionalAction, default=True,
        help="浮动控制器是否保持窗口置顶",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"输入 NPZ 不存在：{args.input}")
    if args.model_xml is not None and not args.model_xml.is_file():
        parser.error(f"MuJoCo XML 不存在：{args.model_xml}")
    if args.speed <= 0:
        parser.error("--speed 必须大于 0")
    if args.root_body_index < 0:
        parser.error("--root-body-index 不能为负数")
    if args.output is not None and args.output.resolve() == args.input.resolve():
        parser.error("--output 不能与 --input 相同（不覆盖原始动作）")
    return args


def main() -> int:
    args = parse_args()
    try:
        motion = MotionData(args.input, args)
        motion.print_summary()
        player = MotionPlayer(motion, args)
        player.run()
        return 0
    except KeyboardInterrupt:
        print("\n用户中断。")
        return 130
    except Exception as exc:
        print(f"\n错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
