"""播放器/裁剪器（需要图形显示；无 DISPLAY 时跳过）。"""
import argparse
import importlib.util
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from video2robot.robot import partymimic_motion as pm  # noqa: E402
from test_partymimic_motion import synthetic_pkl  # noqa: E402

HAS_DISPLAY = bool(os.environ.get("DISPLAY"))


def load_player_module():
    spec = importlib.util.spec_from_file_location("partymimic_player", ROOT / "scripts/partymimic_player.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_args(npz, **kw):
    d = dict(input=Path(npz), model_xml=None, output=None, overwrite=False, no_padded=False, no_verify=True, root_body_index=0,
             speed=1.0, start_paused=True, no_loop=True, auto_ground_align=False, no_controller=False, controller_topmost=False)
    d.update(kw)
    return argparse.Namespace(**d)


@unittest.skipUnless(HAS_DISPLAY, "no DISPLAY")
class PlayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        (cls.dir / "s").mkdir()
        synthetic_pkl(cls.dir / "s/robot_motion.pkl")
        cls.res = pm.convert_pkl(cls.dir / "s/robot_motion.pkl", cls.dir / "m/s/s.npz", verify=False, log=lambda *_: None)
        cls.mod = load_player_module()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def player(self, **kw):
        args = make_args(self.res.npz, **kw)
        return self.mod.MotionPlayer(self.mod.MotionData(args.input, args), args)

    def test_model_pose_matches_npz(self):
        """播放器写入 qpos 后，MuJoCo 的 FK 与 NPZ 中保存的 body_pos_w / body_quat_w 一致。"""
        p = self.player()
        f = p.motion.data
        names = [str(n) for n in f["body_names"]]
        for fr in (0, 40, p.motion.num_frames - 1):
            p._set_frame(fr)
            for b in ("pelvis", "left_ankle_roll_link", "right_wrist_yaw_link"):
                i = names.index(b)
                bid = p.model.body(b).id
                np.testing.assert_allclose(p.data.xpos[bid], f["body_pos_w"][fr, i], atol=2e-5)

    def test_keyboard_crop_and_save_never_overwrites(self):
        p = self.player()
        p.output_path = self.dir / "m/kb/s_crop/s_crop.npz"
        p.padded_path = self.dir / "m/kb/s_crop_padded/s_crop_padded.npz"
        k = p.key_callback
        k(ord("R")); k(262); k(262)               # step right twice
        self.assertEqual(p.frame, 2)
        k(ord("D")); k(ord("I"))                  # +10 -> frame 12, start
        k(ord("D")); k(ord("D")); k(ord("O"))     # frame 32, end
        self.assertEqual((p.crop_start, p.crop_end), (12, 32))
        k(ord("]")); self.assertGreater(p.speed, 1.0)
        k(ord("[")); k(ord("["))
        orig = pm.sha256(self.res.npz)
        k(ord("S")); k(ord("S"))                  # saves twice -> second gets a unique name
        outs = sorted(p.output_path.parent.parent.glob("s_crop*/s_crop*.npz"))
        names = sorted(o.parent.name for o in outs if "padded" not in o.parent.name)
        self.assertEqual(names, ["s_crop", "s_crop_2"])
        self.assertEqual(pm.sha256(self.res.npz), orig)
        c = pm.load_npz_fields(p.output_path)
        self.assertTrue(p.padded_path.exists())
        self.assertEqual(pm.validate_fields(c), 21)
        self.assertEqual(c["crop_range"].tolist(), [12, 32])
        # reversed start/end are normalised
        k(ord("C")); self.assertIsNone(p.crop_start)
        p.crop_start, p.crop_end = 40, 30
        p.args.output = p.output_path = self.dir / "m/rev/rev.npz"
        p.padded_path = self.dir / "m/rev_padded/rev_padded.npz"
        p._save_crop()
        self.assertEqual(pm.frame_count(pm.load_npz_fields(p.args.output)), 11)

    def test_controller_widgets(self):
        p = self.player()
        from tkinter import messagebox
        c = self.mod.FloatingController(p)
        try:
            c.process_events()
            c._step(5); self.assertEqual(p.frame, 5)
            c._jump(p.motion.num_frames - 1); self.assertEqual(p.frame, p.motion.num_frames - 1)
            c._set_speed(0.5); self.assertEqual(p.speed, 0.5)
            c._toggle_play(); self.assertTrue(p.playing); c._toggle_play(); self.assertFalse(p.playing)
            c.frame_var.set(30); c._seek_from_scale(); self.assertEqual(p.frame, 30)
            c._set_crop_start(); c._jump(60); c._set_crop_end()
            c.refresh(); self.assertIn("[30, 60]", c.crop_var.get())
            shown = {}
            messagebox.showinfo = lambda *a, **k: shown.setdefault("ok", a)
            messagebox.showerror = lambda *a, **k: shown.setdefault("err", a)
            c._save()
            self.assertIn("ok", shown, shown)
            self.assertEqual(pm.frame_count(pm.load_npz_fields(p.last_saved)), 31)
        finally:
            c.close()

    def test_viewer_loop_with_scripted_keys(self):
        """真实 MuJoCo 查看器循环 + 浮动控制器，由另一线程（如同查看器线程）发送按键。"""
        p = self.player(no_controller=False, start_paused=False, no_verify=False)
        p.output_path = self.dir / "m/viewer/viewer.npz"
        p.padded_path = self.dir / "m/viewer_padded/viewer_padded.npz"

        def script():
            time.sleep(2.0)
            for key in (32,):                     # pause
                p.key_callback(key)
            p.key_callback(268); p.key_callback(ord("D")); p.key_callback(ord("I"))
            p.key_callback(ord("D")); p.key_callback(ord("D")); p.key_callback(ord("O"))
            p.key_callback(ord("S"))
            time.sleep(0.3)
            p.key_callback(256)

        t = threading.Thread(target=script, daemon=True)
        t.start()
        p.run()
        t.join(5)
        self.assertTrue(p.output_path.exists())
        self.assertEqual(pm.frame_count(pm.load_npz_fields(p.output_path)), 21)
        self.assertEqual(pm.frame_count(pm.load_npz_fields(p.padded_path)), 21 + 2 * pm.PAD_FRAMES)


if __name__ == "__main__":
    unittest.main()
