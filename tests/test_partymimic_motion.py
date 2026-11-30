"""PartyMimic 原生格式：转换 / 裁剪 / 原生加载器读取。  运行：python -m unittest discover -s tests -v   (gmr 环境)"""
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from video2robot.robot import partymimic_motion as pm  # noqa: E402

PM_ROOT = pm.partymimic_root()
REF_PKL = Path.home() / "motion_datasets/video/kun/robot_motion.pkl"
# 可选的历史转换结果对照（kun）：只用当前工程的 results/ 或显式指定的 PARTYMIMIC_REFERENCE_RESULTS，
# 不依赖归档目录；不存在则跳过。主要的回归基准是当前 PartyMimic 工程内的 LAFAN1 数据（见 LafanReferenceTests）。
_REF = Path(os.environ.get("PARTYMIMIC_REFERENCE_RESULTS", PM_ROOT / "results"))
REF_NPZ = _REF / "kun/motions/kun/kun.npz"
REF_PADDED = _REF / "kun/motions/kun_padded/kun_padded.npz"
LAFAN_CSV = PM_ROOT / "data/lafan1_g1/dance1_subject1.csv"
LAFAN_NPZ = PM_ROOT / "data/motions/g1/lafan/dance1_subject1.npz"


def synthetic_pkl(path: Path, frames: int = 91, fps: float = 30.0) -> None:
    t = np.arange(frames) / fps
    dof = np.zeros((frames, 29))
    dof[:, 3] = 0.3 + 0.2 * np.sin(2 * np.pi * t)       # left knee
    dof[:, 9] = 0.3 + 0.2 * np.cos(2 * np.pi * t)       # right knee
    dof[:, 18] = 0.5 * np.sin(3 * np.pi * t)            # left elbow
    pos = np.stack([0.5 * t, 0.05 * np.sin(t), 0.8 + 0.01 * np.sin(5 * t)], 1)
    yaw = 0.4 * t
    rot = np.stack([np.zeros(frames), np.zeros(frames), np.sin(yaw / 2), np.cos(yaw / 2)], 1)  # xyzw
    with open(path, "wb") as f:
        pickle.dump(dict(fps=fps, robot_type="unitree_g1", num_frames=frames, root_pos=pos, root_rot=rot, dof_pos=dof), f)


class ConvertCropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.pkl = cls.dir / "synth" / "robot_motion.pkl"
        cls.pkl.parent.mkdir()
        synthetic_pkl(cls.pkl)
        cls.pkl_sha = pm.sha256(cls.pkl)
        cls.out = cls.dir / "out"
        cls.res = pm.convert_pkl(cls.pkl, cls.out / "synth/synth.npz", padded_npz=cls.out / "synth_padded/synth_padded.npz", verify=False, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_schema_and_resample(self):
        f = pm.load_npz_fields(self.res.npz)
        T = pm.validate_fields(f)
        self.assertEqual(T, int(np.floor(90 / 30 * 50 + 1e-6)) + 1)
        self.assertEqual(f["fps"].tolist(), [50.0])
        self.assertEqual(f["body_pos_w"].shape, (T, 30, 3))
        self.assertEqual(str(f["body_names"][0]), "pelvis")
        # root of the NPZ is the (ground-aligned) PKL root trajectory
        self.assertAlmostEqual(float(f["body_pos_w"][0, 0, 0]), 0.0, places=5)
        # uncompressed (compress_type=0) for cnpy
        import zipfile
        self.assertTrue(all(i.compress_type == 0 for i in zipfile.ZipFile(self.res.npz).infolist()))

    def test_source_pkl_untouched_and_no_overwrite(self):
        self.assertEqual(pm.sha256(self.pkl), self.pkl_sha)
        with self.assertRaises(FileExistsError):
            pm.convert_pkl(self.pkl, self.res.npz, verify=False, log=lambda *_: None)

    def test_padded(self):
        f, p = pm.load_npz_fields(self.res.npz), pm.load_npz_fields(self.res.padded_npz)
        T = pm.frame_count(f)
        self.assertEqual(pm.frame_count(p), T + 2 * pm.PAD_FRAMES)
        np.testing.assert_array_equal(p["joint_pos"][:pm.PAD_FRAMES], np.repeat(f["joint_pos"][:1], pm.PAD_FRAMES, 0))
        self.assertTrue((p["joint_vel"][:pm.PAD_FRAMES] == 0).all() and (p["body_lin_vel_w"][-pm.PAD_FRAMES:] == 0).all())

    def test_crop_all_per_frame_fields(self):
        f = pm.load_npz_fields(self.res.npz)
        T = pm.frame_count(f)
        # add an extra per-frame field: it must be sliced too
        f["extra_per_frame"] = np.arange(T, dtype=np.float32)
        s, e = 20, 70
        before = {k: v.copy() for k, v in f.items()}
        c = pm.crop_fields(f, s, e, pm.load_g1_model())
        n = e - s + 1
        for k in before:  # input untouched
            np.testing.assert_array_equal(f[k], before[k])
        np.testing.assert_array_equal(c["extra_per_frame"], before["extra_per_frame"][s:e + 1])
        for k in ("joint_pos", "body_pos_w", "body_quat_w", "joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            self.assertEqual(c[k].shape[0], n, k)
        np.testing.assert_allclose(c["joint_pos"], before["joint_pos"][s:e + 1], atol=0)
        # velocities recomputed with the PartyMimic convention on the cropped clip
        np.testing.assert_allclose(c["joint_vel"], np.gradient(c["joint_pos"].astype(np.float64), 0.02, axis=0), atol=2e-5)
        np.testing.assert_allclose(c["body_lin_vel_w"][:, 0], np.gradient(c["body_pos_w"][:, 0].astype(np.float64), 0.02, axis=0), atol=2e-4)
        # interior frames are identical to the original; only the new boundary frames' derivatives change
        np.testing.assert_allclose(c["joint_vel"][1:-1], before["joint_vel"][s + 1:e], atol=5e-5)
        np.testing.assert_allclose(c["body_pos_w"], before["body_pos_w"][s:e + 1], atol=2e-6)
        # metadata kept / provenance recorded
        self.assertEqual(c["fps"].tolist(), [50.0])
        self.assertEqual(c["root_z_offset_m"].tolist(), before["root_z_offset_m"].tolist())
        self.assertEqual(c["crop_range"].tolist(), [s, e])
        self.assertEqual(int(c["crop_input_frames"][0]), T)

    def test_save_cropped_roundtrip_and_guards(self):
        out, padded = pm.default_crop_paths(self.res.npz)
        self.assertEqual(out.parent.name, "synth_crop")
        self.assertEqual(out.parent.parent, self.res.npz.parent.parent)
        orig_sha = pm.sha256(self.res.npz)
        pm.save_cropped(self.res.npz, out, 10, 60, padded_npz=padded, verify=False, log=lambda *_: None)
        self.assertEqual(pm.sha256(self.res.npz), orig_sha)
        c = pm.load_npz_fields(out)
        self.assertEqual(pm.validate_fields(c), 51)
        self.assertEqual(pm.frame_count(pm.load_npz_fields(padded)), 51 + 2 * pm.PAD_FRAMES)
        with self.assertRaises(FileExistsError):
            pm.save_cropped(self.res.npz, out, 10, 60, verify=False, log=lambda *_: None)
        with self.assertRaises(ValueError):
            pm.save_cropped(self.res.npz, self.res.npz, 0, 10, overwrite=True, verify=False, log=lambda *_: None)
        with self.assertRaises(ValueError):
            pm.save_cropped(self.res.npz, self.dir / "x.npz", 5, 5, verify=False, log=lambda *_: None)  # single frame
        with self.assertRaises(ValueError):
            pm.save_cropped(self.res.npz, self.dir / "x.npz", 0, 10_000, verify=False, log=lambda *_: None)
        # a crop of a crop keeps working
        out2 = self.dir / "c2/c2.npz"
        pm.save_cropped(out, out2, 5, 30, verify=False, log=lambda *_: None)
        self.assertEqual(pm.frame_count(pm.load_npz_fields(out2)), 26)

    @unittest.skipUnless(PM_ROOT.joinpath(".venv/bin/python").exists(), "PartyMimic venv missing")
    def test_native_partymimic_loader_after_crop(self):
        """save_cropped() itself runs the native loader on the crop and its padded twin (the default)."""
        out = self.dir / "loader/lc/lc.npz"
        padded = self.dir / "loader/lc_padded/lc_padded.npz"
        logs = []
        pm.save_cropped(self.res.npz, out, 10, 60, padded_npz=padded, log=logs.append)  # verify=True by default
        text = "\n".join(logs)
        self.assertIn(str(padded.parent), text)
        self.assertIn(f"clip_len=[{51 + 2 * pm.PAD_FRAMES}]", text)
        self.assertIn("clip_len=[51]", text)
        self.assertIn(str(PM_ROOT / "src/partymimic/motion.py"), text)  # the current PartyMimic checkout, not an archive

    @unittest.skipUnless(PM_ROOT.joinpath(".venv/bin/python").exists(), "PartyMimic venv missing")
    def test_native_loader_rejects_empty_dir(self):
        empty = self.dir / "empty"
        empty.mkdir()
        with self.assertRaises(pm.VerificationError):
            pm.verify_native([empty], log=lambda *_: None)

    @unittest.skipUnless(PM_ROOT.joinpath(".venv/bin/python").exists(), "PartyMimic venv missing")
    def test_verify_script_refuses_archive_root(self):
        r = subprocess.run([str(pm.partymimic_python()), str(ROOT / "scripts/verify_partymimic_motion.py"), str(self.dir)],
                           capture_output=True, text=True, env={**os.environ, "PARTYMIMIC_ROOT": str(PM_ROOT.parent / "PartyMimic_archive")})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("归档", r.stderr + r.stdout)

    @unittest.skipUnless(PM_ROOT.joinpath(".venv/bin/python").exists(), "PartyMimic venv missing")
    def test_leading_glitch_trimmed_with_pm_detector(self):
        """A tracker-init glitch frame is dropped by PartyMimic's own detector (pmpipe.prepare), recorded, PKL untouched."""
        src = pm.load_pkl(self.pkl)
        src["dof_pos"] = src["dof_pos"].copy()
        src["dof_pos"][0, 3] += 2.0  # 2 rad in 1/30 s = 60 rad/s > 30 rad/s threshold
        gp = self.dir / "glitch/robot_motion.pkl"
        gp.parent.mkdir()
        with open(gp, "wb") as f:
            pickle.dump(src, f)
        sha = pm.sha256(gp)
        n, ev = pm.leading_glitch_trim(gp, log=lambda *_: None)
        self.assertEqual(n, 1)
        self.assertTrue(ev[0]["glitch"])
        r = pm.convert_pkl(gp, self.dir / "glitch_out/g/g.npz", verify=False, log=lambda *_: None)
        f = pm.load_npz_fields(r.npz)
        self.assertEqual(f["trimmed_leading_frames"].tolist(), [1])
        self.assertEqual(r.input_frames, 90)
        self.assertEqual(pm.sha256(gp), sha)
        clean = pm.convert_pkl(self.pkl, self.dir / "clean_out/c/c.npz", verify=False, log=lambda *_: None)
        self.assertNotIn("trimmed_leading_frames", pm.load_npz_fields(clean.npz))  # nothing trimmed -> schema unchanged
        manual = pm.convert_pkl(gp, self.dir / "manual0/m/m.npz", trim="0", verify=False, log=lambda *_: None)
        self.assertEqual(manual.input_frames, 91)


@unittest.skipUnless(LAFAN_CSV.exists() and LAFAN_NPZ.exists(), "PartyMimic LAFAN1 reference data missing")
class LafanReferenceTests(unittest.TestCase):
    def test_matches_partymimic_lafan_npz(self):
        """Our resample + FK of the 30 fps LAFAN1 CSV reproduces PartyMimic's own data/motions/g1/lafan NPZ."""
        raw = np.loadtxt(LAFAN_CSV, delimiter=",")
        model = pm.load_g1_model()
        mine = pm.fields_from_motion(model, pm.resample(raw, 30.0))
        ref = pm.load_npz_fields(LAFAN_NPZ)
        self.assertEqual(pm.frame_count(mine), pm.frame_count(ref))
        for k in ("joint_pos", "body_pos_w", "body_quat_w"):
            np.testing.assert_allclose(mine[k], ref[k], atol=2e-5, err_msg=k)
        # velocities: identical in the interior (float32 noise); that older NPZ repeats frame 1 at the two end
        # frames, a boundary convention PartyMimic never reads (MotionLib recomputes velocities from the poses).
        for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            np.testing.assert_allclose(mine[k][1:-1], ref[k][1:-1], atol=1e-4, err_msg=k)


@unittest.skipUnless(REF_PKL.exists() and REF_NPZ.exists(), "reference dance data missing")
class ReferenceDanceTests(unittest.TestCase):
    def test_reproduces_partymimic_dance_npz(self):
        """Converting the real 'kun' PKL without SuperMimic reproduces the NPZ PartyMimic's dance data was built from."""
        with tempfile.TemporaryDirectory() as tmp:
            r = pm.convert_pkl(REF_PKL, Path(tmp) / "kun/kun.npz", trim="0", padded_npz=Path(tmp) / "kun_padded/kun_padded.npz", verify=False, log=lambda *_: None)
            for mine, ref in ((r.npz, REF_NPZ), (r.padded_npz, REF_PADDED)):
                a, b = pm.load_npz_fields(mine), pm.load_npz_fields(ref)
                self.assertEqual(sorted(a), sorted(b))
                for k in b:
                    if b[k].dtype.kind == "f":
                        np.testing.assert_allclose(a[k], b[k], atol=2e-6, err_msg=k)
                    elif k != "source":
                        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


if __name__ == "__main__":
    unittest.main()
