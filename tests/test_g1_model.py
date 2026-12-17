"""G1 MuJoCo 模型资源：默认使用本工程 assets/g1、可选覆盖、与 PartyMimic 训练模型运动学一致。
运行：python -m unittest tests.test_g1_model -v（gmr 环境）
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from video2robot.robot import partymimic_motion as pm  # noqa: E402
import check_g1_model as check  # noqa: E402


class G1ModelTests(unittest.TestCase):
    def test_default_is_project_assets(self):
        xml = pm.resolve_model_xml()
        self.assertEqual(xml, (ROOT / "assets" / "g1" / "g1.xml").resolve())
        self.assertTrue(xml.is_file(), "运行 ./install.sh 获取 G1 模型资源")

    def test_override_env_and_argument(self):
        other = ROOT / "README.md"
        old = os.environ.get(pm.MODEL_ENV)
        os.environ[pm.MODEL_ENV] = str(other)
        try:
            self.assertEqual(pm.resolve_model_xml(), other.resolve())
            self.assertEqual(pm.resolve_model_xml(other), other.resolve())
        finally:
            if old is None:
                os.environ.pop(pm.MODEL_ENV, None)
            else:
                os.environ[pm.MODEL_ENV] = old

    def test_manifest_and_structure(self):
        xml = pm.resolve_model_xml()
        self.assertEqual(check.check_manifest(xml, xml.parent / "manifest.txt"), [])
        self.assertEqual(check.check_structure(pm.load_g1_model(xml)), [])

    def test_matches_partymimic_training_model_when_available(self):
        """与 PartyMimic 环境里 mjlab 的 G1 模型逐项比对关节/刚体/运动学。"""
        candidates = list((Path(os.environ.get("PARTYMIMIC_ROOT", ROOT.parent / "PartyMimic")) / ".venv")
                          .glob("lib/python*/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"))
        xml = pm.resolve_model_xml()
        if not candidates:
            self.skipTest("PartyMimic mjlab 模型不存在（工程已不再依赖它）")
        problems = check.compare_kinematics(
            pm.load_g1_model(xml), check.load_model(candidates[0]), "bundled", "partymimic"
        )
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
