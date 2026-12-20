"""Run the packaged ensemble on synthetic ONNX predictions, without trained weights."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from onnx import TensorProto, helper, save
from PIL import Image


def make_detector(path):
    """Return one centered box with a class 1 score of 0.9 for every input."""
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])
    output = helper.make_tensor_value_info("detection", TensorProto.FLOAT, [1, 6, 1])
    box = helper.make_tensor("box", TensorProto.FLOAT, [1, 6, 1], [16, 16, 8, 8, 0.1, 0.9])
    node = helper.make_node("Constant", [], ["detection"], value=box)
    graph = helper.make_graph([node], "fixture", [image], [output])
    save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)]), path)


class PackagedEnsemble(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        scripts = self.root / "submission"
        scripts.mkdir()
        for name in ("package_ensemble.sh", "run_ensemble.py", "validate_submission.py"):
            shutil.copy(Path(__file__).with_name(name), scripts)
        Image.new("RGB", (32, 32)).save(self.root / "img_7.png")
        self.output = self.root / "predictions.json"

    def run_package(self, count, corrupt=False):
        model = self.root / "tiny.onnx"
        make_detector(model)
        script = self.root / "submission/package_ensemble.sh"
        args = [model, "32", "false", "1.0"] * count
        subprocess.run(["bash", script, *args, "fixture"], check=True, stdout=subprocess.DEVNULL)
        with zipfile.ZipFile(self.root / "fixture.zip") as package:
            package.extractall(self.root)
        if corrupt:
            (self.root / "model_b.onnx").write_bytes(b"bad weights")
        command = [sys.executable, self.root / "run.py", "--input", self.root, "--output", self.output]
        return subprocess.run(command, capture_output=True, text=True)

    def test_fusion(self):
        for count in (2, 3):
            with self.subTest(models=count):
                self.output.unlink(missing_ok=True)
                result = self.run_package(count)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Ensemble: {count} models", result.stdout)
                self.assertEqual(json.loads(self.output.read_text()), [
                    {"image_id": 7, "category_id": 1, "bbox": [12, 12, 8, 8], "score": 0.9}
                ])

    def test_corrupt_second_model_aborts_the_run(self):
        result = self.run_package(2, corrupt=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Failed to load model", result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
