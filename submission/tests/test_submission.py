"""Exercise the public commands with synthetic data and no inference dependencies."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


SOURCE = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run(args, capture_output=True, text=True)


def test_empty_zip_fails(tmp_path):
    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w"):
        pass
    result = run(sys.executable, SOURCE / "validate_submission.py", archive)
    assert result.returncode != 0
    assert "run.py not found at zip root" in result.stdout


def test_corrupt_zip_fails(tmp_path):
    archive = tmp_path / "corrupt.zip"
    archive.write_bytes(b"broken")
    result = run(sys.executable, SOURCE / "validate_submission.py", archive)
    assert result.returncode != 0
    assert "VALIDATION FAILED" in result.stderr


@pytest.mark.parametrize("ensemble", [True, False])
def test_only_valid_packages_replace_the_output(tmp_path, ensemble):
    project = tmp_path / "test project"
    scripts = project / "submission"
    scripts.mkdir(parents=True)
    weights = project / "sample.onnx"
    weights.write_bytes(b"fixture only")
    if ensemble:
        packager, entry = "package_ensemble.sh", "run_ensemble.py"
        args = [weights, "1280", "true", "1", weights, "1536", "false", "1.2"]
        files = {"model_a.onnx", "model_b.onnx"}
    else:
        packager, entry = "package.sh", "run_onnx_tta.py"
        args = [weights]
        files = {"detector.onnx"}
    for name in (packager, entry, "validate_submission.py"):
        shutil.copy(SOURCE / name, scripts / name)
    command = ["bash", scripts / packager, *args, "output"]
    archive = project / "output.zip"

    success = run(*command)
    assert success.returncode == 0, success.stdout + success.stderr
    assert "VALIDATION PASSED" in success.stdout
    with zipfile.ZipFile(archive) as zf:
        assert set(zf.namelist()) == files | {"run.py", "config.json"}
        config = json.loads(zf.read("config.json"))
        if ensemble:
            assert {m["file"] for m in config["models"]} == files
    previous = archive.read_bytes()

    (scripts / entry).write_text("import os\n")  # Blocked by the competition.
    failure = run(*command)
    assert failure.returncode != 0
    assert "Blocked import" in failure.stdout
    assert "=== Done ===" not in failure.stdout
    assert archive.read_bytes() == previous
    assert not list(project.glob(".package.*"))


@pytest.mark.parametrize("present", [[], ["model_a.onnx"]])
def test_missing_weights_do_not_produce_predictions(tmp_path, present):
    for filename in present:
        (tmp_path / filename).write_bytes(b"fixture only")
    entry = shutil.copy(SOURCE / "run_ensemble.py", tmp_path / "run.py")
    output = tmp_path / "predictions.json"
    result = run(sys.executable, entry, "--input", tmp_path, "--output", output)
    assert result.returncode != 0
    assert "Missing ONNX weights" in result.stderr
    assert "model_b.onnx" in result.stderr
    assert not output.exists()


def test_invalid_config_fails(tmp_path):
    archive = tmp_path / "misconfigured.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("run.py", "")
        zf.writestr("config.json", '{"flip": True}')
    result = run(sys.executable, SOURCE / "validate_submission.py", archive)
    assert result.returncode != 0
    assert "Invalid config.json" in result.stdout


def test_incomplete_model_spec_is_not_silently_dropped(tmp_path):
    config = {"models": [{"file": "a.onnx"}, {"name": "B"}]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    entry = shutil.copy(SOURCE / "run_ensemble.py", tmp_path / "run.py")
    output = tmp_path / "predictions.json"
    result = run(sys.executable, entry, "--input", tmp_path, "--output", output)
    assert result.returncode != 0
    assert "Missing file for ensemble model 2" in result.stderr
    assert not output.exists()
