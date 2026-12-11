from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("npu_eval", Path(__file__).resolve().parents[1] / "tools/npu_eval.py")
assert spec and spec.loader
npu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(npu)

MAPPING = "NPU ID    Chip ID    Chip Logic ID    Chip Name\n5    0    0    Ascend 910B3\n5    1    -    Mcu"
SCRIPTS = Path(npu.__file__).resolve().parents[1] / "scripts"


def executable(path: Path, script: str):
    path.write_text(script)
    path.chmod(0o755)


@pytest.mark.parametrize(("nvidia", "mapping", "mask", "expected"), [
    ("0", MAPPING, "0", False),             # NVIDIA takes priority
    ("", "failure", "0", False),            # tool installed, driver unavailable
    ("", "No devices", "0", False),
    ("", MAPPING, "1", False),             # only chip is masked out
    ("", MAPPING, "0", True),
])
def test_choose_b6_backend(tmp_path, nvidia, mapping, mask, expected):
    executable(tmp_path / "nvidia-smi", '#!/bin/sh\necho "$NVIDIA"\n')
    executable(tmp_path / "npu-smi", '#!/bin/sh\necho "$MAPPING"\n[ "$MAPPING" != failure ]\n')
    env = dict(os.environ, PATH=f"{tmp_path}:{os.defpath}", NVIDIA=nvidia, MAPPING=mapping, ASCEND_RT_VISIBLE_DEVICES=mask)
    result = subprocess.run(["bash", "-c", 'source "$1"; use_npu', "test", SCRIPTS / "_lib.sh"], env=env)
    assert (result.returncode == 0) == expected


def test_concurrent_b6_uses_cli_interpreter_and_serializes_shared_work(tmp_path):
    # The symlink is on PATH, the entry point and its interpreter are in separate directories.
    shim = tmp_path / "bin"
    shim.mkdir()
    executable(shim / "nvidia-smi", "#!/bin/sh\nexit 1\n")
    executable(shim / "npu-smi", f"#!/bin/sh\ncat <<'EOF'\n{MAPPING}\nEOF\n")
    venv = tmp_path / "venv"
    venv.mkdir()
    python = venv / "python"
    executable(python, '#!/bin/sh\necho "$CASE score" >> "$LOG"\nsleep 0.2\n')
    entry = tmp_path / "entry"
    executable(entry, f"#!{python}\n")
    (shim / "llamafactory-cli").symlink_to(entry)
    executable(shim / "uv", '''#!/bin/sh
while [ "$1" != repro ]; do shift; done
echo "$CASE $2" >> "$LOG"
if [ "$2" = prepare ]; then mkdir -p "$WORK/run"; fi
''')
    work, log = tmp_path / "shared work", tmp_path / "events"
    env = dict(os.environ, PATH=f"{shim}:{os.defpath}", WORK=str(work), LOG=str(log), ASCEND_RT_VISIBLE_DEVICES="0")
    processes = []
    for case in ("a", "b"):
        output = tmp_path / case
        output.mkdir()
        processes.append(subprocess.Popen(["bash", SCRIPTS / "04_evaluate.sh", tmp_path / "recipe.yaml", output, work],
                                          env=dict(env, CASE=case)))
    for process in processes:
        assert process.wait(timeout=15) == 0
    events = log.read_text().splitlines()
    first = events[0].split()[0]
    second = "b" if first == "a" else "a"
    assert events == ([f"{first} {step}" for step in ("prepare", "score", "collect", "report")]
                      + [f"{second} {step}" for step in ("score", "collect", "report")])


def test_select_logical_or_single_physical_alias():
    assert npu.select_device(MAPPING, "0", None) == "0"
    assert npu.select_device(MAPPING, "5", None) == "0"
    with pytest.raises(ValueError):
        npu.select_device(MAPPING, "1", None)
    with pytest.raises(ValueError):
        npu.select_device(MAPPING, "5", "1")
    multiple = MAPPING + "\n6    0    1    Ascend 910B3"
    with pytest.raises(ValueError):
        npu.select_device(multiple, "5", None)


def test_prepare_local_paths_and_use_npu_without_touching_docker_configs(tmp_path, monkeypatch):
    job = tmp_path / "job with spaces"
    job.mkdir()
    run = tmp_path / "run"
    output = tmp_path / "adapter"
    cfg = {"model": {"adapter_name_or_path": "/work/run/checkpoints/s-lora16"}, "predict": [{"in": "/work/run/llamafactory/router_val.json", "out": "/work/job/val/scores.jsonl"}], "unrelated": "/work/runner"}
    for name in ("select.json", "score.json"):
        (job / name).write_text(json.dumps(cfg))
    calls = []
    monkeypatch.setattr(npu.subprocess, "check_output", lambda *a, **kw: MAPPING)
    monkeypatch.setattr(npu.subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    npu.run(run, job, output, "s-lora16", "5")
    assert len(calls) == 3
    for args, kwargs in calls:
        assert kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "0"
        assert kwargs["env"]["ROUTER_LAB_BACKEND"] == "npu"
        assert "CUDA_VISIBLE_DEVICES" not in kwargs["env"]
        assert "PYTORCH_CUDA_ALLOC_CONF" not in kwargs["env"]
    assert calls[1][0][-3:] == ["select", "--config", "/dev/stdin"]
    assert json.loads((job / "score.json").read_text()) == cfg
    translated = json.loads(calls[2][1]["input"])
    assert translated["model"]["adapter_name_or_path"] == str(output)
    assert translated["predict"][0]["out"] == str(job / "val/scores.jsonl")
    assert translated["unrelated"] == "/work/runner"


def test_bad_runtime_stops_before_scoring(tmp_path, monkeypatch):
    calls = []
    def fail(args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(npu.subprocess, "check_output", lambda *a, **kw: MAPPING)
    monkeypatch.setattr(npu.subprocess, "run", fail)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    with pytest.raises(subprocess.CalledProcessError):
        npu.run(tmp_path, tmp_path, tmp_path, "s-lora16", "0")
    assert len(calls) == 1
