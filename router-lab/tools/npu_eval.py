"""Run B6's scorer locally on Ascend, translating only the generated mount paths."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def select_device(mapping: str, requested: str, visible: str | None) -> str:
    lines = mapping.replace("Chip Logic-ID", "Chip Logic ID").splitlines()
    header = next((i for i, line in enumerate(lines) if "NPU ID" in line and "Chip Logic ID" in line), None)
    if header is None:
        raise ValueError("npu-smi did not report logical device IDs")
    columns = re.split(r"\s{2,}", lines[header].strip())
    card_col, logic_col = columns.index("NPU ID"), columns.index("Chip Logic ID")
    devices = []
    for line in lines[header + 1:]:
        fields = line.split()
        if len(fields) > max(card_col, logic_col) and fields[card_col].isdigit() and fields[logic_col].isdigit():
            devices.append((fields[card_col], fields[logic_col]))
    if visible is not None:
        allowed = {v.strip() for v in visible.split(",")}
        devices = [(card, logical) for card, logical in devices if logical in allowed]
    if any(logical == requested for _, logical in devices):
        return requested
    if len(devices) == 1 and devices[0][0] == requested:
        return devices[0][1]
    raise ValueError(f"NPU {requested} is not a visible logical device")


def translate(value, mounts: list[tuple[str, str]]):
    if isinstance(value, str):
        for source, dest in mounts:
            if value == source or value.startswith(source + "/"):
                return dest + value[len(source):]
        return value
    if isinstance(value, list):
        return [translate(item, mounts) for item in value]
    if isinstance(value, dict):
        return {key: translate(item, mounts) for key, item in value.items()}
    return value


def run(run_dir: Path, job: Path, output: Path, name: str, requested: str) -> None:
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = select_device(mapping, requested, env.get("ASCEND_RT_VISIBLE_DEVICES"))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["ROUTER_LAB_BACKEND"] = "npu"
    env["DISABLE_VERSION_CHECK"] = "1"
    if env.get("HF_HUB_OFFLINE"):
        env["TRANSFORMERS_OFFLINE"] = env["HF_HUB_OFFLINE"]
    # Verify the runtime can execute an actual operation, not just enumerate the card.
    probe = "import torch, torch_npu; torch.ones(1, device='npu:0').item()"
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)
    mounts = [
        (f"/work/run/checkpoints/{name}", str(output.resolve())),
        ("/work/run", str(run_dir.resolve())),
        ("/work/job", str(job.resolve())),
    ]
    for action, config in (("select", "select.json"), ("predict", "score.json")):
        local = job / (".npu_" + config)
        local.write_text(json.dumps(translate(json.loads((job / config).read_text()), mounts), indent=2) + "\n")
        subprocess.run([sys.executable, str(Path(__file__).with_name("score.py")), action, "--config", str(local)], env=env, check=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])
