#!/usr/bin/env python3
"""Check that compatibility.json agrees with vllm_boltccl/_vllm_compat.py and pyproject.toml.

The sources stay the single definition; this check fails when the manifest drifts from them. The BoltCCL C ABI and wire protocol
versions are defined by BoltCCL and enforced by torch-boltccl; this project records which ones its validation used.
The files are read statically: nothing is imported.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
manifest = json.loads((ROOT / "compatibility.json").read_text())

model = {}
for node in ast.parse((ROOT / "vllm_boltccl" / "_vllm_compat.py").read_text()).body:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        if isinstance(target, ast.Name) and target.id in ("VALIDATED_VLLM", "SOURCE_AUDITED_VLLM", "INTERFACE_COMPATIBLE", "KNOWN_INCOMPATIBLE_VLLM"):
            model[target.id] = ast.literal_eval(node.value)
lo, hi = model.get("INTERFACE_COMPATIBLE", (None, None))

pyproject = (ROOT / "pyproject.toml").read_text()
checks = {
    "package.development_version": (manifest["package"]["development_version"], re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M).group(1)),
    "python.requires": (manifest["python"]["requires"], re.search(r'requires-python\s*=\s*"([^"]+)"', pyproject).group(1)),
    "frameworks.vllm.validated": (tuple(manifest["frameworks"]["vllm"]["validated"]), model.get("VALIDATED_VLLM")),
    "frameworks.vllm.source_audited": (tuple(manifest["frameworks"]["vllm"]["source_audited"]), model.get("SOURCE_AUDITED_VLLM")),
    "frameworks.vllm.interface_compatible": (manifest["frameworks"]["vllm"]["interface_compatible"], f">={'.'.join(map(str, lo))},<{'.'.join(map(str, hi))}" if lo else None),
    "frameworks.vllm.known_incompatible": (sorted(manifest["frameworks"]["vllm"]["known_incompatible"]), sorted(model.get("KNOWN_INCOMPATIBLE_VLLM", {}))),
}
assert not set(model.get("VALIDATED_VLLM", ())) & set(model.get("KNOWN_INCOMPATIBLE_VLLM", {})), "a version cannot be both validated and known incompatible"
import hashlib

metal = manifest["frameworks"]["vllm_metal"]
patch = ROOT / "vllm_boltccl" / "patches" / metal["transport_patch"]
checks["frameworks.vllm_metal.transport_patch_sha256"] = (metal["transport_patch_sha256"], hashlib.sha256(patch.read_bytes()).hexdigest())
import re as _re
patch_head = patch.read_text().split("\n", 1)[0]
checks["frameworks.vllm_metal.fork_revision matches the reference patch"] = (metal["fork_revision"], patch_head.split()[1] if patch_head.startswith("From ") else None)
checks["python.validated is covered by python.requires"] = (True, all(v in ("3.12", "3.13") for v in manifest["python"]["validated"]) and ">=3.12,<3.14" == manifest["python"]["requires"])
# Dependencies are dynamic (setup.py derives the torch series of the build); the vLLM engine is an extra, never a hard dependency, and is Linux-only (no macOS vLLM wheel).
proj = tomllib.loads(pyproject)["project"]
checks["pyproject declares dependencies as dynamic (no static torch/vllm pin)"] = (True, "dependencies" in proj.get("dynamic", []) and "dependencies" not in proj)
checks["pyproject engine extra matches the manifest"] = ([manifest["frameworks"]["vllm"]["engine_extra"]], proj.get("optional-dependencies", {}).get("engine"))
primary = manifest["binary"]["primary_torch_series"]
major, minor = (int(x) for x in primary.split("."))
checks["requires.torch is the primary torch series (the PyPI wheel)"] = (manifest["requires"]["torch"], f">={primary},<{major}.{minor + 1}")
checks["frameworks.torch.pypi_wheel_series is the primary series"] = (manifest["frameworks"]["torch"]["pypi_wheel_series"], primary)
# Every versioned vllm-metal patch named by the manifest exists, and the recorded one matches its hash.
for entry in (manifest["frameworks"]["vllm_metal"], *manifest["frameworks"]["vllm_metal"].get("candidates", [])):
    p = ROOT / "vllm_boltccl" / "patches" / entry["transport_patch"]
    checks[f"vllm_metal patch {entry['transport_patch']} sha256"] = (entry["transport_patch_sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
bad = [k for k, (declared, actual) in checks.items() if declared != actual]
for k in bad:
    print(f"MISMATCH {k}: manifest {checks[k][0]!r}, sources {checks[k][1]!r}")
if bad:
    sys.exit(1)
print("compatibility.json agrees with the sources")
