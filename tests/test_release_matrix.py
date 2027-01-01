"""The release workflow, compatibility.json and the PyPI gate agree on which wheels exist (no build needed: the workflow text and the manifest are compared)."""
import json
import os
import pathlib
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
MANIFEST = json.load(open(os.path.join(ROOT, "compatibility.json")))
WORKFLOW = open(os.path.join(ROOT, ".github", "workflows", "release-artifacts.yml")).read()
LINUX_SCRIPT = open(os.path.join(ROOT, "tools", "ci", "linux_wheel.sh")).read()


def _job(name):
    m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", WORKFLOW, re.S | re.M)
    assert m, name
    return m.group(1)


def _list(text, key):
    m = re.search(rf"^\s+{key}: \[([^\]]*)\]", text, re.M)
    assert m, key
    return re.findall(r'"([^"]+)"', m.group(1))


def _series(torch_version):
    return ".".join(torch_version.split(".")[:2])


def _local(series):
    return "" if series == MANIFEST["binary"]["primary_torch_series"] else f"+torch{series}"


def _built_names(version="{version}"):
    linux_torch = _list(_job("linux-wheel"), "torch")
    mac = _job("macos-wheel")
    mac_torch, mac_py = _list(mac, "torch"), _list(mac, "py")
    assert sorted(linux_torch) == sorted(mac_torch), "Linux and macOS build different torch series"
    pytags = re.findall(r"cp3\d+-cp3\d+", LINUX_SCRIPT.split("for PYTAG in")[1].split(";")[0])
    assert sorted("cp" + p.replace(".", "") for p in mac_py) == sorted(t.split("-")[0] for t in pytags), "Linux and macOS build different CPython versions"
    names = set()
    for t in linux_torch:
        loc = _local(_series(t))
        for py in pytags:
            names.add(f"vllm_boltccl-{version}{loc}-{py}-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl")
        for py in pytags:
            names.add(f"vllm_boltccl-{version}{loc}-{py}-macosx_14_0_arm64.whl")
    return names


def test_the_assets_in_the_manifest_are_exactly_the_wheels_the_workflow_builds():
    listed = {a for a in MANIFEST["release_assets"] + MANIFEST["other_torch_series_assets"] if a.endswith(".whl")}
    assert listed == _built_names()


def test_pypi_assets_are_the_primary_series_and_carry_no_local_version():
    pypi = [a for a in MANIFEST["release_assets"] if a.endswith(".whl")]
    assert pypi and not any("+" in a for a in pypi)
    assert all("+torch" in a for a in MANIFEST["other_torch_series_assets"])
    assert not set(MANIFEST["other_torch_series_assets"]) & set(MANIFEST["release_assets"])


def test_the_torch_series_of_the_build_matrix_are_the_documented_ones():
    series = {_series(t) for t in _list(_job("linux-wheel"), "torch")}
    assert series == {MANIFEST["binary"]["primary_torch_series"], *MANIFEST["frameworks"]["torch"]["release_wheel_series"]}


def test_every_clean_install_configuration_has_its_wheel_and_the_vllm_that_pins_its_torch():
    job = _job("linux-clean-install")
    built = set(_list(_job("linux-wheel"), "torch"))
    pairs = set(re.findall(r'torch: "([\d.]+)"\n\s+vllm: "([\d.]+)"', job))
    assert pairs == {("2.14.0", "0.36.0"), ("2.13.0", "0.31.0")}  # the versions vLLM pins (0.36.0: torch 2.14.0; 0.31.0: torch 2.13.0)
    assert {t for t, _ in pairs} <= built
    assert "wheel-linux-x86_64-torch${{ matrix.torch }}" in job
    assert MANIFEST["frameworks"]["vllm"]["validated"] == ["0.31.0"]
    assert "suite: compatibility" in job and "suite: primary" in job


def test_local_version_wheels_never_reach_the_pypi_upload_directory(tmp_path):
    import hashlib
    import stage_pypi_upload
    names = [a.format(version="0.4.0") for a in MANIFEST["release_assets"] + MANIFEST["other_torch_series_assets"]]
    d = tmp_path / "assets"
    d.mkdir()
    lines = []
    for n in names:
        (d / n).write_bytes(n.encode())
        lines.append(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}")
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    staged = stage_pypi_upload.stage(d, "v0.4.0", tmp_path / "dist", pathlib.Path(ROOT) / "compatibility.json")
    assert staged and not any("+" in n for n in os.listdir(tmp_path / "dist"))
    # a local-version wheel the manifest does not list is refused, not silently skipped
    (d / "vllm_boltccl-0.4.0+torch2.99-cp312-cp312-macosx_14_0_arm64.whl").write_bytes(b"x")
    try:
        stage_pypi_upload.stage(d, "v0.4.0", tmp_path / "dist2", pathlib.Path(ROOT) / "compatibility.json")
    except SystemExit as e:
        assert "other_torch_series_assets" in str(e)
    else:
        raise AssertionError("an unlisted local-version wheel was accepted")
