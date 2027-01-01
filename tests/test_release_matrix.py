"""The release workflow, compatibility.json and the PyPI gate agree on which assets exist (no build needed: the workflow text and the manifest are compared)."""
import hashlib
import json
import os
import pathlib
import re
import sys
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
MANIFEST = json.load(open(os.path.join(ROOT, "compatibility.json")))
WORKFLOW = open(os.path.join(ROOT, ".github", "workflows", "release-artifacts.yml")).read()
LINUX_SCRIPT = open(os.path.join(ROOT, "tools", "ci", "linux_wheel.sh")).read()
NEUTRAL = re.compile(r"[A-Za-z0-9._-]+")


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


def _built_wheels(version="{version}"):
    """(primary names, {series: names}) that the build matrix produces."""
    linux_torch = _list(_job("linux-wheel"), "torch")
    mac = _job("macos-wheel")
    mac_torch, mac_py = _list(mac, "torch"), _list(mac, "py")
    assert sorted(linux_torch) == sorted(mac_torch), "Linux and macOS build different torch series"
    pytags = re.findall(r"cp3\d+-cp3\d+", LINUX_SCRIPT.split("for PYTAG in")[1].split(";")[0])
    assert sorted("cp" + p.replace(".", "") for p in mac_py) == sorted(t.split("-")[0] for t in pytags), "Linux and macOS build different CPython versions"
    by_series = {}
    for t in linux_torch:
        loc = _local(_series(t))
        names = set()
        for py in pytags:
            names.add(f"vllm_boltccl-{version}{loc}-{py}-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl")
            names.add(f"vllm_boltccl-{version}{loc}-{py}-macosx_14_0_arm64.whl")
        by_series[_series(t)] = names
    return by_series


def test_the_manifest_lists_exactly_what_the_workflow_builds():
    built = _built_wheels()
    primary = built.pop(MANIFEST["binary"]["primary_torch_series"])
    assert {a for a in MANIFEST["release_assets"] if a.endswith(".whl")} == primary
    inner = {w for a in MANIFEST["secondary_wheel_archives"] for w in a["wheels"]}
    assert inner == set().union(*built.values())
    assert "other_torch_series_assets" not in MANIFEST  # no loose local-version wheel is a release asset


def test_no_attached_asset_name_has_a_plus_or_an_unsafe_character():
    for a in MANIFEST["release_assets"] + [z["name"] for z in MANIFEST["secondary_wheel_archives"]]:
        name = a.format(version="0.4.0")
        assert "+" not in name and NEUTRAL.fullmatch(name), name
    assert all(z["name"].endswith(".zip") for z in MANIFEST["secondary_wheel_archives"])
    assert "! ls release | grep '+'" in _job("finalize")  # the workflow refuses a plus sign in any attached name too


def test_inner_wheels_follow_the_wheel_name_rule_and_the_archive_series():
    import make_wheel_archive as mw
    for z in MANIFEST["secondary_wheel_archives"]:
        assert f"torch{z['torch_series']}" in z["name"]
        for w in z["wheels"]:
            assert mw.LOCAL_WHEEL.fullmatch(w.format(version="0.4.0")), w
            assert f"+torch{z['torch_series']}-" in w
    # primary-series wheels carry no local version
    assert not any("+" in a for a in MANIFEST["release_assets"])


def test_the_torch_series_of_the_build_matrix_are_the_documented_ones():
    series = {_series(t) for t in _list(_job("linux-wheel"), "torch")}
    assert series == {MANIFEST["binary"]["primary_torch_series"], *MANIFEST["frameworks"]["torch"]["release_wheel_series"]}
    assert {z["torch_series"] for z in MANIFEST["secondary_wheel_archives"]} == set(MANIFEST["frameworks"]["torch"]["release_wheel_series"])


def test_every_clean_install_configuration_has_its_wheel_and_the_vllm_that_pins_its_torch():
    job = _job("linux-clean-install")
    built = set(_list(_job("linux-wheel"), "torch"))
    pairs = set(re.findall(r'torch: "([\d.]+)"\n\s+vllm: "([\d.]+)"', job))
    assert pairs == {("2.14.0", "0.36.0"), ("2.13.0", "0.31.0")}  # the versions vLLM pins (0.36.0: torch 2.14.0; 0.31.0: torch 2.13.0)
    assert {t for t, _ in pairs} <= built
    assert "wheel-linux-x86_64-torch${{ matrix.torch }}" in job
    assert "make_wheel_archive.py verify" in job  # the compatibility job installs from an unpacked archive, as a user does
    assert MANIFEST["frameworks"]["vllm"]["validated"] == ["0.31.0"]


def _wheel(path, name):
    with zipfile.ZipFile(path / name, "w") as z:
        z.writestr("x.dist-info/METADATA", "Name: vllm-boltccl\n")
    return path / name


def _release_assets(tmp_path, with_zips=True, loose=None):
    d = tmp_path / "assets"
    d.mkdir()
    names = [a.format(version="0.4.0") for a in MANIFEST["release_assets"]]
    if with_zips:
        names += [z["name"].format(version="0.4.0") for z in MANIFEST["secondary_wheel_archives"]]
    names += loose or []
    lines = []
    for n in names:
        (d / n).write_bytes(n.encode())
        lines.append(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}")
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return d


def test_pypi_staging_never_stages_an_archive_and_refuses_local_versions(tmp_path):
    import stage_pypi_upload
    manifest = pathlib.Path(ROOT) / "compatibility.json"
    staged = stage_pypi_upload.stage(_release_assets(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path), "v0.4.0", tmp_path / "dist", manifest)
    assert staged and all(w.endswith(".whl") and "+" not in w for w in staged)
    assert all(n.endswith(".whl") for n in os.listdir(tmp_path / "dist"))
    for i, extra in enumerate(("vllm_boltccl-0.4.0+torch2.13-cp312-cp312-macosx_14_0_arm64.whl", "vllm-boltccl-0.4.0-torch2.99-linux-x86_64-wheels.zip")):
        root = tmp_path / f"case{i}"
        root.mkdir()
        assets = _release_assets(root, loose=[extra])
        with pytest.raises(SystemExit) as e:
            stage_pypi_upload.stage(assets, "v0.4.0", root / "dist", manifest)
        assert "REFUSED" in str(e.value)


def test_archive_tool_builds_checks_and_rejects(tmp_path):
    import make_wheel_archive as mw
    version = "0.4.0"
    wheels_dir = tmp_path / "parts" / "wheel-x"
    wheels_dir.mkdir(parents=True)
    for z in MANIFEST["secondary_wheel_archives"]:
        for w in z["wheels"]:
            _wheel(wheels_dir, w.format(version=version))
    out = tmp_path / "release"
    written = mw.collect(os.path.join(ROOT, "compatibility.json"), version, str(tmp_path / "parts"), str(out))
    assert sorted(os.path.basename(w) for w in written) == sorted(z["name"].format(version=version) for z in MANIFEST["secondary_wheel_archives"])
    for z in MANIFEST["secondary_wheel_archives"]:
        path = out / z["name"].format(version=version)
        with zipfile.ZipFile(path) as zf:
            assert sorted(zf.namelist()) == sorted(w.format(version=version) for w in z["wheels"])  # exact original names, no directories
            assert all("/" not in n for n in zf.namelist())
        problems, digests = mw.verify(str(path), [w.format(version=version) for w in z["wheels"]], str(tmp_path / "x"))
        assert not problems and len(digests) == len(z["wheels"])
        assert all((tmp_path / "x" / n).is_file() for n in digests)
    # reproducible: the same wheels give the same archive bytes
    again = mw.collect(os.path.join(ROOT, "compatibility.json"), version, str(tmp_path / "parts"), str(tmp_path / "release2"))
    assert [hashlib.sha256(open(a, "rb").read()).hexdigest() for a in written] == [hashlib.sha256(open(a, "rb").read()).hexdigest() for a in again]
    # a leftover local-version wheel that no archive lists is an error, and so is a missing one
    _wheel(wheels_dir, "vllm_boltccl-0.4.0+torch2.99-cp312-cp312-macosx_14_0_arm64.whl")
    with pytest.raises(SystemExit):
        mw.collect(os.path.join(ROOT, "compatibility.json"), version, str(tmp_path / "parts"), str(tmp_path / "release3"))
    with pytest.raises(SystemExit):
        mw.create(str(tmp_path / "bad+name.zip"), [str(wheels_dir / MANIFEST["secondary_wheel_archives"][0]["wheels"][0].format(version=version))])


def test_publication_check_flags_renamed_and_unexpected_assets():
    import maint_common as mc
    import verify_public_release as vp
    templates = MANIFEST["release_assets"] + [z["name"] for z in MANIFEST["secondary_wheel_archives"]]
    names = vp.expected_names(templates, "0.4.0")
    good = {"assets": [{"name": n, "size": 10} for n in names] + [{"name": n + ".spdx.json", "size": 5} for n in names] + [{"name": "SHA256SUMS", "size": 5}]}
    rep = mc.Report("t")
    vp.check_assets(good, templates, "0.4.0", rep)
    assert rep.worst() == mc.OK
    # GitHub renaming a '+' (as it does to loose local-version wheels) is a release blocker
    renamed = {"assets": [dict(a, name=a["name"].replace("vllm-boltccl-0.4.0-torch2.13-linux", "vllm.boltccl.0.4.0.torch2.13.linux")) for a in good["assets"]]}
    rep = mc.Report("t")
    vp.check_assets(renamed, templates, "0.4.0", rep)
    assert rep.worst() != mc.OK
    loose = {"assets": good["assets"] + [{"name": "vllm_boltccl-0.4.0.torch2.13-cp312-cp312-macosx_14_0_arm64.whl", "size": 3}]}
    rep = mc.Report("t")
    vp.check_assets(loose, templates, "0.4.0", rep)
    assert rep.worst() != mc.OK
