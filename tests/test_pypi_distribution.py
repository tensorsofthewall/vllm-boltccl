"""PyPI preparation: dependency pin, long description, wheel staging, the Trusted Publishing workflow and the documentation wording. Static; no network, no upload."""
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend([ROOT, os.path.join(ROOT, "tools")])  # appended: the installed vllm_boltccl must stay the one that is imported

import _packaging_readme  # noqa: E402
import stage_pypi_upload  # noqa: E402

PROJECT = tomllib.load(open(os.path.join(ROOT, "pyproject.toml"), "rb"))["project"]
MANIFEST = json.load(open(os.path.join(ROOT, "compatibility.json")))
WORKFLOW = open(os.path.join(ROOT, ".github", "workflows", "publish-pypi.yml")).read()


def _read(*p):
    return open(os.path.join(ROOT, *p), encoding="utf-8").read()


def test_vllm_dependency_names_the_validated_version_on_linux_only():
    deps = PROJECT["dependencies"]
    assert deps == ["torch>=2.13,<2.14", "vllm==0.31.0; sys_platform == 'linux'"], deps
    assert MANIFEST["frameworks"]["vllm"]["supported"] == ["0.31.0"]
    assert "readme" in PROJECT["dynamic"] and "readme" not in PROJECT


def test_classifiers_and_urls():
    trove = pytest.importorskip("trove_classifiers")
    assert set(PROJECT["classifiers"]) <= trove.classifiers
    assert PROJECT["license"] == "Apache-2.0" and PROJECT["urls"]["Documentation"] == "https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/"
    assert "Programming Language :: Python :: 3.12" in PROJECT["classifiers"] and "Programming Language :: Python :: 3.13" in PROJECT["classifiers"]


def test_long_description_has_no_relative_targets_and_points_at_the_tag():
    text = _packaging_readme.long_description(_read("README.md"), "0.4.0")
    assert not _packaging_readme.relative_targets(text)
    assert "https://raw.githubusercontent.com/tensorsofthewall/vllm-boltccl/v0.4.0/branding/lockups/" in text
    assert "https://github.com/tensorsofthewall/vllm-boltccl/blob/v0.4.0/docs/getting-started/install.md" in text
    assert _packaging_readme.long_description(text, "0.4.0") == text  # idempotent: absolute targets stay
    assert _packaging_readme.long_description("[a](#x) [b](https://e.org/x) ![i](img/a.png#f)", "1.0.0", "abc") == (
        "[a](#x) [b](https://e.org/x) ![i](https://raw.githubusercontent.com/tensorsofthewall/vllm-boltccl/abc/img/a.png#f)")


def test_a_source_build_without_boltccl_fails_with_an_actionable_message():
    env = {k: v for k, v in os.environ.items() if k != "BOLTCCL_ROOT"}
    r = subprocess.run([sys.executable, "setup.py", "-q", "bdist_wheel", "-d", os.devnull], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
    assert "BOLTCCL_ROOT is not set" in r.stderr + r.stdout and "prebuilt wheel only" in r.stderr + r.stdout and "is not supported" in r.stderr + r.stdout


def _assets(tmp_path, names, sums=True, tamper=None):
    d = tmp_path / "assets"
    d.mkdir()
    lines = []
    for n in names:
        (d / n).write_bytes(n.encode())
        lines.append(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}")
    if tamper:
        (d / tamper).write_bytes(b"changed")
    if sums:
        (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return d


def _release_names(version="0.4.0"):
    return [a.format(version=version) for a in MANIFEST["release_assets"]]


def _stage(tmp_path, names, tag="v0.4.0", **kw):
    return stage_pypi_upload.stage(_assets(tmp_path, names, **kw), tag, tmp_path / "dist", pathlib.Path(ROOT) / "compatibility.json")


def test_staging_accepts_exactly_the_manifest_wheels_and_never_stages_the_sdist(tmp_path):
    staged = _stage(tmp_path, _release_names())
    assert len(staged) == 4 and all(w.endswith(".whl") for w in staged)
    assert sorted(os.listdir(tmp_path / "dist")) == sorted(staged)  # the sdist in the assets was not copied


@pytest.mark.parametrize("case", ["no-sums", "tampered", "linux_tag", "missing-wheel", "extra-wheel", "wrong-tag", "not-a-tag"])
def test_staging_refuses(tmp_path, case):
    names = _release_names()
    kw, tag = {}, "v0.4.0"
    wheel = next(n for n in names if "cp312-cp312-manylinux" in n)
    if case == "no-sums":
        kw["sums"] = False
    elif case == "tampered":
        kw["tamper"] = wheel
    elif case == "linux_tag":
        names = [n.replace("manylinux_2_27_x86_64.manylinux_2_28_x86_64", "linux_x86_64") if n == wheel else n for n in names]
    elif case == "missing-wheel":
        names.remove(wheel)
    elif case == "extra-wheel":
        names.append("vllm_boltccl-0.4.0-cp311-cp311-macosx_14_0_arm64.whl")
    elif case == "wrong-tag":
        tag = "v0.4.1"
    elif case == "not-a-tag":
        tag = "main"
    with pytest.raises(SystemExit) as e:
        _stage(tmp_path, names, tag=tag, **kw)
    assert "REFUSED" in str(e.value)
    assert not (tmp_path / "dist").exists() or not os.listdir(tmp_path / "dist")


def test_publish_workflow_is_manual_pinned_and_least_privilege():
    assert re.search(r"^on:\n  workflow_dispatch:", WORKFLOW, re.M) and "pull_request" not in WORKFLOW and "push:" not in WORKFLOW and "schedule" not in WORKFLOW
    assert "cancel-in-progress: false" in WORKFLOW
    top = WORKFLOW.split("\njobs:")[0]
    assert "permissions:\n  contents: read" in top and "id-token" not in top  # OIDC only in the upload job
    jobs = WORKFLOW.split("\njobs:")[1]
    assert jobs.count("id-token: write") == 1 and jobs.index("id-token: write") > jobs.index("publish:")
    assert "environment:" in jobs and "${{ inputs.index }}" in jobs
    uses = re.findall(r"uses: (\S+)@(\S+)", WORKFLOW)
    assert uses and all(re.fullmatch(r"[0-9a-f]{40}", sha) for _, sha in uses), uses
    assert "pypa/gh-action-pypi-publish" in {u for u, _ in uses}
    # no expression from the inputs is interpolated into a shell script
    for block in re.findall(r"run: \|\n((?:          .*\n)+)", WORKFLOW):
        assert "${{" not in block, block
    assert "gh release download" in WORKFLOW and "SHA256SUMS" in WORKFLOW and "stage_pypi_upload.py" in WORKFLOW
    assert "python -m build" not in WORKFLOW and "setup.py" not in WORKFLOW and "*.tar.gz" not in WORKFLOW  # nothing is rebuilt, no sdist is fetched
    assert "PYPI_TOKEN" not in WORKFLOW and "password:" not in WORKFLOW


def test_pypi_install_command_is_documented_only_as_planned():
    """`uv pip install vllm-boltccl` must not appear as an instruction before publication: README and the installation page keep the GitHub-release wheels."""
    cmd = re.compile(r"(?:uv )?pip install[^\n]*\bvllm-boltccl\b(?![-/.\w])")
    readme = _read("README.md")
    assert not cmd.search(readme), "the README must not tell users to install from PyPI before publication"
    install = _read("docs", "getting-started", "install.md")
    for m in cmd.finditer(install):
        context = install[max(0, m.start() - 600):m.start()]
        assert "Planned" in context and "not yet published" in context, "a PyPI install command needs the planned/not-yet-published note"
    assert "not published on PyPI or TestPyPI" in install
    for root, _, files in os.walk(os.path.join(ROOT, "docs")):
        for f in files:
            path = os.path.join(root, f)
            if not f.endswith(".md") or os.sep + "validation" + os.sep in path or path.endswith(os.path.join("getting-started", "install.md")):
                continue
            assert not cmd.search(open(path, encoding="utf-8").read()), f"{os.path.relpath(path, ROOT)} has an unqualified PyPI install command"


def test_an_explicit_native_request_fails_closed_in_the_tcp_only_wheel(tmp_path):
    """The published wheel links no native Verbs transport: BOLTCCL_TRANSPORT=native is refused at group creation (NotImplementedError), never served over TCP."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code = (
        "import sys, datetime, torch, torch.distributed as dist\n"
        "from vllm_boltccl._backend import register_backend\n"
        "register_backend()\n"
        "try:\n"
        f"    dist.init_process_group('boltccl', init_method='tcp://127.0.0.1:{port}', rank=int(sys.argv[1]), world_size=2, timeout=datetime.timedelta(seconds=30))\n"
        "    print('NO-ERROR')\n"
        "except NotImplementedError as e:\n"
        "    print('REFUSED', e)\n"
    )
    env = dict(os.environ, BOLTCCL_TRANSPORT="native", BOLTCCL_LOCAL_ENDPOINT="127.0.0.1:0", CUDA_VISIBLE_DEVICES="")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(r)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in (0, 1)]
    outs = [p.communicate(timeout=120)[0] for p in procs]
    assert all("REFUSED" in o and "NO-ERROR" not in o for o in outs), outs
