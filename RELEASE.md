# Release checklist

This is the maintainer checklist for releasing vllm-boltccl. It contains no credentials and no machine-specific paths. The automation does the repetitive checks; the physical qualification is still a person's job. GitHub CI does not replace physical qualification.

First decide what kind of change this is: the table in [the maintenance policy](https://boltccl.tensorsofthewall.com/en/latest/development/maintenance.html#what-needs-physical-requalification) says which changes need none, a targeted run, or the full physical qualification. A documentation, test, CI or release-metadata change needs no physical run and normally needs no release at all.

## Before tagging

1. The CHANGELOG describes what changed for users in the version, with no development chronology.
2. Set the version fields in `compatibility.json` (keep `released` false until the release is published) and run `python3 tools/check_release_state.py --tag vX.Y.Z`. It checks the version against the manifest, the sources, the CHANGELOG, the ABI and wire protocol, the BoltCCL line (`--boltccl-root`) and refuses a stable tag on a release-candidate version.
3. Run the `maintenance` workflow by hand on `main`: no INTEGRITY FAILURE or RELEASE SURFACE FAILURE.
4. Run the full test matrix on every platform the manifest lists, and the documented validation for the release; record the results in the validation page for the version.
5. Physical qualification: the physical CUDA<->Metal pipeline-parallel campaign (concurrent requests, both orientations, parity with the single-rank reference) run from the public wheels and the pinned vllm-metal fork tag (a change to the adapter runtime, the row-order protocol, the Metal bridge or the framework pin needs it). Record the commands, the commit and the artifact checksums in the validation page.
6. Run the secret scan (gitleaks, pinned version) over the working tree and the history; check the security policy, license and third-party documentation.
7. Framework pin: `python3 tools/check_framework_pin.py --online` must pass (the immutable fork tag resolves to the recorded SHA). Never update a recorded SHA to make it pass.

### Release documentation

Before the tag exists, the release text is checked against the intended version. A version bump that leaves the README, the homepage or the installation commands describing the previous release must not pass.

a. Run `python3 tools/check_release_docs.py --boltccl-root <BoltCCL checkout> --tag vX.Y.Z`. It derives the version from the source and `compatibility.json` (not from the live ecosystem manifest, which is only updated after publishing) and checks the README status line, the documentation homepage, the download and tag URLs, every artifact name against `release_assets`, and the expected output of the version commands. The `release-preflight` workflow runs it too. The bundled BoltCCL version (`versions.bundled_boltccl` in `tools/release_docs.json`) must be the BoltCCL the wheel is built against; `--boltccl-root` cross-checks it.
b. Read the installation commands of the README and the installation page once as a user would: current-version URLs, artifact names that exist in `release_assets`, and the version that the verification command should print.
c. Check that benchmark tools are described as what they are: the benchmark runner and the framework providers are part of the source of a release, not of the binary archives or wheels.
d. Review the release statements of the homepage and the README by eye. The checker confirms version numbers, not meaning.
e. Confirm that historical references stay as measured: benchmark and validation records, changelog sections and warnings about superseded releases keep the versions they describe. If a scanned page must name an older version, declare it under `allow` in `tools/release_docs.json` with the reason.
f. Updating the live ecosystem manifest after publishing (the follow-up change) does not replace this check; it runs before the tag.
g. A change that touches only documentation or release tooling needs no physical requalification of the runtime or of performance; the manual physical-qualification policy in step 5 is unchanged and applies to runtime, transport and collective changes.
h. The `stable` documentation is built from the release tag, so it carries the documentation of that release only; the current homepages, charts, troubleshooting guides and code maps appear on `stable` when the next release is tagged. Until then the README links `latest` (development documentation) for them, and says so. Do not rewrite a published release's documentation to catch up.
i. **README as a PyPI long description.** The build does this itself: `setup.py` renders the README with every relative link and image rewritten to the absolute URLs of the tag `v<version>` (`_packaging_readme.py`; `VLLM_BOLTCCL_README_REF` overrides the ref while testing), so the wheel metadata renders on PyPI; the README in the repository is unchanged, and `tools/inspect_wheel.py` fails a wheel whose long description still has a relative target. Because the tag is the one being released, its URLs resolve only once the tag exists.

## Build, inspect and preflight

8. Run the `release-artifacts` workflow on the release commit, passing the intended tag as `release_tag` where the workflow has that input. The guard job refuses to build when the tag, the package version, the manifest, the framework pin or the BoltCCL line disagree. Only this workflow builds artifacts.
9. Run the `release-preflight` workflow with the intended tag. It must end with `READY`: version and manifest consistency, the pins, the tooling tests, the links, the documentation build, a free tag name, and a successful `release-artifacts` run for exactly this commit whose artifacts have the expected names, SBOMs and checksums. It publishes nothing.
10. Public-artifact smoke: install the built artifacts in a clean environment (never an editable install, never a path inside a working tree) and run the smoke check from the installation documentation.
10a. Packaged-artifact validation against both binary configurations (installed wheels, never the source tree or an editable install): the **primary** configuration (the PyPI-series wheel, vLLM 0.36.0, PyTorch 2.14.0) and the **retained** configuration (the `+torch2.13` wheel, vLLM 0.31.0, PyTorch 2.13.0, with vllm-metal fork tag `v0.31.0-tbccl1` for the CUDA-Metal route). For each, in a clean environment: install the wheel, check `python -m vllm_boltccl.info`, run the complete adapter test suite from a checkout without the package sources, and record the versions. The CI `linux-clean-install` matrix covers the wheel-level part for both (its 0.31.0 entry runs the compatibility-relevant subset only), so the full run is this step's job. Any test that failed or timed out while the host was under heavy load (1-minute load average above about 12) is re-run on a quiet host before it is classified; record the load at failure, the re-run result and the load at re-run. Timeouts are never raised and tests are never marked flaky because of a loaded run.
10b. The wheels with the local version `+torch2.13` are GitHub release assets only, attached **inside neutrally named ZIP archives** (`secondary_wheel_archives` in `compatibility.json`), never loose: GitHub normalizes characters such as `+` in asset names. `tools/make_wheel_archive.py collect` builds the archives in the `finalize` job and fails if the manifest and the build disagree; `tools/stage_pypi_upload.py` refuses a loose local-version wheel and never stages an archive.
10c. **At publication, not before** (this cannot be checked now): after the release assets are uploaded, compare the asset names GitHub ACTUALLY reports with the manifest and the checksums with `SHA256SUMS`. Run `gh release view vX.Y.Z --json assets > assets.json`, `gh release download vX.Y.Z --pattern SHA256SUMS`, then `python3 tools/verify_public_release.py --tag vX.Y.Z --assets-json assets.json --sums-file SHA256SUMS`, and `python3 tools/verify_public_release.py --tag vX.Y.Z --download` for the downloaded files. Any missing, extra or renamed asset, and any checksum mismatch, is a release blocker. Then, for each archive: `python3 tools/make_wheel_archive.py verify <zip>` and compare the printed inner-wheel digests with the archive's SBOM (one package per wheel).

## Tag and publish

11. Create a signed, annotated tag `vX.Y.Z` on the commit that `release-artifacts` built (see below). Release tags are immutable.
12. Create the GitHub release from the tag (a pre-release for a release candidate) with the changelog section, the artifacts, `SHA256SUMS` and the SBOMs. The release body links the installation guide, the compatibility page, the known limitations, the validation page and the current ecosystem page, and names the exact framework fork pin.
13. Publish to a package registry only after the artifacts have been inspected and the GitHub release exists. The PyPI path is prepared and described in the next section; it is a separate, approved action, and nothing is uploaded by any other workflow.
14. In a follow-up change on `main`, set `released` to true.
15. In the boltccl repository, update `release/ecosystem.json` (version, tag, commit, pins) in the same release cycle and run `python3 tools/check_ecosystem_manifest.py --online`; nothing else duplicates the current ecosystem status.

## After publishing

16. `python3 tools/verify_public_release.py --download` verifies the release from the outside: the release and tag exist, the artifacts match the manifest's `release_assets`, every file matches `SHA256SUMS`, the SBOMs are attached and the attestations verify. The scheduled `maintenance` workflow repeats the metadata part every week.
17. Run the physical smoke from the public artifacts again where the checklist above required physical qualification.
18. Confirm the published documentation matches the tag. Documentation built from a tag is historical by design; the current ecosystem status lives in the BoltCCL documentation (`docs/project/ecosystem.md`, from `release/ecosystem.json`).

## Release artifacts

vllm-boltccl releases a pure-Python wheel and a source distribution. Every artifact is built by CI from the tagged commit, never from a maintainer's machine, and is accompanied by a SHA-256 checksum file and a software bill of materials.

## Software bill of materials

- Format: SPDX 2.3 JSON for each artifact.
- Tool: a CI step run on the tagged commit generates it (the Syft command line is the intended tool); the exact version is pinned in the workflow.
- Attached to: the GitHub release next to the artifact it describes, and verified after publishing.
- Scope: the contents of the artifact and its declared dependencies. For artifacts that statically link BoltCCL, the SBOM lists the linked BoltCCL version.

## Provenance

- Build provenance: GitHub artifact attestations created by the release workflow with the repository's built-in OIDC identity. No long-lived credential is required.
- Verification: `gh attestation verify <artifact> --repo <owner>/vllm-boltccl`.
- Checksums: a `SHA256SUMS` file is attached to each release. Signing the checksum file is optional until a maintainer signing key is set up.
- The `release-artifacts` workflow builds the artifacts, writes the SBOMs and `SHA256SUMS`, and attests them; it is the only place artifacts are built.

## Release tag policy

- Tags that match `v*` are immutable. A released tag, for example `v0.2.0`, is never moved, deleted or re-pointed; the repository ruleset blocks it.
- A broken release is fixed by a later patch release, never by changing the existing tag or its artifacts.
- Release tags are signed annotated tags (`git tag -s`) created by a maintainer whose signing key is registered with GitHub. Commit signing is a separate matter and is not required to release.
- Pre-release tags use the same `v*` form with a SemVer pre-release suffix and follow the same immutability rule.

## PyPI publication (prepared, not performed)

The only upload path is the `publish-pypi` workflow. It takes the **exact wheels of an existing GitHub release** (no rebuild), so the bytes on PyPI are the bytes that `release-artifacts` built, summed, described and attested. No source distribution is uploaded: the extension builds only against an installed BoltCCL, so an sdist on PyPI would only turn "no matching distribution" into a build failure; the sdist stays a GitHub release asset. Wheels tagged `linux_x86_64` are refused (PyPI rejects them); the release carries `manylinux_2_27_x86_64.manylinux_2_28_x86_64` and `macosx_14_0_arm64` wheels for CPython 3.12 and 3.13.

**One-time setup (maintainer).** Nothing below holds a secret; there is no API token.

1. On pypi.org, and separately on test.pypi.org, add a *pending publisher* (Account settings, Publishing): project name `vllm-boltccl`, owner `tensorsofthewall`, repository `vllm-boltccl`, workflow file `publish-pypi.yml`, environment `pypi` (`testpypi` on TestPyPI). A pending publisher does not reserve the name: it is created by the first successful upload, so check the name again shortly before the first upload and publish without delay after that.
2. In the repository settings create the environments `pypi` and `testpypi`, require a reviewer on each, and restrict them to `main` and release tags. The upload job cannot start without that approval.
3. Enable two-factor authentication on both PyPI accounts and keep at least two owners once the project exists.

**Before uploading.** The GitHub release for the tag exists and is not a draft, `python3 tools/verify_public_release.py --download` passes, and the version on PyPI does not exist yet (a PyPI file name can never be reused, even after deletion).

**Uploading.** Run the `publish-pypi` workflow by hand with the release tag, first with `index: testpypi`. The `stage` job downloads the release wheels and `SHA256SUMS`, verifies each wheel's GitHub attestation, runs `tools/stage_pypi_upload.py` (digests, manifest file names, no sdist, no `linux_*` wheel, tag equal to the target release) and `twine check --strict`; the `publish` job then uploads through Trusted Publishing after the environment approval.

**TestPyPI resolution recipe (documented, not executed).** TestPyPI is a separate index with unrelated projects of the same names, so never let an installer choose between indexes: the dependencies (`torch`, `vllm`) must come from PyPI only and `vllm-boltccl` from TestPyPI only. In a fresh environment, first install the dependencies from PyPI (`uv pip install --python <env>/bin/python "vllm==0.31.0"` with the documented CUDA 13 torch index), then install the package alone with no dependency resolution and a pinned version and digest:

```
uv pip install --python <env>/bin/python --no-deps --index-url https://test.pypi.org/simple/ "vllm-boltccl==<version>" --require-hashes -r hashes.txt
```

where `hashes.txt` holds `vllm-boltccl==<version> --hash=sha256:<digest of the wheel from SHA256SUMS>`. Do not use `--extra-index-url` with both indexes and do not use `--index-strategy unsafe-best-match` for this step. Then run the smoke check from the installation guide.

**Verification after upload.** The files and digests on the project page equal the release's `SHA256SUMS`; the PyPI attestation (PEP 740) is present; a clean environment installs with `uv pip install vllm-boltccl==<version>` on Linux x86_64 and on macOS arm64 and passes the smoke check; only then may the README and the installation page present the PyPI command (the documentation consistency test keeps it marked as planned until the change is made on purpose).

**Rollback.** Files on PyPI are immutable. A bad release is *yanked* (project page, Manage, Releases, Yank; pip and uv then skip it unless the version is pinned exactly) and fixed by a later version, exactly like a GitHub release; a deletion does not free the file name. Revoke the trusted publisher or disable the environment if the workflow itself is suspected.
