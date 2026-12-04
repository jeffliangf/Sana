"""The H200 T2V/I2V SMD T2VA 4-step kit (t2va_smd4_workers/): its release builder added exactly the smd-t2va-4step entry
that adapter_profiles.json holds, its launcher stages that profile's file, and the submitter, the gateway unit and the
private pool name the same release and the 23 routed workers."""
import ast
import json
from pathlib import Path
import subprocess

from h3_runtime import adapters

KIT = Path(__file__).resolve().parents[1] / "t2va_smd4_workers"
RELEASE = "/home/jeff/sol-h3-h200/releases/20261204-t2va-smd4-0ac1ca7c546e/Sol-H3"


def string_constants(name):
    """The module-level string assignments of a kit script."""
    return {node.targets[0].id: node.value.value for node in ast.parse((KIT / name).read_text()).body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)}


def test_scripts_parse():
    for path in KIT.glob("*.sh"):
        subprocess.run(["bash", "-n", str(path)], check=True)
    for path in KIT.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))


def test_release_builder_added_the_committed_profile():
    built = string_constants("build_release.py")
    assert built["NAME"] == "smd-t2va-4step"
    assert (KIT.parent / "adapter_profiles.json").read_text().count(built["ENTRY"] + built["ANCHOR"]) == 1


def test_launcher_stages_the_profile_file():
    profile = adapters.get_profile("smd-t2va-4step", task="t2v")
    launch = (KIT / "launch.sh").read_text()
    assert "profiles=${2:-smd-t2va-4step}" in launch
    assert launch.count(f"/sol-h3-checkpoints/{profile.file}") == 2  # the staged copy and the node's copy
    assert f"!= {profile.bytes} ]]" in launch


def test_submitter_gateway_and_pool_agree():
    assert f"REL={RELEASE}\n" in (KIT / "submit_jobs.sh").read_text()
    unit = (KIT / "h3-t2va-smd4-gateway.service").read_text()
    assert f"WorkingDirectory={RELEASE}\n" in unit and f"{RELEASE}/gateway.py " in unit
    assert "ListenStream=10.2.201.187:18082" in (KIT / "h3-t2va-smd4-gateway.socket").read_text()
    workers = json.loads((KIT / "pool.json").read_text())["workers"]
    assert len(set(workers)) == 23 and "http://10.2.201.48:18083" not in workers  # the smd-e-8step parity worker
