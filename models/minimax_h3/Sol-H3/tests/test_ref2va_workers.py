"""The H200 Ref2VA launch kit (ref2va_workers/): the sol_bsa launcher is the dense one with only the attention backend,
its record directory and comments changed; the 4-step launcher is the sol_bsa one with only the adapter profile, the
release and the record changed, and its preflight requires the 4-step LoRA instead of the 8-step one. The sol_bsa
validators require every rank's attention record, the 4-step one also 4 forwards and no dense call."""
import ast
import json
from pathlib import Path
import subprocess

KIT = Path(__file__).resolve().parents[1] / "ref2va_workers"


def code_lines(name):
    """The launcher without comments and blank lines."""
    return [line for line in (KIT / name).read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_launchers_parse():
    for name in ("launch-ref2va.sh", "launch-ref2va-solbsa.sh", "launch-ref2va-smd4-solbsa.sh", "build_release.sh"):
        subprocess.run(["bash", "-n", str(KIT / name)], check=True)


def test_sol_bsa_launcher_changes_only_the_attention_backend_and_record():
    dense, sparse = code_lines("launch-ref2va.sh"), code_lines("launch-ref2va-solbsa.sh")
    assert len(dense) == len(sparse)
    changed = [(a, b) for a, b in zip(dense, sparse) if a != b]
    assert len(changed) == 3, changed
    (here_dense, here_sparse), (env_dense, env_sparse), (echo_dense, echo_sparse) = changed
    assert here_dense.endswith("/unified-ref2va-20261128") and here_sparse.endswith("/ref2va-solbsa-20261203")
    assert env_dense.replace("H3_ATTENTION_BACKEND=dense", "H3_ATTENTION_BACKEND=sol_bsa") == env_sparse
    assert echo_sparse.replace(" attention $H3_ATTENTION_BACKEND,", "") == echo_dense
    for line in ("H3_ADAPTER_PROFILE=smd-ref2va-8step", "H3_GATE_FAILURE=off", "H3_ASYNC_PUBLICATION=1"):
        assert line in env_sparse
    release = "H3_CODE_DIR=/home/jeff/sol-h3-h200/releases/20261124-ref2va-av-0ecc04708fcc/Sol-H3"
    assert any(release in line for line in sparse)


def test_scripts_compile():
    for path in KIT.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))


def test_sol_bsa_validator_requires_sparse_attention_records():
    source = (KIT / "validate_solbsa_workers.py").read_text()
    assert 'all(a is not None for a in r["attention"])' in source
    assert 'not r.get("used_gate_fallback")' in source


def test_smd4_launcher_changes_only_the_profile_release_and_record():
    eight, four = code_lines("launch-ref2va-solbsa.sh"), code_lines("launch-ref2va-smd4-solbsa.sh")
    assert len(eight) == len(four)
    changed = [(a, b) for a, b in zip(eight, four) if a != b]
    assert len(changed) == 3, changed
    (here_8, here_4), (code_8, code_4), (env_8, env_4) = changed
    assert here_8.endswith("/ref2va-solbsa-20261203") and here_4.endswith("/ref2va-smd4-solbsa-20261204")
    assert code_8.endswith("/20261124-ref2va-av-0ecc04708fcc/Sol-H3")
    assert code_4.endswith("/20261204-ref2va-smd4-8689e2b37868/Sol-H3")
    assert env_8.replace("smd-ref2va-8step", "smd-ref2va-4step") == env_4
    assert "H3_ATTENTION_BACKEND=sol_bsa" in env_4 and "H3_GATE_FAILURE=off" in env_4


def test_smd4_preflight_requires_the_4step_lora_instead():
    def code(name):  # the non-blank lines after the module docstring, which records the copy
        source = (KIT / name).read_text()
        return [line for line in source.splitlines()[ast.parse(source).body[0].end_lineno:] if line.strip()]

    eight, four = code("preflight-ref2va.py"), code("preflight-ref2va-smd4.py")
    assert len(eight) == len(four)
    changed = [(a, b) for a, b in zip(eight, four) if a != b]
    assert changed == [("            \"lora\": (ref2va / \"SMD-MiniMax-H3-Ref2VA-8step/smd_lora.safetensors\").exists(),",
                        "            \"lora\": (ref2va / \"SMD-MiniMax-H3-Ref2VA-4step/smd_lora.safetensors\").exists(),")]


def test_smd4_validator_and_staging_match_the_profile():
    profiles = json.loads((KIT.parent / "adapter_profiles.json").read_text())["profiles"]
    profile = profiles["smd-ref2va-4step"]
    stage = (KIT / "stage_smd4_lora.py").read_text()
    assert profile["sha256"] in stage and str(profile["bytes"]) in stage and profile["source"]["revision"] in stage
    assert profile["file"].split("/")[0] in stage
    validator = (KIT / "validate_smd4_workers.py").read_text()
    assert 'PROFILE, FORWARDS = "smd-ref2va-4step", 4' in validator
    assert 'a.get("dense_calls") == 0' in validator and 'r.get("transformer_forwards") == FORWARDS' in validator
