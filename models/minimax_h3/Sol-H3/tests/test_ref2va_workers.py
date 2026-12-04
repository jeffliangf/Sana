"""The H200 Ref2VA launch kit (ref2va_workers/): the sol_bsa launcher is the dense one with only the attention backend,
its record directory and comments changed, and both start the release and settings the supervisor accepts for a
Ref2VA worker. The sol_bsa validator also requires every rank's attention record."""
import ast
from pathlib import Path
import subprocess

KIT = Path(__file__).resolve().parents[1] / "ref2va_workers"


def code_lines(name):
    """The launcher without comments and blank lines."""
    return [line for line in (KIT / name).read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_launchers_parse():
    for name in ("launch-ref2va.sh", "launch-ref2va-solbsa.sh"):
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
