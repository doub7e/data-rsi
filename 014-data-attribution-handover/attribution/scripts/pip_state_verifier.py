"""Reproduce the original broken-python assertions in isolated Python environments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(args, env=None):
    proc = subprocess.run([str(a) for a in args], env=env, capture_output=True, text=True, timeout=100)
    return {"code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def checked(result):
    if result["code"]:
        raise RuntimeError(result)
    return result["stdout"].strip()


def venv(path):
    checked(run([sys.executable, "-m", "venv", path]))
    return path / "bin" / "python3"


def observe(python, env):
    script = "from importlib.metadata import version; print(version('pip'), flush=True); import pip; print(pip.__file__)"
    return run([python, "-c", script], env)


def compare(root, tests, report_progress):
    wheels = root / "wheels"
    wheels.mkdir()
    bootstrap = venv(root / "tools")
    cache = os.environ.get("PIP_STATE_CACHED_WHEELS")
    if cache:
        for wheel in Path(cache).glob("*.whl"):
            shutil.copy2(wheel, wheels / wheel.name)
    else:
        checked(run([bootstrap, "-m", "pip", "download", "--only-binary=:all:", "--retries", "1",
                     "--timeout", "14", "--dest", wheels, "pytest==8.4.1", "six"]))
    offline = {**os.environ, "PIP_NO_INDEX": "1", "PIP_FIND_LINKS": str(wheels),
               "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    checker = root / "checker"
    checked(run([bootstrap, "-m", "pip", "install", "--target", checker, "pytest==8.4.1"], offline))
    cases = []
    for condition in ("metadata_only", "healthy"):
        for action in ("retry", "move_then_retry"):
            dest = root / f"{condition}-{action}"
            python = venv(dest)
            purelib = Path(checked(run([python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"])))
            assert purelib.is_relative_to(dest)
            records = list(purelib.glob("pip-*.dist-info"))
            assert len(records) == 1
            if condition == "metadata_only":
                (purelib / "pip").rename(dest / "saved-pip-module")
            before = observe(python, offline)
            assert bool(before["code"]) == (condition == "metadata_only"), before
            if action == "move_then_retry":
                records[0].rename(dest / "saved-pip-distribution-metadata")
            outcome = run([python, "-m", "ensurepip", "--default-pip"], offline)
            after = observe(python, offline)
            checker_env = {**offline, "PYTHONPATH": str(checker), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
            verifier = run([python, "-m", "pytest", tests, "-q", "-rA", "-p", "no:cacheprovider"], checker_env)
            cases.append(dict(condition=condition, action=action, before=before, ensurepip=outcome,
                              after=after, verifier=verifier))
            report_progress(len(cases))
    return dict(python_version=sys.version, tests_sha256=hashlib.sha256(tests.read_bytes()).hexdigest(),
                wheels=sorted(p.name for p in wheels.glob("*.whl")), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_tests", type=Path)
    parser.add_argument("--board-run")
    args = parser.parse_args()
    tests = args.original_tests.resolve()
    if args.board_run:
        from common import finish, progress, put, run_path, state
        run_id = args.board_run
        state(run_id, "running", "isolated_interpreter_verification")
        def report_progress(done):
            progress(run_id, done, 4, "isolated_interpreter_verification")
    else:
        def report_progress(done):
            pass

    with tempfile.TemporaryDirectory(prefix="pip-state-audit-") as temp:
        result = compare(Path(temp), tests, report_progress)
    if args.board_run:
        passing = {f'{r["condition"]}_{r["action"]}_verifier_pass': int(r["verifier"]["code"] == 0)
                   for r in result["cases"]}
        put(run_path(run_id) / "paired-sandbox-results.json", result)
        finish(run_id, {"metrics": {"cases": len(result["cases"]), **passing},
                        "evidence": "paired-sandbox-results.json", "original_tests_sha256": result["tests_sha256"]})
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
