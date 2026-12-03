"""Run the skasim end-to-end validation suite.

    python -m validation.run [--only CASE ...] [--out DIR] [--keep]

Run from the repository root in the runtime environment (Karabo, OSKAR,
WSClean, CASA), or through ``validation/docker.sh``. Exit status: 0 when every
check passes, 1 when any check fails or a case errors or times out, 2 when the
environment is not usable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .cases import CASES, CASES_BY_NAME, REPO_ROOT, SEED
from .checks import FAIL, PASS, CheckResult
from .report import (
    ERROR,
    TIMEOUT,
    CaseResult,
    case_figure,
    print_case,
    print_summary,
    write_json,
    write_markdown,
)

THRESHOLDS = Path(__file__).with_name("thresholds.toml")


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #


def _cmd_output(argv: list[str]) -> str:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (out.stdout or out.stderr).strip()


def git_info() -> dict:
    """Commit, branch and dirty flag; the Docker wrapper passes them in."""
    if os.environ.get("VALIDATION_GIT_COMMIT"):
        return {
            "commit": os.environ["VALIDATION_GIT_COMMIT"],
            "branch": os.environ.get("VALIDATION_GIT_BRANCH", "?"),
            "dirty": os.environ.get("VALIDATION_GIT_DIRTY") == "1",
        }
    git = ["git", "-C", str(REPO_ROOT)]
    return {
        "commit": _cmd_output(git + ["rev-parse", "--short=12", "HEAD"]) or "unknown",
        "branch": _cmd_output(git + ["rev-parse", "--abbrev-ref", "HEAD"]) or "?",
        "dirty": bool(
            _cmd_output(git + ["status", "--porcelain", "--untracked-files=no"])
        ),
    }


def environment() -> tuple[dict, list[str]]:
    """Versions of the code and tools under test, plus setup problems."""
    problems = []
    env: dict = {"python": sys.version.split()[0], "git": git_info(), "tools": {}}
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import skasim, karabo, numpy; "
            "print(skasim.__file__); print(karabo.__version__); "
            "print(numpy.__version__)",
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        problems.append("cannot import skasim and karabo: " + probe.stderr[-300:])
        env.update(skasim_path="?")
    else:
        path, karabo, numpy_version = probe.stdout.split()[-3:]
        env.update(skasim_path=str(Path(path).parent))
        env["tools"].update(karabo=karabo, numpy=numpy_version)
        expected = REPO_ROOT / "src" / "skasim"
        if Path(path).parent.resolve() != expected.resolve():
            problems.append(
                f"skasim is imported from {Path(path).parent}, not from this "
                f"checkout ({expected}); set PYTHONPATH={REPO_ROOT / 'src'}"
            )
    wsclean = _cmd_output(["wsclean", "--version"]).splitlines()
    oskar = _cmd_output(["oskar_sim_interferometer", "--version"])
    for name, found in (("wsclean", wsclean), ("oskar_sim_interferometer", oskar)):
        if not found:
            problems.append(f"{name} not found on PATH")
    env["tools"]["wsclean"] = next(
        (w.split("version")[-1].strip() for w in wsclean if "version" in w), "?"
    )
    env["tools"]["oskar"] = oskar.split()[-1] if oskar else "?"
    try:
        import casatasks

        env["tools"]["casatasks"] = casatasks.version_string()
    except Exception as exc:  # noqa: BLE001 - any import failure is a setup error
        problems.append(f"casatasks not importable: {exc}")
    return env, problems


# --------------------------------------------------------------------------- #
# one case
# --------------------------------------------------------------------------- #


def run_case(case, case_dir: Path, thresholds: dict, timeout: float) -> CaseResult:
    from .evaluate import evaluate_run

    start = time.monotonic()
    result = CaseResult(case.name, case.title, case.summary, ERROR, 0.0)
    inputs = case_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([SEED, [c.name for c in CASES].index(case.name)])
    try:
        config, truth = case.build(inputs, rng)
    except Exception as exc:  # noqa: BLE001
        result.message = f"input generation failed: {exc}"
        (case_dir / "generator-error.txt").write_text(traceback.format_exc())
        result.elapsed_s = time.monotonic() - start
        return result
    (case_dir / "config.json").write_text(json.dumps(config, indent=2))
    (case_dir / "truth.json").write_text(json.dumps(truth, indent=2))

    log_path = case_dir / "skasim-console.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    with log_path.open("w") as log:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "skasim.cli", "--config", "config.json"],
                cwd=case_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=env,
            )
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            returncode = None
    run_dir = case_dir / "run"
    if returncode is None:
        result.status = TIMEOUT
        result.message = f"skasim exceeded the {timeout:.0f} s case limit"
        result.elapsed_s = time.monotonic() - start
        return result

    result.results.append(
        CheckResult(
            "skasim exited cleanly",
            PASS if returncode == 0 else FAIL,
            detail=f"exit status {returncode}",
            level="run",
        )
    )
    if returncode != 0:
        tail = log_path.read_text(errors="replace").strip().splitlines()[-3:]
        result.message = " / ".join(tail)[-400:]
    try:
        evaluation = evaluate_run(run_dir, truth, config, thresholds)
        result.results += evaluation.results
        if evaluation.figure is not None:
            png = case_dir.name + ".png"
            result.caption = case_figure(
                evaluation.figure,
                truth["components"],
                case_dir.parent / png,
                case.title,
            )
            result.figure = png
    except Exception as exc:  # noqa: BLE001 - report, never crash the suite
        result.results.append(
            CheckResult("evaluation", FAIL, detail=f"{type(exc).__name__}: {exc}")
        )
        (case_dir / "evaluation-error.txt").write_text(traceback.format_exc())
    ok = all(r.status == PASS for r in result.results)
    result.status = PASS if ok else FAIL
    result.elapsed_s = time.monotonic() - start
    return result


def cleanup(case_dir: Path, passed: bool) -> None:
    """Drop bulky products; a failed case keeps its FITS images for inspection.

    Generated inputs, measurement sets and CASA images always go. Configs,
    truth, logs, manifests, weblogs and previews always stay.
    """
    shutil.rmtree(case_dir / "inputs", ignore_errors=True)
    for pattern in ("**/*.MS", "**/*.ms", "**/*.image", "**/*.tt0", "**/*.tt1"):
        for path in case_dir.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
    if passed:
        for path in case_dir.glob("**/*.fits"):
            path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", metavar="CASE", choices=CASES_BY_NAME)
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument(
        "--keep", action="store_true", help="keep inputs and measurement sets"
    )
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    args = parser.parse_args(argv)

    if args.list:
        for case in CASES:
            print(f"{case.name:<18} {case.summary}")
        return 0

    thresholds = tomllib.loads(THRESHOLDS.read_text())
    started = datetime.now(timezone.utc)
    env, problems = environment()
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    out = args.out or REPO_ROOT / "validation-runs" / f"{stamp}-{env['git']['commit']}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"skasim validation -> {out}")
    print(
        f"commit {env['git']['commit']} on {env['git']['branch']}"
        + (" (DIRTY working tree)" if env["git"]["dirty"] else "")
    )
    print(f"skasim from {env.get('skasim_path')}; tools {env['tools']}")
    if problems:
        for problem in problems:
            print(f"setup problem: {problem}", file=sys.stderr)
        return 2

    selected = [CASES_BY_NAME[n] for n in args.only] if args.only else CASES
    timeout = float(thresholds["run"]["case_timeout_s"])
    budget = float(thresholds["run"]["budget_s"])
    t0 = time.monotonic()
    results = []
    for case in selected:
        print(f"\n== {case.name}: {case.summary}", flush=True)
        case_dir = out / case.name
        if case_dir.exists():
            shutil.rmtree(case_dir)
        result = run_case(case, case_dir, thresholds, timeout)
        if not args.keep:
            cleanup(case_dir, passed=result.status == PASS)
        print_case(result)
        results.append(result)

    elapsed = time.monotonic() - t0
    overall = PASS if all(r.status == PASS for r in results) else FAIL
    meta = {
        "overall": overall,
        "started_utc": started.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": elapsed,
        "budget_s": budget,
        "thresholds_file": str(THRESHOLDS.relative_to(REPO_ROOT)),
        "cases_run": [c.name for c in selected],
    }
    write_markdown(out / "validation-report.md", env, results, meta)
    write_json(out / "validation-report.json", env, results, meta)
    print_summary(results, elapsed, budget)
    print(f"\n{overall}: report at {out / 'validation-report.md'}")
    return 0 if overall == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
