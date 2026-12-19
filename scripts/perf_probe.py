"""Reusable live performance probe across Phases 1-6 (RSS + CPU% via psutil over full process tree)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import psutil


PHASE_SCENARIOS: dict[int, list[tuple[str, float, float]]] = {
    # (scenario_name, max_rss_mb, max_avg_cpu_pct)
    1: [
        ("collapsed-idle", 180.0, 2.0),
        ("expanded-idle", 180.0, 2.0),
    ],
    2: [
        ("roaming", 180.0, 8.0),
        ("perched-idle", 180.0, 2.0),
    ],
    3: [
        ("studio-open-hud", 180.0, 4.0),
        ("studio-closed", 180.0, 2.0),
    ],
    4: [
        ("mic-closed-idle", 180.0, 2.0),
        ("ptt-active", 180.0, 5.0),
        ("tts-playing", 180.0, 6.0),
    ],
    5: [
        ("guard-on-idle", 180.0, 4.5),
    ],
    6: [
        ("screen-agent-run", 180.0, 8.0),
    ],
}


def _get_tree_procs(root_pid: int) -> list[psutil.Process]:
    root = psutil.Process(root_pid)
    procs = [root]
    try:
        procs.extend(root.children(recursive=True))
    except psutil.NoSuchProcess:
        pass
    return procs


def _terminate_tree(root_pid: int) -> None:
    try:
        procs = _get_tree_procs(root_pid)
    except psutil.NoSuchProcess:
        return
    for p in reversed(procs):
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=4)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def sample_scenario(
    python_exe: Path,
    main_py: Path,
    scenario: str,
    warmup_sec: int = 10,
    sample_sec: int = 30,
) -> dict[str, object]:
    env = os.environ.copy()
    env.pop("QT_QPA_PLATFORM", None)  # Live run!

    proc = subprocess.Popen(
        [str(python_exe), str(main_py), "--perf-scenario", scenario],
        cwd=str(main_py.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        time.sleep(max(1, warmup_sec))
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(
                f"App exited early during '{scenario}' with code {proc.returncode}: "
                f"{err.decode('utf-8', errors='replace')[:400]}"
            )

        tree = _get_tree_procs(proc.pid)
        # Target the actual Python interpreter process (or sum tree)
        for p in tree:
            try:
                p.cpu_percent(interval=None)
            except psutil.NoSuchProcess:
                pass

        rss_samples: list[float] = []
        cpu_samples: list[float] = []
        logical_cpus = psutil.cpu_count(logical=True) or 1

        for _ in range(max(1, sample_sec)):
            if proc.poll() is not None:
                raise RuntimeError(f"App exited during '{scenario}' with code {proc.returncode}")
            time.sleep(1.0)
            tree = _get_tree_procs(proc.pid)
            # If venv launcher spawned a child python.exe, ignore the 3MB shim or sum real python procs
            children = [p for p in tree if p.pid != proc.pid]
            measured = children if children else tree
            rss_bytes = 0
            cpu_sum = 0.0
            for p in measured:
                try:
                    rss_bytes += p.memory_info().rss
                    cpu_sum += p.cpu_percent(interval=None)
                except psutil.NoSuchProcess:
                    pass
            rss_samples.append(rss_bytes / (1024.0 * 1024.0))
            cpu_samples.append(cpu_sum / float(logical_cpus))

        return {
            "scenario": scenario,
            "samples": len(rss_samples),
            "rss_avg_mb": round(sum(rss_samples) / len(rss_samples), 2),
            "rss_max_mb": round(max(rss_samples), 2),
            "cpu_avg_pct": round(sum(cpu_samples) / len(cpu_samples), 2),
            "cpu_max_pct": round(max(cpu_samples), 2),
        }
    finally:
        _terminate_tree(proc.pid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jimmy Desktop Live Performance Probe")
    parser.add_argument("--phase", type=int, required=True, choices=sorted(PHASE_SCENARIOS))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--duration", type=int, default=30)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    python_exe = repo_root / ".venv" / "Scripts" / "python.exe"
    main_py = repo_root / "main.py"

    appdata = Path(os.environ.get("APPDATA", str(Path.home()))) / "JimmyDesktop"
    out_dir = appdata / "diagnostics" / f"phase{args.phase}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    all_ok = True
    print(f"\n=== Phase {args.phase} Live Perf Probe (warmup={args.warmup}s, sample={args.duration}s) ===")
    print(f"{'Scenario':20s} | {'RSS Avg':>8s} | {'RSS Max':>8s} | {'CPU Avg':>8s} | {'CPU Max':>8s} | {'Status':6s}")
    print("-" * 72)

    for scenario, max_rss, max_cpu in PHASE_SCENARIOS[args.phase]:
        res = sample_scenario(python_exe, main_py, scenario, warmup_sec=args.warmup, sample_sec=args.duration)
        ok = res["rss_max_mb"] <= max_rss and res["cpu_avg_pct"] <= max_cpu
        if not ok:
            all_ok = False
        res["budget_rss_mb"] = max_rss
        res["budget_cpu_pct"] = max_cpu
        res["status"] = "PASS" if ok else "FAIL"
        rows.append(res)
        print(
            f"{scenario:20s} | {res['rss_avg_mb']:6.1f}MB | {res['rss_max_mb']:6.1f}MB | "
            f"{res['cpu_avg_pct']:6.2f}% | {res['cpu_max_pct']:6.2f}% | {res['status']:6s}"
        )

    out_json = out_dir / "perf_probe.json"
    out_json.write_text(json.dumps({"phase": args.phase, "overall_pass": all_ok, "results": rows}, indent=2), encoding="utf-8")
    print(f"Saved perf table -> {out_json}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
