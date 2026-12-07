"""
End-to-end stop/resume tests (short real runs, ~1 min total).

A stop file makes a trainer save its resume state and exit with code 3; re-running the same
command must continue from the saved step and produce gap-free, duplicate-free eval.csv.
"""
import json
import os
import subprocess
import sys

import pandas as pd

from common.stopping import STOPPED_EXIT_CODE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(args, timeout=600):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def _check_eval(run_dir, expected_steps):
    ev = pd.read_csv(os.path.join(run_dir, "eval.csv"))
    assert ev.global_step.tolist() == expected_steps, ev.global_step.tolist()
    assert ev.train_time_s.is_monotonic_increasing


def test_sac_stop_and_resume(tmp_path):
    stop = tmp_path / "STOP"
    stop.touch()
    args = ["sac.train", "--env", "Hopper-v5", "--total-steps", "3000", "--learning-starts", "2500",
            "--eval-every", "1000", "--results-dir", str(tmp_path / "res"), "--resume",
            "--ckpt-dir", str(tmp_path / "resume"), "--stop-file", str(stop)]
    r1 = _run(args)
    assert r1.returncode == STOPPED_EXIT_CODE, r1.stdout + r1.stderr
    st = __import__("torch").load(tmp_path / "resume" / "state.pt", weights_only=False)
    assert st["global_step"] == 1000
    stop.unlink()
    r2 = _run(args)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "Resumed from step 1000" in r2.stdout
    run_dir = tmp_path / "res" / "Hopper-v5_seed1"
    assert json.load(open(run_dir / "done.json"))["global_step"] == 3000
    _check_eval(run_dir, [0, 1000, 2000, 3000])
    assert not (tmp_path / "resume" / "state.pt").exists()      # cleaned up after completion


def test_ppo_stop_and_resume(tmp_path):
    stop = tmp_path / "STOP"
    stop.touch()
    args = ["ppo.train", "--env", "Hopper-v5", "--total-steps", str(3 * 2048), "--eval-every", "2048",
            "--results-dir", str(tmp_path / "res"), "--resume", "--ckpt-dir", str(tmp_path / "resume"),
            "--stop-file", str(stop)]
    r1 = _run(args)
    assert r1.returncode == STOPPED_EXIT_CODE, r1.stdout + r1.stderr
    stop.unlink()
    r2 = _run(args)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "Resumed from update 1 (step 2048)" in r2.stdout
    run_dir = tmp_path / "res" / "Hopper-v5_seed1"
    _check_eval(run_dir, [0, 2048, 4096, 6144])
    tr = pd.read_csv(run_dir / "train.csv")
    assert tr["update"].tolist() == [1, 2, 3]


def test_queue_budget_pauses_then_completes(tmp_path):
    common = ["scripts.run_queue", "--where", "laptop", "--only", "ppo_Hopper-v5_seed1", "--workers", "1",
              "--total-steps", str(3 * 2048), "--results-root", str(tmp_path / "results"),
              "--resume-root", str(tmp_path / "resume")]
    r1 = _run(common + ["--budget-hours", "0.0005"])           # ~2 s budget
    state = json.load(open(tmp_path / "queue_state_laptop.json"))
    assert state["paused"] == ["ppo_Hopper-v5_seed1"], r1.stdout + r1.stderr
    r2 = _run(common)
    state = json.load(open(tmp_path / "queue_state_laptop.json"))
    assert "ppo_Hopper-v5_seed1" in state["finished"], r2.stdout + r2.stderr
    assert (tmp_path / "results" / "ppo" / "Hopper-v5_seed1" / "done.json").exists()
