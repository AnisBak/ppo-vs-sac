"""
CSV logging shared by both trainers.

Every run directory gets the same three files so analysis code is algorithm-agnostic:
  eval.csv      global_step, wall_time_s, train_time_s (wall time excluding evaluation), eval_mean, eval_std, eval_returns (';'-joined)
  train.csv     global_step, wall_time_s, sps, <algorithm-specific diagnostics>
  episodes.csv  global_step, episode_return, episode_length   (training episodes)
Files are opened in append mode when resuming so curves continue without a gap.
"""
import csv
import os

EVAL_FIELDS = ["global_step", "wall_time_s", "train_time_s", "eval_mean", "eval_std", "eval_returns"]
EP_FIELDS = ["global_step", "episode_return", "episode_length"]


class CSVLog:
    def __init__(self, path: str, fields: list[str], append: bool = False):
        exists = append and os.path.exists(path) and os.path.getsize(path) > 0
        self.f = open(path, "a" if exists else "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            self.w.writeheader()

    def write(self, row: dict) -> None:
        self.w.writerow(row)
        self.f.flush()

    def close(self) -> None:
        self.f.close()


class RunLogger:
    def __init__(self, out_dir: str, train_fields: list[str], append: bool = False):
        os.makedirs(out_dir, exist_ok=True)
        self.eval = CSVLog(os.path.join(out_dir, "eval.csv"), EVAL_FIELDS, append)
        self.train = CSVLog(os.path.join(out_dir, "train.csv"),
                            ["global_step", "wall_time_s", "sps"] + train_fields, append)
        self.episodes = CSVLog(os.path.join(out_dir, "episodes.csv"), EP_FIELDS, append)

    def log_eval(self, step: int, wall: float, train_time: float, returns: list[float]) -> float:
        import numpy as np
        mean = float(np.mean(returns))
        self.eval.write({"global_step": step, "wall_time_s": round(wall, 2),
                         "train_time_s": round(train_time, 2), "eval_mean": mean,
                         "eval_std": float(np.std(returns)),
                         "eval_returns": ";".join(f"{r:.2f}" for r in returns)})
        return mean

    def close(self) -> None:
        for log in (self.eval, self.train, self.episodes):
            log.close()


def truncate_csv_after(path: str, max_step: int) -> None:
    """When resuming from a checkpoint, drop rows logged after that checkpoint's step."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    header, body = rows[0], rows[1:]
    kept = [r for r in body if r and int(float(r[0])) <= max_step]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(kept)


class Timer:
    """Wall clock that can be paused, so evaluation time is excluded from compute cost."""

    def __init__(self, offset: float = 0.0, wall_offset: float = 0.0):
        import time
        self._time = time.perf_counter
        self.start = self._time()
        self.offset, self.wall_offset = offset, wall_offset
        self.paused_total, self._pause_start = 0.0, None

    def pause(self):
        self._pause_start = self._time()

    def resume(self):
        self.paused_total += self._time() - self._pause_start
        self._pause_start = None

    @property
    def wall(self) -> float:
        return self.wall_offset + self._time() - self.start

    @property
    def train(self) -> float:
        now = self._pause_start if self._pause_start is not None else self._time()
        return self.offset + now - self.start - self.paused_total
