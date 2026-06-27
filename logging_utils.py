"""
Tee stdout to a timestamped log file so a multi-hour run survives a dropped
terminal/SSH session. tqdm progress bars write to stderr by default and are
left untouched, so the log file isn't spammed with progress-bar redraws.
"""

import os
import sys
from datetime import datetime


class _TimestampedTee:
    def __init__(self, console_stream, log_file):
        self.console = console_stream
        self.log_file = log_file
        self._buf = ""

    def write(self, data):
        self.console.write(data)
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            ts = datetime.now().strftime("%H:%M:%S")
            self.log_file.write(f"[{ts}] {line}\n")
        self.log_file.flush()

    def flush(self):
        self.console.flush()


def setup_logging(results_dir: str, filename: str = "pipeline.log") -> str:
    """Redirect stdout through a timestamped tee into results_dir/filename."""
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, filename)
    log_file = open(log_path, "a", encoding="utf-8")
    log_file.write(f"\n{'='*70}\nRun started {datetime.now().isoformat()}\n{'='*70}\n")
    sys.stdout = _TimestampedTee(sys.stdout, log_file)
    print(f"Logging to {log_path}")
    return log_path
