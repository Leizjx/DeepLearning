"""Stream subprocess logs into notebook output, including the original traceback."""
import subprocess
import sys
import time
import uuid
from pathlib import Path


def run_command(args, cwd, progress_interval=5.0):
    command = [sys.executable, "-X", "utf8", "-u", *map(str, args)]
    log_dir = Path(cwd) / "runs/notebook_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
    print(f"Nhật ký đầy đủ: {log_path}", flush=True)
    last_progress = 0.0
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process, \
            log_path.open("w", encoding="utf-8") as log:
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                # Preserve every line on disk but avoid flooding Colab with
                # thousands of carriage-return progress updates converted to LF.
                progress = "%" in line and "/" in line and not any(
                    word in line.lower() for word in ("error", "traceback", "exception"))
                now = time.monotonic()
                if progress and "100%" not in line and now - last_progress < progress_interval:
                    continue
                print(line, end="", flush=True)
                if progress:
                    last_progress = now
            returncode = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
