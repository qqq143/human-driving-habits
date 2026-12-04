"""Start a real localhost Streamlit server, probe it, then stop the child process."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    output = ROOT / "outputs" / "verification"
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
        f"--server.port={port}", "--server.address=127.0.0.1", "--server.headless=true",
        "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
    ]
    result = {"host": "127.0.0.1", "port": port, "status": "failed"}
    with (output / "streamlit.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUTF8": "1"},
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Streamlit exited before becoming healthy; see streamlit.log")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as response:
                        health_status = response.status
                        body = response.read().decode("utf-8")
                    if health_status == 200 and body.strip() == "ok":
                        break
                except (OSError, URLError):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("Streamlit did not become healthy within 30 seconds")
            with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
                page_status = response.status
                page = response.read().decode("utf-8")
            if page_status != 200 or "<html" not in page.lower():
                raise RuntimeError("Streamlit frontend did not return an HTML page")
            result.update(status="passed", health_http_status=health_status,
                          health_body=body.strip(), frontend_http_status=page_status)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            result["child_process_stopped"] = process.poll() is not None
            (output / "runtime_smoke.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
