from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

GBENCH_CLI: Path
ALLOWED_OUTPUT_ROOT: Path
JOBS: dict[str, dict[str, Any]] = {}
LOCK = threading.Lock()

FIXED_PREFIX = [
    "--evals-only", "--remote-endpoint", "http://127.0.0.1:8011/v1",
    "--tokenizer", "/mnt/d/interview/local-llm-validation/models/qwen3.5-2b-bf16",
    "--evals", "gsm8k", "--max-output-tokens", "65536",
    "--eval-n-shot", "8", "--eval-concurrency", "1", "--attempt-count", "1",
    "--temperature", "0",
]


def validate_command(command: list[str]) -> str:
    if not command or command[0] != str(GBENCH_CLI):
        raise ValueError("command must use the frozen gbench CLI")
    args = command[1:]
    if args[: len(FIXED_PREFIX)] != FIXED_PREFIX:
        raise ValueError("gbench arguments do not match the frozen Academic Static protocol")
    tail = args[len(FIXED_PREFIX) :]
    mode = "full"
    if tail[:2] == ["--eval-limit", "10"]:
        mode, tail = "gate", tail[2:]
    if len(tail) != 2 or tail[0] != "--results-dir":
        raise ValueError("only the frozen Gate/Full command is allowed")
    output = Path(tail[1]).resolve()
    if output != ALLOWED_OUTPUT_ROOT and ALLOWED_OUTPUT_ROOT not in output.parents:
        raise ValueError("results directory is outside the allowed output root")
    return mode


def _payload(payload: dict[str, Any]) -> tuple[list[str], Path, int, str]:
    command = payload.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError("command must be a non-empty list")
    command = [str(value) for value in command]
    mode = validate_command(command)
    log_path = Path(str(payload.get("log_path") or "")).resolve()
    if ALLOWED_OUTPUT_ROOT not in log_path.parents:
        raise ValueError("log path is outside the allowed output root")
    timeout = int(payload.get("timeout", 21600))
    if timeout < 60 or timeout > 43200:
        raise ValueError("timeout must be between 60 and 43200 seconds")
    return command, log_path, timeout, mode


def _public(job: dict[str, Any]) -> dict[str, Any]:
    process = job.get("_process")
    if process is not None and job["status"] == "running" and process.poll() is not None:
        job["returncode"] = process.returncode
        job["status"] = "completed" if process.returncode == 0 else "failed"
        job["completed_at"] = time.time()
    return {key: job.get(key) for key in ("job_id", "status", "mode", "returncode", "started_at", "completed_at", "timeout", "log_path", "error")}


def _monitor(job_id: str) -> None:
    with LOCK:
        job, process = JOBS[job_id], JOBS[job_id]["_process"]
    try:
        code = process.wait(timeout=job["timeout"])
        status, error = ("completed", None) if code == 0 else ("failed", f"gbench exited with {code}")
    except subprocess.TimeoutExpired:
        process.kill()
        code, status, error = process.wait(), "timed_out", f"gbench exceeded {job['timeout']} seconds"
    with LOCK:
        job["_log"].close()
        job.update(returncode=code, status=status, error=error, completed_at=time.time())


def start_job(payload: dict[str, Any]) -> dict[str, Any]:
    command, log_path, timeout, mode = _payload(payload)
    job_id = str(payload.get("job_id") or f"gbench-{uuid4().hex}")
    if not job_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in job_id):
        raise ValueError("invalid job_id")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK:
        if any(job["status"] == "running" for job in JOBS.values()):
            raise RuntimeError("another gbench job is already running")
        handle = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
        JOBS[job_id] = {"job_id": job_id, "status": "running", "mode": mode, "timeout": timeout, "log_path": str(log_path), "started_at": time.time(), "_process": process, "_log": handle}
        result = _public(JOBS[job_id])
    threading.Thread(target=_monitor, args=(job_id,), daemon=True).start()
    return result


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self.send_json(200, {"status": "ready", "gbench_cli": str(GBENCH_CLI), "allowed_output_root": str(ALLOWED_OUTPUT_ROOT)})
            return
        if path.startswith("/jobs/"):
            with LOCK:
                job = JOBS.get(path.removeprefix("/jobs/").strip())
                self.send_json(200, _public(job)) if job else self.send_json(404, {"detail": "Job not found"})
            return
        self.send_json(404, {"detail": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        try:
            if path == "/jobs":
                self.send_json(202, start_job(payload)); return
            if path.startswith("/jobs/") and path.endswith("/cancel"):
                job_id = path.removeprefix("/jobs/").removesuffix("/cancel").strip("/")
                with LOCK:
                    job = JOBS.get(job_id)
                    if not job: raise KeyError(job_id)
                    if job["status"] == "running": job["_process"].terminate(); job["status"] = "cancelling"
                    result = _public(job)
                self.send_json(200, result); return
            self.send_json(404, {"detail": "Not found"})
        except Exception as exc:
            self.send_json(400, {"detail": f"{type(exc).__name__}: {exc}"})

    def send_json(self, status: int, body: dict[str, Any]) -> None:
        content = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(content))); self.end_headers(); self.wfile.write(content)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gbench-cli", type=Path, required=True)
    parser.add_argument("--allowed-output-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    global GBENCH_CLI, ALLOWED_OUTPUT_ROOT
    GBENCH_CLI, ALLOWED_OUTPUT_ROOT = args.gbench_cli.resolve(), args.allowed_output_root.resolve()
    if not GBENCH_CLI.exists(): raise FileNotFoundError(GBENCH_CLI)
    ALLOWED_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
