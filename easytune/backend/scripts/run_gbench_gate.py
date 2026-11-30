from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

TERMINAL_STATUSES = {"completed", "gate_failed", "failed", "cancelled"}


def api_request(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
    token: str | None,
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        f"{base_url.rstrip('/')}{path}", data=body, headers=headers, method=method
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            content = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API {method} {path} returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"API {method} {path} failed: {exc}") from exc
    result = json.loads(content or b"{}")
    if not isinstance(result, dict):
        raise RuntimeError(f"API {method} {path} returned a non-object response.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start and poll the frozen EasyTune gBench GSM8K Gate or Full run."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=("gate", "full"), default="gate")
    parser.add_argument("--name")
    parser.add_argument("--base-model", default="local-qwen3.5-2b")
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--run-timeout", type=float, default=21600.0)
    parser.add_argument("--api-token", default=os.getenv("EASYTUNE_API_TOKEN"))
    args = parser.parse_args()

    if args.poll_interval <= 0 or args.request_timeout <= 0 or args.run_timeout <= 0:
        parser.error("timeouts and poll interval must be positive")

    name = args.name or (
        "GSM8K gBench Gate (limit=10)"
        if args.mode == "gate"
        else "GSM8K gBench Full (1319 samples)"
    )
    created = api_request(
        args.base_url,
        "POST",
        f"/api/benchmarks/runs/gbench/{args.mode}",
        {"name": name, "mode": args.mode, "base_model": args.base_model},
        args.api_token,
        args.request_timeout,
    )
    run_id = created.get("id")
    if not isinstance(run_id, int):
        raise RuntimeError(f"Create response has no integer run id: {created}")

    print(json.dumps({"event": "created", "run": created}, ensure_ascii=False))
    deadline = time.monotonic() + args.run_timeout
    last_snapshot: tuple[Any, ...] | None = None
    current = created

    while True:
        status = str(current.get("status") or "")
        progress = current.get("progress_json") or {}
        snapshot = (
            status,
            progress.get("worker_status"),
            progress.get("completed_requests"),
            progress.get("expected_items"),
            progress.get("percent"),
        )
        if snapshot != last_snapshot:
            print(
                json.dumps(
                    {
                        "event": "status",
                        "run_id": run_id,
                        "status": status,
                        "worker_status": progress.get("worker_status"),
                        "completed_requests": progress.get("completed_requests"),
                        "expected_items": progress.get("expected_items"),
                        "percent": progress.get("percent"),
                        "error": current.get("error_message"),
                    },
                    ensure_ascii=False,
                )
            )
            last_snapshot = snapshot
        if status in TERMINAL_STATUSES:
            print(json.dumps({"event": "finished", "run": current}, ensure_ascii=False, indent=2))
            return 0 if status == "completed" else 2
        if time.monotonic() >= deadline:
            print(
                f"Run {run_id} did not reach a terminal state within {args.run_timeout:g} seconds.",
                file=sys.stderr,
            )
            return 3
        time.sleep(args.poll_interval)
        current = api_request(
            args.base_url,
            "GET",
            f"/api/benchmarks/runs/{run_id}/gbench/status",
            None,
            args.api_token,
            args.request_timeout,
        )


if __name__ == "__main__":
    raise SystemExit(main())
