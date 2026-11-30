from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = BACKEND_DIR / "configs" / "gbench" / "gbench-v0.5.0.manifest.json"
EXPECTED_VERSION = "0.5.0"
EXPECTED_COMMIT = "c44210a87c0737d5c5dd87152d2277f48725f201"
EXPECTED_WHEEL_SHA256 = "be0fbd02d65ce9555ea6a167fcdba9825e6c96819f90f85825c44e7d111fb859"
EXPECTED_WHEEL_URL = "https://github.com/google-deepmind/gbench/releases/download/v0.5.0/gbench-0.5.0-py3-none-any.whl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_wsl() -> bool:
    release = platform.release().lower()
    version = platform.version().lower()
    return platform.system() == "Linux" and ("microsoft" in release or "microsoft" in version)


def git_head(checkout: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def pip_freeze() -> str:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = []
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("gbench @ ") or line.lower() == "gbench==0.5.0":
            line = f"gbench @ {EXPECTED_WHEEL_URL}#sha256={EXPECTED_WHEEL_SHA256}"
        lines.append(line)
    return "\n".join(sorted(lines)) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify and freeze the isolated WSL gBench v0.5.0 environment."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock-output", type=Path)
    parser.add_argument("--wheel-cache-path", type=Path, required=True)
    parser.add_argument(
        "--source-checkout",
        type=Path,
        help="Optional gBench checkout whose HEAD must equal the frozen commit.",
    )
    args = parser.parse_args()

    if not is_wsl():
        raise RuntimeError("Run this script with the isolated gBench Python inside WSL.")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Expected Python 3.12, found {platform.python_version()}.")

    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != EXPECTED_VERSION:
        raise ValueError(f"Manifest gBench version is not {EXPECTED_VERSION}.")
    if manifest.get("git_commit") != EXPECTED_COMMIT:
        raise ValueError(f"Manifest commit is not {EXPECTED_COMMIT}.")
    if manifest.get("wheel_sha256") != EXPECTED_WHEEL_SHA256:
        raise ValueError("Manifest wheel SHA256 does not match the official GitHub release asset.")

    installed_version = importlib.metadata.version("gbench")
    if installed_version != EXPECTED_VERSION:
        raise RuntimeError(f"Installed gbench is {installed_version}, expected {EXPECTED_VERSION}.")

    wheel_path = args.wheel_cache_path.resolve()
    if not wheel_path.is_file():
        raise FileNotFoundError(wheel_path)
    wheel_sha256 = sha256_file(wheel_path)
    if wheel_sha256 != EXPECTED_WHEEL_SHA256:
        raise RuntimeError(
            f"Wheel SHA256 mismatch: {wheel_sha256} != {EXPECTED_WHEEL_SHA256}"
        )

    checkout_head = None
    if args.source_checkout:
        checkout = args.source_checkout.resolve()
        checkout_head = git_head(checkout)
        if checkout_head != EXPECTED_COMMIT:
            raise RuntimeError(f"gBench checkout is {checkout_head}, expected {EXPECTED_COMMIT}.")

    lock_path = (
        args.lock_output.resolve()
        if args.lock_output
        else manifest_path.parent / str(manifest["packages_lock"])
    )
    lock_text = pip_freeze()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(lock_text, encoding="utf-8")

    manifest.update(
        {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "python_verification": "verified in isolated WSL Python 3.12 environment",
            "platform": platform.platform(),
            "installed_gbench_version": installed_version,
            "verified_git_commit": EXPECTED_COMMIT,
            "source_checkout_head": checkout_head,
            "wheel_cache_path": str(wheel_path),
            "wheel_cache_sha256": wheel_sha256,
            "packages_lock": lock_path.name,
            "packages_lock_sha256": hashlib.sha256(lock_text.encode("utf-8")).hexdigest(),
            "frozen_at": datetime.now(UTC).isoformat(),
        }
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "lock": str(lock_path),
                "python": manifest["python"],
                "gbench": installed_version,
                "commit": EXPECTED_COMMIT,
                "wheel_sha256": wheel_sha256,
                "packages_lock_sha256": manifest["packages_lock_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
