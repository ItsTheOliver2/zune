#!/usr/bin/env python3
"""Download the three WikiText-2 raw-v1 splits from a static file mirror.

The mirror serves the original plain-text split files directly, avoiding the
Hugging Face rows API and its pagination/rate limits. The training split is
SHA-256 checked against the published digest for the original WikiText-2 file.
"""
from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://cosmo.zip/pub/datasets/wikitext-2-raw/"
FILES = {
    "wiki.train.raw": ("train.txt", 10_940_747,
                       "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57"),
    "wiki.valid.raw": ("valid.txt", 1_146_846, None),
    "wiki.test.raw": ("test.txt", 1_290_590, None),
}
MAX_ATTEMPTS = 4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(source_name: str, destination: Path, expected_size: int,
                  expected_sha256: str | None) -> None:
    url = BASE_URL + source_name
    temporary = destination.with_suffix(destination.suffix + ".part")

    if destination.exists() and destination.stat().st_size == expected_size:
        if expected_sha256 is None or sha256_file(destination) == expected_sha256:
            print(f"  Already verified: {destination.name}", flush=True)
            return
        destination.unlink()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(f"  Downloading {source_name}...", flush=True)
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Zune-WikiText-downloader/0.3"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != expected_size:
                    raise RuntimeError(
                        f"Unexpected size for {source_name}: server reports {length} bytes"
                    )
                with temporary.open("wb") as output:
                    total = 0
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        total += len(chunk)

            if total != expected_size:
                raise RuntimeError(
                    f"Incomplete {source_name}: expected {expected_size} bytes, got {total}"
                )

            if expected_sha256 is not None:
                actual = sha256_file(temporary)
                if actual != expected_sha256:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {source_name}: {actual}"
                    )

            temporary.replace(destination)
            print(f"  Saved and verified {destination.name} ({total:,} bytes)", flush=True)
            return

        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            temporary.unlink(missing_ok=True)
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"Could not download {source_name}: {exc}") from exc
            delay = min(2 ** attempt, 30)
            print(
                f"  Download failed: {exc}; retrying in {delay}s "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS})...",
                flush=True,
            )
            time.sleep(delay)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: download-wikitext.py OUTPUT_DIRECTORY", file=sys.stderr)
        return 2

    output_dir = Path(sys.argv[1]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading WikiText-2 raw-v1 from the static file mirror...")
    print(f"Source: {BASE_URL}")

    for source_name, (output_name, expected_size, expected_hash) in FILES.items():
        download_file(
            source_name,
            output_dir / output_name,
            expected_size,
            expected_hash,
        )

    print("WikiText-2 download complete.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"WikiText download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
