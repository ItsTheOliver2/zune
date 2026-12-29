#!/usr/bin/env python3
"""Download WikiText-2 raw-v1 through the Hugging Face dataset viewer API.

Downloads one page at a time to avoid hammering the public API. Partial split
files are kept and resumed after interruption or rate limiting.
"""
from __future__ import annotations

import email.utils
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
API = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100
MAX_ATTEMPTS = 12
MAX_BACKOFF_SECONDS = 180


def retry_delay(error: urllib.error.HTTPError, attempt: int) -> float:
    """Honor Retry-After when supplied; otherwise use capped exponential backoff."""
    retry_after = error.headers.get("Retry-After") if error.headers else None
    if retry_after:
        try:
            return max(1.0, float(retry_after))
        except ValueError:
            try:
                retry_at = email.utils.parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(1.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return min(2 ** attempt, MAX_BACKOFF_SECONDS)


def fetch_page(split: str, offset: int) -> tuple[int, list[str]]:
    params = urllib.parse.urlencode({
        "dataset": DATASET,
        "config": CONFIG,
        "split": split,
        "offset": offset,
        "length": PAGE_SIZE,
    })
    request = urllib.request.Request(
        f"{API}?{params}",
        headers={
            "User-Agent": "Zune-dataset-downloader/0.2",
            "Accept": "application/json",
        },
    )

    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.load(response)

            rows = payload.get("rows")
            total = payload.get("num_rows_total")
            if not isinstance(rows, list) or not isinstance(total, int):
                raise RuntimeError(
                    f"Unexpected API response for {split} at row {offset}"
                )

            texts = []
            for item in rows:
                text = item.get("row", {}).get("text")
                if not isinstance(text, str):
                    raise RuntimeError(
                        f"Missing text field in {split} at row {offset}"
                    )
                texts.append(text)
            return total, texts

        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError(
                    f"HTTP {exc.code} downloading {split} rows at offset {offset}"
                ) from exc
            delay = retry_delay(exc, attempt)
            print(
                f"    Hugging Face returned HTTP {exc.code}; "
                f"retrying in {delay:.0f}s "
                f"(attempt {attempt + 2}/{MAX_ATTEMPTS})...",
                flush=True,
            )
            time.sleep(delay)

        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError(
                    f"Failed to download {split} rows at offset {offset}: {exc}"
                ) from exc
            delay = min(2 ** attempt, MAX_BACKOFF_SECONDS)
            print(
                f"    Network/API error: {exc}; retrying in {delay}s "
                f"(attempt {attempt + 2}/{MAX_ATTEMPTS})...",
                flush=True,
            )
            time.sleep(delay)

    raise AssertionError("unreachable")


def count_completed_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as source:
        return sum(
            chunk.count(b"\n")
            for chunk in iter(lambda: source.read(1024 * 1024), b"")
        )


def download_split(split: str, destination: Path) -> None:
    print(f"  Fetching {split} split...", flush=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    # A complete existing file is reusable; otherwise resume the .part file.
    if destination.exists() and destination.stat().st_size > 0:
        print(f"  Already present: {destination}", flush=True)
        return

    total, _ = fetch_page(split, 0)
    written = count_completed_rows(temporary)
    if written > total:
        temporary.unlink()
        written = 0

    if written:
        print(f"  Resuming {split} at row {written:,} of {total:,}...", flush=True)

    mode = "a" if written else "w"
    with temporary.open(mode, encoding="utf-8", newline="\n") as output:
        while written < total:
            page_total, texts = fetch_page(split, written)
            if page_total != total:
                raise RuntimeError(f"Dataset size changed during {split} download")
            if not texts:
                raise RuntimeError(
                    f"Empty response before end of {split} at row {written}"
                )

            for text in texts:
                output.write(text.replace("\r", " ").replace("\n", " ") + "\n")
            written += len(texts)
            output.flush()
            print(f"    {split}: {written:,}/{total:,} rows", flush=True)

    if written != total or written == 0:
        raise RuntimeError(
            f"Incomplete {split} split: expected {total} rows, wrote {written}"
        )

    os.replace(temporary, destination)
    print(f"  Saved {written:,} rows to {destination}", flush=True)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: download-wikitext.py OUTPUT_DIRECTORY", file=sys.stderr)
        return 2

    output_dir = Path(sys.argv[1]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading WikiText-2 ({CONFIG}) from Hugging Face...")
    download_split("train", output_dir / "train.txt")
    download_split("validation", output_dir / "valid.txt")
    download_split("test", output_dir / "test.txt")
    print("WikiText-2 download complete.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"WikiText download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
