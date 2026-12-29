#!/usr/bin/env python3
"""Download WikiText-2 raw-v1 through the Hugging Face dataset viewer API."""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
API = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100
WORKERS = 6
RETRIES = 5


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
        headers={"User-Agent": "Zune-dataset-downloader/0.1"},
    )

    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            rows = payload.get("rows")
            total = payload.get("num_rows_total")
            if not isinstance(rows, list) or not isinstance(total, int):
                raise RuntimeError(f"Unexpected API response for {split} at row {offset}")
            texts = []
            for item in rows:
                text = item.get("row", {}).get("text")
                if not isinstance(text, str):
                    raise RuntimeError(f"Missing text field in {split} at row {offset}")
                texts.append(text)
            return total, texts
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt + 1 == RETRIES:
                raise RuntimeError(
                    f"Failed to download {split} rows at offset {offset}: {exc}"
                ) from exc
            time.sleep(min(2 ** attempt, 16))

    raise AssertionError("unreachable")


def download_split(split: str, destination: Path) -> None:
    print(f"  Fetching {split} split...", flush=True)
    total, first_page = fetch_page(split, 0)
    offsets = range(PAGE_SIZE, total, PAGE_SIZE)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    written = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            with temporary.open("w", encoding="utf-8", newline="\n") as output:
                # executor.map preserves offset order while downloading pages concurrently.
                for page_total, texts in pool.map(
                    lambda offset: fetch_page(split, offset), offsets
                ):
                    if page_total != total:
                        raise RuntimeError(f"Dataset size changed during {split} download")
                    for text in texts:
                        output.write(text.replace("\r", " ").replace("\n", " ") + "\n")
                        written += 1

        if written != total or written == 0:
            raise RuntimeError(
                f"Incomplete {split} split: expected {total} rows, wrote {written}"
            )
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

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
