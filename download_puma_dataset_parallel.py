#!/usr/bin/env python3
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


USER_AGENT = "Codex PUMA dataset downloader"


def format_bytes(value):
    value = float(value)
    if value >= 1024 ** 3:
        return f"{value / (1024 ** 3):.2f} GB"
    if value >= 1024 ** 2:
        return f"{value / (1024 ** 2):.2f} MB"
    if value >= 1024:
        return f"{value / 1024:.2f} KB"
    return f"{value:.0f} B"


def http_json(url, timeout):
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def md5_file(path, block_size=8 * 1024 * 1024):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verified_file(path, expected_size, expected_md5):
    if not path.exists() or path.stat().st_size != expected_size:
        return False
    return md5_file(path).lower() == expected_md5.lower()


def safe_name(name):
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
    return "".join(ch if ch in allowed else "_" for ch in name)


def part_downloaded_bytes(part):
    final_path = part["path"]
    temp_path = part["temp_path"]
    if final_path.exists():
        return min(final_path.stat().st_size, part["size"])
    if temp_path.exists():
        return min(temp_path.stat().st_size, part["size"])
    return 0


def build_parts(parts_dir, total_size, chunk_size):
    parts = []
    start = 0
    index = 0
    while start < total_size:
        end = min(start + chunk_size - 1, total_size - 1)
        part_path = parts_dir / f"part_{index:05d}.bin"
        parts.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "size": end - start + 1,
                "path": part_path,
                "temp_path": Path(str(part_path) + ".tmp"),
            }
        )
        start = end + 1
        index += 1
    return parts


def normalize_part(part):
    path = part["path"]
    temp_path = part["temp_path"]
    expected = part["size"]

    if path.exists() and path.stat().st_size != expected:
        path.unlink()
    if temp_path.exists():
        temp_size = temp_path.stat().st_size
        if temp_size == expected:
            os.replace(temp_path, path)
        elif temp_size > expected:
            temp_path.unlink()


def retry_delay(attempt, http_error=None):
    if http_error is not None:
        retry_after = http_error.headers.get("Retry-After")
        if retry_after:
            try:
                return max(1, min(120, int(retry_after)))
            except ValueError:
                pass
    return min(60, 2 ** min(attempt, 5))


def download_part(url, part, timeout, retries):
    normalize_part(part)
    if part["path"].exists():
        return part["index"]

    temp_path = part["temp_path"]

    for attempt in range(retries + 1):
        have = temp_path.stat().st_size if temp_path.exists() else 0
        if have == part["size"]:
            os.replace(temp_path, part["path"])
            return part["index"]
        if have > part["size"]:
            temp_path.unlink()
            have = 0

        range_start = part["start"] + have
        range_header = f"bytes={range_start}-{part['end']}"
        req = Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Range": range_header,
            },
        )

        try:
            with urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None)
                if status != 206:
                    raise RuntimeError(f"server returned HTTP {status} for range {range_header}")

                mode = "ab" if have else "wb"
                with temp_path.open(mode + "") as out:
                    while True:
                        block = resp.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)

            size = temp_path.stat().st_size if temp_path.exists() else 0
            if size == part["size"]:
                os.replace(temp_path, part["path"])
                return part["index"]
            raise RuntimeError(f"incomplete chunk {part['index']}: {size}/{part['size']} bytes")

        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == retries:
                raise
            time.sleep(retry_delay(attempt, exc))
        except (RuntimeError, URLError, TimeoutError, socket.timeout, OSError) as exc:
            if attempt == retries:
                raise RuntimeError(f"chunk {part['index']} failed after retries: {exc}") from exc
            time.sleep(retry_delay(attempt))

    raise RuntimeError(f"chunk {part['index']} failed unexpectedly")


def assemble(parts, destination):
    assembling = Path(str(destination) + ".assembling")
    if assembling.exists():
        assembling.unlink()

    with assembling.open("wb") as out:
        for part in sorted(parts, key=lambda item: item["index"]):
            with part["path"].open("rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)

    if destination.exists():
        destination.unlink()
    os.replace(assembling, destination)


def print_progress(name, parts, total_size, start_time, workers, pending):
    downloaded = sum(part_downloaded_bytes(part) for part in parts)
    elapsed = max(1.0, time.time() - start_time)
    speed = downloaded / elapsed
    percent = min(100.0, downloaded * 100.0 / total_size)
    message = (
        f"Progress {name}: {percent:5.1f}% "
        f"({format_bytes(downloaded)}/{format_bytes(total_size)}) "
        f"at {format_bytes(speed)}/s, workers {workers}, pending {pending}"
    )
    print(message, flush=True)


def download_file(file_info, output_dir, workers, chunk_size, timeout, retries):
    name = file_info["key"]
    url = file_info["links"].get("self") or file_info["links"].get("content")
    expected_size = int(file_info["size"])
    expected_md5 = file_info["checksum"].replace("md5:", "").lower()
    destination = output_dir / name

    print()
    print(f"File: {name}", flush=True)
    print(f"Expected: {format_bytes(expected_size)}, MD5 {expected_md5}", flush=True)

    if verified_file(destination, expected_size, expected_md5):
        print("Already complete and checksum verified. Skipping.", flush=True)
        return

    parts_root = output_dir / ".puma_parts"
    parts_dir = parts_root / safe_name(name)
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = build_parts(parts_dir, expected_size, chunk_size)

    for part in parts:
        normalize_part(part)

    pending_parts = [part for part in parts if not part["path"].exists()]
    if not pending_parts:
        print("All chunks already present. Assembling.", flush=True)
    else:
        print(f"Chunks: {len(parts)} total, {len(pending_parts)} pending", flush=True)

    start_time = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(download_part, url, part, timeout, retries): part
            for part in pending_parts
        }
        last_report = 0.0
        while futures:
            done, _ = concurrent.futures.wait(
                futures, timeout=10, return_when=concurrent.futures.FIRST_COMPLETED
            )
            now = time.time()
            if now - last_report >= 20 or done:
                print_progress(name, parts, expected_size, start_time, workers, len(futures))
                last_report = now

            for future in done:
                part = futures.pop(future)
                try:
                    future.result()
                except Exception:
                    for other in futures:
                        other.cancel()
                    raise
                if part["path"].stat().st_size != part["size"]:
                    raise RuntimeError(f"chunk {part['index']} has wrong size after download")

    for part in parts:
        if not part["path"].exists() or part["path"].stat().st_size != part["size"]:
            raise RuntimeError(f"missing or incomplete chunk {part['index']} for {name}")

    print(f"Assembling {name}", flush=True)
    assemble(parts, destination)

    actual_size = destination.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(f"size mismatch for {name}: expected {expected_size}, got {actual_size}")

    actual_md5 = md5_file(destination).lower()
    if actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {name}: expected {expected_md5}, got {actual_md5}")

    shutil.rmtree(parts_dir)
    print(f"Verified: {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download the public PUMA Zenodo dataset.")
    parser.add_argument("--record-id", default="15050523")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-mb", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = args.chunk_mb * 1024 * 1024

    api_url = f"https://zenodo.org/api/records/{args.record_id}"
    print(f"Fetching Zenodo metadata: {api_url}", flush=True)
    record = http_json(api_url, timeout=args.timeout)

    metadata_path = output_dir / f"puma_zenodo_record_{record['id']}_metadata.json"
    metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved metadata: {metadata_path}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(f"Chunk size: {format_bytes(chunk_size)}", flush=True)

    files = record.get("files") or []
    if not files:
        raise RuntimeError(f"No files found in Zenodo record {args.record_id}")

    for file_info in files:
        download_file(
            file_info=file_info,
            output_dir=output_dir,
            workers=args.workers,
            chunk_size=chunk_size,
            timeout=args.timeout,
            retries=args.retries,
        )

    parts_root = output_dir / ".puma_parts"
    if parts_root.exists() and not any(parts_root.iterdir()):
        parts_root.rmdir()

    print()
    print(f"All PUMA Zenodo files are downloaded and verified in: {output_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Re-run the script to resume.", file=sys.stderr, flush=True)
        raise
