#!/usr/bin/env python3
"""
check_captures.py - scan a bird-hub capture folder for files damaged by a power cut.

Usage:
    python3 check_captures.py /mnt/usb/captures            # scan everything
    python3 check_captures.py /mnt/usb/captures --decode   # also fully decode JPEGs (needs Pillow, slower)
    python3 check_captures.py D:\\captures --latest 50      # also list the 50 newest files (most at risk)

Run it on the drive AFTER a filesystem check (fsck / chkdsk), read-only - it never modifies files.

What it flags:
  EMPTY      0-byte file (created, data never flushed)
  ZEROED     file is all 0x00 bytes (ext4 delayed allocation + power loss)
  NO_SOI     JPEG doesn't start with FF D8
  TRUNCATED  JPEG has no FF D9 end marker (write cut off mid-file)
  DECODE     Pillow couldn't decode the image (--decode only)
  BAD_JSON   JSON file doesn't parse
  CSV_TAIL   CSV/log doesn't end in a newline (last row partly written)
  SQLITE     SQLite integrity_check didn't return "ok"
"""
import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime

JPEG_EXT = {".jpg", ".jpeg"}
TEXT_TAIL_EXT = {".csv", ".log", ".txt", ".jsonl"}
SQLITE_EXT = {".db", ".sqlite", ".sqlite3"}


def all_zero(path, size):
    chunk = 1 << 16
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return True
            if b.count(0) != len(b):
                return False


def check_jpeg(path, size, decode):
    with open(path, "rb") as f:
        head = f.read(2)
        f.seek(max(0, size - 64))
        tail = f.read()
    if head != b"\xff\xd8":
        return "NO_SOI"
    # Some encoders pad after EOI, so look for FF D9 in the last 64 bytes, not just the final 2.
    if b"\xff\xd9" not in tail:
        return "TRUNCATED"
    if decode:
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.load()
        except ImportError:
            sys.exit("--decode needs Pillow:  pip install pillow")
        except Exception as e:
            return f"DECODE ({e.__class__.__name__}: {e})"
    return None


def check_file(path, decode):
    size = os.path.getsize(path)
    ext = os.path.splitext(path)[1].lower()
    if size == 0:
        return "EMPTY"
    if all_zero(path, size):
        return "ZEROED"
    if ext in JPEG_EXT:
        return check_jpeg(path, size, decode)
    if ext == ".json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                json.load(f)
        except Exception as e:
            return f"BAD_JSON ({e})"
    if ext in TEXT_TAIL_EXT:
        with open(path, "rb") as f:
            f.seek(size - 1)
            if f.read(1) != b"\n":
                return "CSV_TAIL"
    if ext in SQLITE_EXT:
        try:
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            res = con.execute("PRAGMA integrity_check").fetchall()
            con.close()
            if res != [("ok",)]:
                return f"SQLITE ({res[:3]})"
        except Exception as e:
            return f"SQLITE ({e})"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--decode", action="store_true", help="fully decode JPEGs with Pillow")
    ap.add_argument("--latest", type=int, default=20, help="list the N newest files (default 20)")
    args = ap.parse_args()

    files, problems, unreadable = [], [], []
    for dirpath, _, names in os.walk(args.root):
        for n in names:
            p = os.path.join(dirpath, n)
            try:
                files.append((os.path.getmtime(p), p))
                err = check_file(p, args.decode)
                if err:
                    problems.append((p, err))
            except OSError as e:  # I/O errors here usually mean filesystem damage
                unreadable.append((p, str(e)))

    print(f"Scanned {len(files)} files under {args.root}\n")
    for p, e in unreadable:
        print(f"  UNREADABLE  {p}  ({e})")
    for p, e in problems:
        print(f"  {e:<10} {p}")
    if not problems and not unreadable:
        print("  No damaged files found.")

    if files and args.latest:
        files.sort()
        print(f"\nNewest {min(args.latest, len(files))} files (written closest to the power cut):")
        for t, p in files[-args.latest:]:
            print(f"  {datetime.fromtimestamp(t):%Y-%m-%d %H:%M:%S}  {p}")

    sys.exit(1 if (problems or unreadable) else 0)


if __name__ == "__main__":
    main()
