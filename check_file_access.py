#!/usr/bin/env python3
"""
check_file_access.py
--------------------
Finds out what caused the PermissionError in extract_predictions.py.

    python check_file_access.py --data data/processed/patient_sequences_clean

Read-only. Opens nothing for writing, imports no heavy libraries.

It distinguishes the two possible causes:

  (A) os.getcwd() is being denied  -> a sandbox / TCC restriction on the
      process, NOT a problem with any image file. The fix is to use
      absolute paths so path resolution never touches the cwd.

  (B) one specific image file is unreadable -> it is reported with its
      permissions, owner, size, symlink target and macOS flags.
"""

import argparse
import os
import stat
import sys

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def probe_cwd():
    print("A. PROCESS-LEVEL CHECKS")
    print("-" * 70)
    try:
        cwd = os.getcwd()
        print(f"  os.getcwd()          OK   -> {cwd}")
    except OSError as e:
        print(f"  os.getcwd()          FAIL -> {e}")
        print("  >>> This is the cause. It is a sandbox/TCC restriction on the")
        print("  >>> process, not a bad image file. See the fix below.")
        return False
    try:
        os.path.realpath(".")
        print("  os.path.realpath('.') OK")
    except OSError as e:
        print(f"  os.path.realpath('.') FAIL -> {e}")
        return False
    return True


def describe(path):
    out = []
    try:
        st = os.lstat(path)
    except OSError as e:
        return f"lstat failed: {e}"
    out.append(f"mode={stat.filemode(st.st_mode)}")
    out.append(f"uid={st.st_uid} gid={st.st_gid}")
    out.append(f"size={st.st_size}")
    if stat.S_ISLNK(st.st_mode):
        try:
            out.append(f"SYMLINK -> {os.readlink(path)}")
        except OSError as e:
            out.append(f"SYMLINK unreadable: {e}")
    flags = getattr(st, "st_flags", 0)
    if flags:
        out.append(f"st_flags=0x{flags:x}")
    return "  ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()

    root = os.path.abspath(a.data)
    print("FILE ACCESS DIAGNOSTIC")
    print("=" * 70)
    print(f"root (absolute): {root}\n")

    cwd_ok = probe_cwd()
    print()

    print("B. PER-FILE READ TEST (absolute paths, no cwd involved)")
    print("-" * 70)
    total = 0
    bad = []
    zero = []
    links = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            p = os.path.join(dirpath, fn)
            total += 1
            try:
                if os.path.islink(p):
                    links.append(p)
                with open(p, "rb") as fh:
                    head = fh.read(64)
                if len(head) == 0:
                    zero.append(p)
            except OSError as e:
                bad.append((p, e))

    print(f"  image files scanned : {total}")
    print(f"  unreadable          : {len(bad)}")
    print(f"  zero-length         : {len(zero)}")
    print(f"  symbolic links      : {len(links)}")
    print()

    if bad:
        print("  UNREADABLE FILES")
        for p, e in bad[:40]:
            print(f"    {os.path.relpath(p, root)}")
            print(f"      error: {e}")
            print(f"      {describe(p)}")
        if len(bad) > 40:
            print(f"    ... and {len(bad)-40} more")
    if zero:
        print("  ZERO-LENGTH FILES")
        for p in zero[:20]:
            print(f"    {os.path.relpath(p, root)}")
    if links:
        print("  SYMBOLIC LINKS (realpath follows these and can leave the")
        print("  permitted area, which triggers EPERM)")
        for p in links[:20]:
            print(f"    {os.path.relpath(p, root)}  ->  {describe(p)}")

    print()
    print("C. VERDICT")
    print("-" * 70)
    if not cwd_ok:
        print("  Cause (A): the process cannot resolve its working directory.")
        print("  No image file is at fault. Apply the absolute-path fix.")
    elif bad or zero or links:
        print("  Cause (B): specific files are the problem; they are listed above.")
    else:
        print("  Every image file is readable by absolute path and the cwd")
        print("  resolves fine. The original failure was therefore transient or")
        print("  sandbox-scoped. Re-run the extraction with an absolute --data")
        print("  path and the byte-level image loader; it should complete.")


if __name__ == "__main__":
    main()
