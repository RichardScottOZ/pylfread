#!/usr/bin/env python3
"""
lf_probe.py — All-in-one reverse-engineering toolkit for legacy Leapfrog data formats.

Subcommands:
  triage        Magic bytes, embedded containers, serialization hints, entropy, header preview
  batch-triage  Unpack .zip archives, locate Leapfrog binaries, and write a Markdown report
  strings       Extract ASCII and UTF-16LE strings
  hunt          Search a single file for a known float64/float32 coordinate
  hunt-dir      Batch-scan a directory of carved files for a coordinate
  diff          Byte-level diff of two witness files
  msh2obj       Parse a standard Leapfrog binary .msh into Wavefront .obj
  lfview-info   Inspect header, data-table, and scene shapes of a .lfview file
  lfview-export Export meshes (.obj), points (.ply), lines (.obj), and images from .lfview
  aproj-info    Safely inspect .aproj (SQLite/ZODB) blocks and resolved .lfdata paths
  aproj-export  Export Mesh3 .lfdata blocks (.obj) and _tabledb/*.lfdb tables (.csv)
  lfdata-info   Safely inspect a .lfdata (lfdata-1.0 / pickle_plus_parquet) file
  unseen        Emit a privacy-safe, data-free structural report for unseen formats/versions
  carve-zlib    Carve and decompress embedded zlib streams
  dump-sqlite   Dump schemas from standalone or embedded SQLite 3 databases
  raw-to-ply    Dump packed float64/float32 XYZ triplets from a byte offset to .ply
  index-hunt    Scan for triangle index buffers (int32/uint32) and optionally export .obj
"""

import argparse
import base64
import csv
import io
import math
import pickle
import re
import sqlite3
import struct
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from pathlib import Path

TARGET_EXTS = {".lfview", ".lfvi", ".lfsc", ".msh", ".lfproj", ".aproj", ".lfdb", ".lfdata", ".lfm", ".ara", ".pl3"}

MAGIC_SIGNATURES = {
    b"\x81\x82\x83\x84LFView": "Leapfrog Viewer (.lfview)",
    b"%Leapfrog-1.2\x00\x00\x00": "Legacy Leapfrog Encrypted Scene (.lfsc, %Leapfrog-1.2)",
    b"\x80\x81\x82\x84\x88\x90\xa0\xc0lfdata": "Leapfrog Result Blob (.lfdata)",
    b"PK\x03\x04": "ZIP archive",
    b"SQLite format 3\x00": "SQLite 3 database",
    b"\x89HDF\r\n\x1a\n": "HDF5 container",
    b"PAR1": "Apache Parquet",
    b"\x1f\x8b\x08": "GZIP stream",
    b"BZh": "BZIP2 stream",
    b"\xfd7zXZ\x00": "XZ stream",
    b"%% Leapfrog": "Leapfrog ASCII/Binary header",
}

SERIALIZATION_HINTS = [
    (rb"\[index\]", "Leapfrog [index] block"),
    (rb"pickle_plus_parquet", "Leapfrog pickle+parquet codec"),
    (rb"PAR1", "Apache Parquet payload"),
    (rb"\x80[\x02-\x05]", "Possible Python pickle"),
    (rb"serialization::archive", "Boost serialization"),
    (rb"<\?xml", "XML payload"),
    (rb"CREATE TABLE", "SQLite DDL"),
    (rb"Location", "Mesh vertex array label"),
    (rb"Tri", "Mesh triangle index label"),
]

ZLIB_HEADERS = (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda")


# ---------------------------------------------------------------------------
# 1. Triage, Batch Triage, Strings & Diff
# ---------------------------------------------------------------------------

def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def triage_text(path: Path, block_size: int = 4096) -> str:
    raw = path.read_bytes()
    size = len(raw)
    lines = [f"=== TRIAGE: {path.name} ({size:,} bytes) ==="]

    hits = [desc for sig, desc in MAGIC_SIGNATURES.items() if raw.startswith(sig)]
    lines.append("Magic: " + (", ".join(hits) if hits else f"Unknown (first 16B: {raw[:16].hex(' ')})"))

    for sig, desc in [
        (b"PK\x03\x04", "ZIP"),
        (b"SQLite format 3", "SQLite"),
        (b"\x78\x9c", "zlib-default"),
        (b"\x78\xda", "zlib-best"),
    ]:
        offsets = [m.start() for m in re.finditer(re.escape(sig), raw)]
        if offsets:
            lines.append(f"  Embedded {desc}: {len(offsets)} hit(s), first 5 offsets = {offsets[:5]}")

    for pat, label in SERIALIZATION_HINTS:
        m = re.search(pat, raw)
        if m:
            lines.append(f"  Hint [{label}] at offset 0x{m.start():X} ({m.start()})")

    entropies = [shannon_entropy(raw[i : i + block_size]) for i in range(0, size, block_size)] or [0.0]
    high = sum(1 for e in entropies if e >= 7.5)
    mid = sum(1 for e in entropies if 3.5 <= e < 7.5)
    low = sum(1 for e in entropies if e < 3.5)
    lines.append(
        f"Entropy ({block_size}B blocks): min={min(entropies):.2f}, max={max(entropies):.2f} "
        f"| high(>7.5)={high}, mid={mid}, low(<3.5)={low}"
    )

    lines.append("\nFirst 256 bytes (printable preview):")
    preview = "".join(chr(b) if 32 <= b < 127 or b in (9, 10, 13) else "." for b in raw[:256])
    lines.append(preview)
    return "\n".join(lines)


def triage(path: Path, block_size: int = 4096) -> None:
    print(triage_text(path, block_size))


def _safe_extract(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_root)):
                print(f"  [WARN] Skipping unsafe path in {zip_path.name}: {member.filename}")
                continue
            zf.extract(member, dest_dir)


def _unpack_archives(input_dir: Path, extract_root: Path) -> None:
    zips = sorted(input_dir.rglob("*.zip"))
    if not zips:
        return
    print(f"Found {len(zips)} zip archive(s). Unpacking...")
    for zp in zips:
        if extract_root.resolve() in zp.resolve().parents:
            continue
        out_dir = extract_root / zp.stem
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"  [SKIP] Already unpacked: {zp.name}")
            continue
        try:
            print(f"  [UNZIP] {zp.name} -> {out_dir}")
            _safe_extract(zp, out_dir)
        except zipfile.BadZipFile:
            print(f"  [ERR] Corrupt zip file: {zp.name}")


def _extract_summary_line(output: str, prefix: str) -> str:
    for line in output.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return "—"


def batch_triage(input_dir: Path, report_path: Path) -> None:
    """Unpack zip archives, locate Leapfrog binaries, and write a Markdown triage report."""
    extract_root = input_dir / "_unpacked"
    _unpack_archives(input_dir, extract_root)

    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in TARGET_EXTS
    )
    print(f"\nFound {len(files)} Leapfrog file(s) to triage.")

    rows = []
    details = []

    for f in files:
        rel = f.relative_to(input_dir)
        size_kb = f.stat().st_size / 1024
        try:
            out = triage_text(f)
            ok = True
        except Exception as e:
            out = f"ERROR: {e}"
            ok = False

        magic = _extract_summary_line(out, "Magic:") if ok else "ERROR"
        entropy = _extract_summary_line(out, "Entropy") if ok else "—"
        rows.append((str(rel), f.suffix.lower(), f"{size_kb:,.1f} KB", magic, entropy))
        details.append((str(rel), out))
        print(f"  [{'OK' if ok else 'ERR'}] {rel} ({size_kb:,.1f} KB)")

    with report_path.open("w", encoding="utf-8") as md:
        md.write("# Leapfrog Sample Triage Report\n\n")
        md.write(f"Scanned `{input_dir}` — **{len(files)}** target file(s) found.\n\n")
        md.write("## Summary\n\n")
        md.write("| File | Ext | Size | Magic | Entropy |\n")
        md.write("| :--- | :--- | ---: | :--- | :--- |\n")
        for rel, ext, size_str, magic, entropy in rows:
            md.write(f"| `{rel}` | `{ext}` | {size_str} | {magic} | {entropy} |\n")

        md.write("\n---\n\n## Detailed `lf_probe.py` Output\n\n")
        for rel, out in details:
            md.write(f"### `{rel}`\n\n```text\n{out}\n```\n\n")

    print(f"\nReport written to {report_path}")


def dump_strings(path: Path, min_len: int = 5, limit: int = 60) -> None:
    raw = path.read_bytes()
    ascii_hits = re.findall(rb"[ -~]{" + str(min_len).encode() + rb",}", raw)
    utf16_hits = re.findall(rb"(?:[ -~]\x00){" + str(min_len).encode() + rb",}", raw)
    print(f"=== STRINGS ({len(ascii_hits)} ASCII, {len(utf16_hits)} UTF-16LE) ===")
    for s in ascii_hits[:limit]:
        print("  [A]", s.decode("ascii", errors="ignore"))
    for s in utf16_hits[: max(0, limit // 2)]:
        print("  [U]", s.decode("utf-16le", errors="ignore"))


def diff_files(path_a: Path, path_b: Path, max_diffs: int = 40) -> None:
    a, b = path_a.read_bytes(), path_b.read_bytes()
    print(f"=== DIFF: {path_a.name} ({len(a)}B) vs {path_b.name} ({len(b)}B) ===")
    n = min(len(a), len(b))
    shown = 0
    for i in range(n):
        if a[i] != b[i]:
            print(f"  0x{i:08X}: {a[i]:02X} -> {b[i]:02X}")
            shown += 1
            if shown >= max_diffs:
                print("  ... (truncated)")
                break


# ---------------------------------------------------------------------------
# 2. Container Carving (zlib & SQLite)
# ---------------------------------------------------------------------------

def carve_zlib(path: Path, out_dir: Path, min_size: int = 32) -> None:
    raw = path.read_bytes()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== CARVE ZLIB: {path.name} -> {out_dir} ===")

    pos = 0
    carved = 0
    while pos < len(raw) - 2:
        next_hits = [raw.find(h, pos) for h in ZLIB_HEADERS]
        next_hits = [h for h in next_hits if h != -1]
        if not next_hits:
            break
        off = min(next_hits)

        try:
            dobj = zlib.decompressobj()
            decomp = dobj.decompress(raw[off:])
            decomp += dobj.flush()
            consumed = (len(raw) - off) - len(dobj.unused_data)
            if len(decomp) >= min_size and consumed > 2:
                carved += 1
                out_file = out_dir / f"zlib_0x{off:08X}.bin"
                out_file.write_bytes(decomp)
                preview = "".join(chr(b) if 32 <= b < 127 else "." for b in decomp[:60])
                print(f"  [#{carved:03d}] 0x{off:08X} | {consumed:,}B -> {len(decomp):,}B | {preview}")
                pos = off + consumed
                continue
        except zlib.error:
            pass
        pos = off + 1

    print(f"Done. Carved {carved} valid zlib stream(s).")


def _inspect_sqlite_db(db_path: Path, label: str) -> None:
    print(f"\n--- SQLite Schema: {label} ---")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name"
        ).fetchall()
        for obj_type, name, ddl in rows:
            extra = ""
            if obj_type == "table":
                try:
                    cnt = cur.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                    extra = f"  ({cnt:,} rows)"
                except sqlite3.Error:
                    extra = "  (row count unavailable)"
            print(f"[{obj_type.upper()}] {name}{extra}")
            print(f"  {ddl}\n")
    finally:
        conn.close()


def dump_sqlite(path: Path, out_dir: Path | None = None) -> None:
    raw = path.read_bytes()
    sig = b"SQLite format 3\x00"
    offsets = [m.start() for m in re.finditer(re.escape(sig), raw)]
    print(f"=== DUMP SQLITE: {path.name} ({len(offsets)} hit(s)) ===")

    for off in offsets:
        if off == 0:
            _inspect_sqlite_db(path, f"{path.name} @ 0x0")
            continue

        page_size = struct.unpack_from(">H", raw, off + 16)[0]
        if page_size == 1:
            page_size = 65536
        page_count = struct.unpack_from(">I", raw, off + 28)[0]
        db_len = page_size * page_count if page_count > 0 else len(raw) - off
        db_bytes = raw[off : off + db_len]

        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            db_path = out_dir / f"sqlite_0x{off:08X}.db"
            db_path.write_bytes(db_bytes)
            _inspect_sqlite_db(db_path, f"carved -> {db_path}")
        else:
            with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
                tmp.write(db_bytes)
                tmp.flush()
                _inspect_sqlite_db(Path(tmp.name), f"embedded @ 0x{off:08X} ({db_len:,} bytes)")


# ---------------------------------------------------------------------------
# 3. Coordinate Hunting (Single File & Directory)
# ---------------------------------------------------------------------------

def _scan_buffer_for_float(
    raw: bytes, target: float, tol: float, aligned: bool = True
) -> list[tuple[str, int, float, tuple]]:
    hits = []
    try:
        import numpy as np
        use_np = True
    except ImportError:
        use_np = False

    for dtype, fmt, np_dt, step in [("float64", "<d", "<f8", 8), ("float32", "<f", "<f4", 4)]:
        if len(raw) < step:
            continue

        if use_np:
            offsets_to_check = [0] if aligned else range(step)
            for phase in offsets_to_check:
                trimmed_len = ((len(raw) - phase) // step) * step
                if trimmed_len <= 0:
                    continue
                arr = np.frombuffer(raw, dtype=np_dt, count=trimmed_len // step, offset=phase)
                mask = np.isfinite(arr) & (np.abs(arr - target) <= tol)
                for idx in np.flatnonzero(mask)[:5]:
                    off = phase + int(idx) * step
                    end_idx = min(len(arr), int(idx) + 3)
                    neighbors = tuple(float(x) for x in arr[int(idx) : end_idx])
                    hits.append((dtype, off, float(arr[int(idx)]), neighbors))
        else:
            stride = step if aligned else 1
            for off in range(0, len(raw) - step + 1, stride):
                val = struct.unpack_from(fmt, raw, off)[0]
                if math.isfinite(val) and abs(val - target) <= tol:
                    neighbors = [
                        struct.unpack_from(fmt, raw, off + k * step)[0]
                        for k in range(3)
                        if off + (k + 1) * step <= len(raw)
                    ]
                    hits.append((dtype, off, val, tuple(neighbors)))
                    if len(hits) >= 10:
                        break
    return hits


def hunt_coords(path: Path, target: float, tol: float = 0.05, unaligned: bool = True) -> None:
    raw = path.read_bytes()
    print(f"=== COORD HUNT: {path.name} | target={target} (tol={tol}) ===")
    hits = _scan_buffer_for_float(raw, target, tol, aligned=not unaligned)
    if not hits:
        print("  No matches found.")
        return
    for dtype, off, val, neighbors in hits[:20]:
        nb_str = ", ".join(f"{x:.4f}" for x in neighbors)
        print(f"  {dtype:7s} @ 0x{off:08X} ({off}) -> [{nb_str}]")


def hunt_dir(dir_path: Path, target: float, tol: float = 0.05, unaligned: bool = False) -> None:
    files = sorted(p for p in dir_path.rglob("*") if p.is_file())
    print(f"=== BATCH COORD HUNT: {dir_path} ({len(files)} files) | target={target} tol={tol} ===")

    matched_files = 0
    for f in files:
        raw = f.read_bytes()
        hits = _scan_buffer_for_float(raw, target, tol, aligned=not unaligned)
        if not hits:
            continue
        matched_files += 1
        rel = f.relative_to(dir_path)
        print(f"\n[MATCH] {rel} ({len(raw):,} bytes) — {len(hits)} hit(s)")
        for dtype, off, val, neighbors in hits[:6]:
            nb_str = ", ".join(f"{x:.4f}" for x in neighbors)
            print(f"  {dtype:7s} @ 0x{off:08X} -> [{nb_str}]")

    if matched_files == 0:
        print("No matches found. Try widening --tol, passing --unaligned, or hunting a coordinate delta (x2 - x1).")
    else:
        print(f"\nDone. Matched {matched_files} / {len(files)} file(s).")


# ---------------------------------------------------------------------------
# 4. Geometry Extraction (.msh, raw-to-ply, index-hunt)
# ---------------------------------------------------------------------------

def parse_msh_to_obj(path: Path, out_obj: Path) -> None:
    raw = path.read_bytes()
    end_marker = b"[end]"
    idx_pos = raw.find(b"[index]")
    end_pos = raw.find(end_marker)
    if idx_pos == -1 or end_pos == -1:
        raise ValueError("Not a standard [index]...[end] Leapfrog .msh file.")

    header_text = raw[idx_pos:end_pos].decode("utf-8", errors="replace")
    print("=== .MSH HEADER ===\n" + header_text)

    entries = re.findall(r"(\w+)\s+(\w+)\s+(\d+)\s+(\d+)\s*;", header_text)
    type_map = {
        "Double": ("<d", 8),
        "Float": ("<f", 4),
        "Integer": ("<i", 4),
        "UnsignedInteger": ("<I", 4),
    }

    cursor = end_pos + len(end_marker)
    while cursor < len(raw) and raw[cursor : cursor + 1] in (b"\r", b"\n", b" ", b"\x00"):
        cursor += 1
    if (end_pos + len(end_marker) + 0x14) < len(raw):
        cursor = end_pos + len(end_marker) + 0x14

    arrays = {}
    for name, dtype, cols, rows in entries:
        cols, rows = int(cols), int(rows)
        fmt, itemsize = type_map[dtype]
        count = cols * rows
        nbytes = count * itemsize
        vals = struct.unpack_from(f"<{count}{fmt[1]}", raw, cursor)
        arrays[name] = (cols, rows, vals)
        cursor += nbytes
        print(f"  Parsed {name}: {rows}x{cols} {dtype} ({nbytes:,} bytes)")

    if "Location" in arrays and "Tri" in arrays:
        _, n_verts, verts = arrays["Location"]
        _, n_tris, tris = arrays["Tri"]
        with out_obj.open("w", encoding="utf-8") as f:
            for i in range(0, len(verts), 3):
                f.write(f"v {verts[i]} {verts[i+1]} {verts[i+2]}\n")
            for i in range(0, len(tris), 3):
                f.write(f"f {tris[i]+1} {tris[i+1]+1} {tris[i+2]+1}\n")
        print(f"Wrote {out_obj} ({n_verts} vertices, {n_tris} triangles)")


def _read_xyz_points(
    raw: bytes,
    offset: int,
    dtype: str = "float64",
    count: int | None = None,
    stride: int | None = None,
    big_endian: bool = False,
) -> tuple[list[tuple[float, float, float]], int]:
    itemsize = 8 if dtype == "float64" else 4
    fmt_char = "d" if dtype == "float64" else "f"
    endian = ">" if big_endian else "<"
    triplet_size = 3 * itemsize
    step = stride if stride is not None else triplet_size

    if step < triplet_size:
        raise ValueError(f"Stride ({step}) cannot be smaller than one XYZ triplet ({triplet_size} bytes).")
    if offset < 0 or offset + triplet_size > len(raw):
        raise ValueError(f"Offset 0x{offset:X} is out of range for file size {len(raw):,} bytes.")

    pts = []
    skipped = 0
    pos = offset
    unpack = struct.Struct(f"{endian}3{fmt_char}").unpack_from

    while pos + triplet_size <= len(raw):
        x, y, z = unpack(raw, pos)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            pts.append((x, y, z))
        else:
            skipped += 1
        pos += step
        if count is not None and (len(pts) + skipped) >= count:
            break

    return pts, skipped


def raw_to_ply(
    path: Path,
    out_ply: Path,
    offset: int = 0,
    dtype: str = "float64",
    count: int | None = None,
    stride: int | None = None,
    big_endian: bool = False,
) -> None:
    raw = path.read_bytes()
    pts, skipped = _read_xyz_points(raw, offset, dtype, count, stride, big_endian)
    if not pts:
        print("No finite XYZ points found at that offset/dtype.")
        return

    xs, ys, zs = zip(*pts)
    ply_type = "double" if dtype == "float64" else "float"

    with out_ply.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write(f"property {ply_type} x\n")
        f.write(f"property {ply_type} y\n")
        f.write(f"property {ply_type} z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x} {y} {z}\n")

    step = stride if stride is not None else (24 if dtype == "float64" else 12)
    print(f"=== RAW TO PLY: {path.name} @ 0x{offset:X} ({dtype}, stride={step}) ===")
    print(f"  Wrote {len(pts):,} points to {out_ply} (skipped {skipped:,} non-finite)")
    print(f"  X range: [{min(xs):.4f}, {max(xs):.4f}]")
    print(f"  Y range: [{min(ys):.4f}, {max(ys):.4f}]")
    print(f"  Z range: [{min(zs):.4f}, {max(zs):.4f}]")


def index_hunt(
    path: Path,
    num_verts: int,
    min_tris: int = 50,
    dtype: str = "uint32",
    big_endian: bool = False,
    out_obj: Path | None = None,
    vert_file: Path | None = None,
    vert_offset: int | None = None,
    vert_dtype: str = "float64",
    vert_stride: int | None = None,
) -> None:
    """Scan for contiguous runs of valid non-degenerate triangle index triplets."""
    raw = path.read_bytes()
    endian = ">" if big_endian else "<"
    fmt_char = "I" if dtype == "uint32" else "i"
    unpack = struct.Struct(f"{endian}3{fmt_char}").unpack_from

    print(f"=== INDEX HUNT: {path.name} | num_verts={num_verts:,}, dtype={dtype}, min_tris={min_tris} ===")

    candidates = []
    for phase in (0, 4, 8):
        run_start = None
        run_count = 0
        min_idx = num_verts
        max_idx = -1

        pos = phase
        limit = len(raw) - 12
        while pos <= limit:
            a, b, c = unpack(raw, pos)
            valid = (
                0 <= a < num_verts
                and 0 <= b < num_verts
                and 0 <= c < num_verts
                and a != b
                and b != c
                and a != c
            )
            if valid:
                if run_start is None:
                    run_start = pos
                    run_count = 0
                    min_idx = num_verts
                    max_idx = -1
                run_count += 1
                lo = min(a, b, c)
                hi = max(a, b, c)
                if lo < min_idx:
                    min_idx = lo
                if hi > max_idx:
                    max_idx = hi
            else:
                if run_start is not None and run_count >= min_tris:
                    candidates.append((run_start, run_count, min_idx, max_idx))
                run_start = None
            pos += 12

        if run_start is not None and run_count >= min_tris:
            candidates.append((run_start, run_count, min_idx, max_idx))

    candidates.sort(key=lambda x: x[1], reverse=True)

    if not candidates:
        print("  No valid triangle index buffers found. Try lowering --min-tris or checking --big-endian.")
        return

    for i, (off, n_tris, lo, hi) in enumerate(candidates[:15], 1):
        span_pct = ((hi - lo + 1) / num_verts) * 100.0
        print(
            f"  [#{i:02d}] offset 0x{off:08X} | {n_tris:,} tris ({n_tris * 12:,}B) "
            f"| idx range [{lo:,} .. {hi:,}] ({span_pct:.1f}% of verts)"
        )

    if out_obj is not None:
        if vert_offset is None:
            print("\n[WARN] --out requires --vert-offset to pair vertices with the best triangle buffer.")
            return
        v_path = vert_file or path
        verts, _ = _read_xyz_points(
            v_path.read_bytes(),
            offset=vert_offset,
            dtype=vert_dtype,
            count=num_verts,
            stride=vert_stride,
            big_endian=big_endian,
        )
        best_off, best_tris, _, _ = candidates[0]
        with out_obj.open("w", encoding="utf-8") as f:
            for x, y, z in verts:
                f.write(f"v {x} {y} {z}\n")
            for t in range(best_tris):
                a, b, c = unpack(raw, best_off + t * 12)
                f.write(f"f {a + 1} {b + 1} {c + 1}\n")
        print(
            f"\nExported {out_obj} using {len(verts):,} verts from {v_path.name}@0x{vert_offset:X} "
            f"and {best_tris:,} tris from {path.name}@0x{best_off:X}"
        )


# ---------------------------------------------------------------------------
# 5. Clean-Room Parsers: .lfview, .aproj (ZODB), .lfdata (pickle+parquet)
# ---------------------------------------------------------------------------

def _sanitize_filename(name: str, fallback: str = "unnamed") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    return clean[:80] or fallback


class _InertObj:
    """Inert placeholder created by _InertUnpickler (never imports or executes target classes)."""
    _module = ""
    _name = ""

    def __new__(cls, *args, **kwargs):
        inst = super().__new__(cls)
        inst.args = args
        inst.kwargs = kwargs
        inst.state = None
        inst.items = []
        inst.dict_items = {}
        return inst

    def __setstate__(self, state):
        self.state = state

    def append(self, item):
        self.items.append(item)

    def extend(self, items):
        self.items.extend(items)

    def __setitem__(self, k, v):
        self.dict_items[k] = v

    def __repr__(self) -> str:
        return f"<{self._module}.{self._name}>"


_INERT_TYPES: dict[tuple[str, str], type] = {}


def _get_inert_type(module: str, name: str) -> type:
    key = (module, name)
    if key not in _INERT_TYPES:
        _INERT_TYPES[key] = type(f"{module}.{name}", (_InertObj,), {"_module": module, "_name": name})
    return _INERT_TYPES[key]


class _InertUnpickler(pickle.Unpickler):
    """Safe unpickler for inspecting ZODB (.aproj) and .lfdata without executing arbitrary code."""

    def find_class(self, module: str, name: str):
        if module == "builtins" and name in ("set", "frozenset", "slice", "complex", "bytearray", "bytes", "object"):
            import builtins
            return getattr(builtins, name)
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        if module == "codecs" and name == "encode":
            import codecs
            return codecs.encode
        if module == "copyreg" and name == "_reconstructor":
            def _reconstructor(cls, base, state):
                inst = cls()
                inst.args = (base, state)
                return inst
            return _reconstructor
        return _get_inert_type(module, name)

    def persistent_load(self, pid):
        if isinstance(pid, tuple) and len(pid) == 2 and isinstance(pid[0], bytes) and len(pid[0]) == 8:
            return ("OID", int.from_bytes(pid[0], "big"), pid[1])
        if isinstance(pid, bytes) and len(pid) == 8:
            return ("OID", int.from_bytes(pid, "big"))
        return ("PERSISTENT_ID", pid)


def _load_zodb_record(blob: bytes):
    bio = io.BytesIO(blob)
    u = _InertUnpickler(bio)
    cls_part = u.load()
    state_part = u.load() if bio.tell() < len(blob) else None
    return cls_part, state_part


def result_key_to_relpath(key_int: int) -> str:
    b32 = base64.b32encode(struct.pack("<Q", key_int)).decode("ascii").rstrip("=").lower()
    return f"{b32[0]}/{b32[1:]}.lfdata"


def _load_lfdata_bytes(raw: bytes, label: str = "<bytes>") -> tuple[str, str, object]:
    if not raw.startswith(b"\x80\x81\x82\x84\x88\x90\xa0\xc0"):
        raise ValueError(f"{label}: unexpected .lfdata magic {raw[:8].hex()}")
    version = raw[8:32].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    codec = raw[32:64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    if codec == "buffer":
        return version, codec, raw[64:]
    bio = io.BytesIO(raw[64:])
    obj = _InertUnpickler(bio).load()
    if codec == "pickle_plus_arrays":
        import numpy as np
        pos = 64 + bio.tell()
        arrays: dict[str, object] = {}
        arr_idx = 0
        while pos < len(raw):
            rem = pos % 16
            if rem != 0:
                pos += (16 - rem)
            if pos >= len(raw):
                break
            if raw[pos : pos + 6] != b"\x93NUMPY":
                nxt = raw.find(b"\x93NUMPY", pos)
                if nxt == -1:
                    break
                pos = nxt
            abio = io.BytesIO(raw[pos:])
            arrays[f"array_{arr_idx}"] = np.load(abio, allow_pickle=False)
            arr_idx += 1
            pos += abio.tell()
        obj = _resolve_persistent_arrays(obj, arrays)
    return version, codec, obj


def _load_lfdata_file(path: Path) -> tuple[str, str, object]:
    return _load_lfdata_bytes(path.read_bytes(), label=path.name)


def _resolve_persistent_arrays(obj, arrays: dict[str, object], _seen: set[int] | None = None):
    """Replace ('PERSISTENT_ID', 'array_N') placeholders in pickle_plus_arrays objects with loaded NumPy arrays."""
    if _seen is None:
        _seen = set()
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "PERSISTENT_ID" and isinstance(obj[1], str) and obj[1] in arrays:
        return arrays[obj[1]]
    oid = id(obj)
    if oid in _seen:
        return obj
    if isinstance(obj, _InertObj):
        _seen.add(oid)
        if obj.state is not None:
            obj.state = _resolve_persistent_arrays(obj.state, arrays, _seen)
        if obj.args:
            obj.args = tuple(_resolve_persistent_arrays(a, arrays, _seen) for a in obj.args)
        return obj
    if isinstance(obj, dict):
        _seen.add(oid)
        return {k: _resolve_persistent_arrays(v, arrays, _seen) for k, v in obj.items()}
    if isinstance(obj, list):
        _seen.add(oid)
        return [_resolve_persistent_arrays(x, arrays, _seen) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_resolve_persistent_arrays(x, arrays, _seen) for x in obj)
    return obj


def _extract_array_from_lfdata_node(node):
    """Convert a _load_array (Parquet), _frombuffer, or resolved NumPy array node to a NumPy array."""
    import numpy as np

    if isinstance(node, np.ndarray):
        return node
    if isinstance(node, _InertObj) and node._name == "_load_array":
        import pyarrow.parquet as pq
        tbl = pq.read_table(io.BytesIO(bytes(node.args[0])))
        cols = [tbl.column(i).to_numpy() for i in range(tbl.num_columns)]
        return np.column_stack(cols) if len(cols) > 1 else cols[0]
    if isinstance(node, _InertObj) and node._name == "_frombuffer":
        buf = bytes(node.args[0])
        dtype_node = node.args[1]
        shape = node.args[2]
        dt_code = dtype_node.args[0] if isinstance(dtype_node, _InertObj) and dtype_node.args else "f8"
        if isinstance(dt_code, str) and not dt_code.startswith("V"):
            endian = "<"
            if isinstance(dtype_node.state, tuple) and len(dtype_node.state) > 1 and dtype_node.state[1] in ("<", ">", "|"):
                endian = dtype_node.state[1]
            return np.frombuffer(buf, dtype=np.dtype(endian + dt_code if endian != "|" else dt_code)).reshape(shape)
    if isinstance(node, _InertObj) and node._name == "_reconstruct" and isinstance(node.state, tuple) and len(node.state) == 5:
        _, shape, dtype_node, is_fortran, raw_bytes = node.state
        if isinstance(raw_bytes, (bytes, bytearray)) and isinstance(dtype_node, _InertObj) and dtype_node.args:
            dt_code = dtype_node.args[0]
            if isinstance(dt_code, str) and not dt_code.startswith("V"):
                endian = "<"
                if isinstance(dtype_node.state, tuple) and len(dtype_node.state) > 1 and dtype_node.state[1] in ("<", ">", "|"):
                    endian = dtype_node.state[1]
                dt = np.dtype(endian + dt_code if endian != "|" else dt_code)
                return np.frombuffer(bytes(raw_bytes), dtype=dt).reshape(shape, order="F" if is_fortran else "C").copy()
    return None


def _extract_scalar_from_lfdata_node(node):
    """Safely decode a numpy.core.multiarray.scalar inert node or plain Python scalar."""
    import numpy as np

    if isinstance(node, (int, float, bool)):
        return node
    if isinstance(node, _InertObj) and node._name == "scalar" and len(node.args) >= 2:
        dtype_node, raw_bytes = node.args[0], node.args[1]
        if isinstance(raw_bytes, (bytes, bytearray)) and isinstance(dtype_node, _InertObj) and dtype_node.args:
            dt_code = dtype_node.args[0]
            if isinstance(dt_code, str) and not dt_code.startswith("V"):
                endian = "<"
                if isinstance(dtype_node.state, tuple) and len(dtype_node.state) > 1 and dtype_node.state[1] in ("<", ">", "|"):
                    endian = dtype_node.state[1]
                dt = np.dtype(endian + dt_code if endian != "|" else dt_code)
                return np.frombuffer(bytes(raw_bytes), dtype=dt, count=1)[0].item()
    return None


class LFViewArchive:
    """Clean-room reader for Leapfrog Viewer (.lfview) files (verified on LFView-21.0)."""

    def __init__(self, path: Path):
        self.path = path
        self.raw = path.read_bytes()
        if not self.raw.startswith(b"\x81\x82\x83\x84LFView"):
            raise ValueError(f"{path.name}: not an LFView file (magic={self.raw[:16]!r})")
        self.banner = self.raw[4:24].split(b"\r", 1)[0].decode("ascii", errors="replace").strip()
        self.flags, self.data_off, self.data_len, self.xml_off, self.xml_len = struct.unpack_from(">QQQQQ", self.raw, 0x18)
        self.status = self.raw[0x40:0x100].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        self.root = ET.fromstring(self.raw[self.xml_off : self.xml_off + self.xml_len])
        self.version = self.root.attrib.get("version", "?")
        self.dt = self.root.find("data-table")
        self.compression = self.dt.attrib.get("compression", "auto") if self.dt is not None else "none"
        self.dt_index = {el.attrib["id"]: el for el in self.dt if "id" in el.attrib} if self.dt is not None else {}

    def read_raw_entry(self, entry_id: str) -> bytes:
        el = self.dt_index[entry_id]
        off = int(el.attrib["offset"])
        length = int(el.attrib["length"])
        chunk = self.raw[self.data_off + off : self.data_off + off + length]
        if el.tag == "pixels-data":
            return chunk
        if self.compression == "zlib":
            return zlib.decompress(chunk)
        if self.compression == "auto" and chunk[:2] in ZLIB_HEADERS:
            return zlib.decompress(chunk)
        return chunk

    def read_array(self, entry_id: str):
        import numpy as np

        el = self.dt_index[entry_id]
        buf = self.read_raw_entry(entry_id)
        dtype = el.attrib["datatype"]
        n = int(el.attrib["n-elements"])
        if dtype == "uint24":
            ncols = len(buf) // (n * 3)
            b = np.frombuffer(buf, dtype=np.uint8).reshape(n * ncols, 3)
            vals = (b[:, 0].astype(np.uint32) << 16) | (b[:, 1].astype(np.uint32) << 8) | b[:, 2].astype(np.uint32)
            arr = vals.reshape((n, ncols) if ncols > 1 else (n,))
        else:
            np_dt = {
                "float32": ">f4", "float64": ">f8",
                "uint8": ">u1", "uint16": ">u2", "uint32": ">u4",
                "int8": ">i1", "int16": ">i2", "int32": ">i4",
            }[dtype]
            arr = np.frombuffer(buf, dtype=np_dt)
            ncols = len(arr) // n
            arr = np.ascontiguousarray(arr.reshape((n, ncols) if ncols > 1 else (n,)), dtype=arr.dtype.newbyteorder("="))
        if "shift" in el.attrib:
            shift = np.array([float(x) for x in el.attrib["shift"].split()], dtype=np.float64)
            arr = arr.astype(np.float64) + shift
        return arr

    def read_paged_strings(self, entry_id: str) -> list[str]:
        el = self.dt_index[entry_id]
        off = int(el.attrib["offset"])
        length = int(el.attrib["length"])
        page_lens = self.read_array(el.find("page-lengths/array").attrib["idref"])
        blob = self.raw[self.data_off + off : self.data_off + off + length]
        strings: list[str] = []
        pos = 0
        for plen in page_lens:
            page_raw = blob[pos : pos + int(plen)]
            pos += int(plen)
            page_dec = zlib.decompress(page_raw) if self.compression == "zlib" else page_raw
            parts = page_dec.split(b"\x00")
            if parts and parts[-1] == b"":
                parts = parts[:-1]
            strings.extend(s.decode("utf-8", errors="replace") for s in parts)
        return strings


def _write_obj_mesh(out_path: Path, verts, faces) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def _write_obj_lines(out_path: Path, verts, segs) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for s in segs:
            f.write(f"l {int(s[0]) + 1} {int(s[1]) + 1}\n")


def _write_ply_points(out_path: Path, verts) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property double x\nproperty double y\nproperty double z\nend_header\n")
        for v in verts:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")


def _vtk_b64_array(arr) -> str:
    """Encode a contiguous little-endian NumPy array in VTK XML inline binary format (uint32 len + raw bytes)."""
    import numpy as np

    raw = np.ascontiguousarray(arr).tobytes()
    header = struct.pack("<I", len(raw))
    return base64.b64encode(header + raw).decode("ascii")


def _write_vtp_polydata(
    out_path: Path,
    verts,
    tris=None,
    lines=None,
    point_data: dict | None = None,
) -> None:
    """Write a standards-compliant VTK XML PolyData (.vtp) file (ParaView / PyVista compatible, float64)."""
    import numpy as np

    pts = np.asarray(verts, dtype="<f8").reshape(-1, 3)
    n_pts = len(pts)
    n_verts_cells = n_pts if (tris is None and lines is None) else 0
    n_lines = len(lines) if lines is not None else 0
    n_polys = len(tris) if tris is not None else 0

    xml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        '  <PolyData>',
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfVerts="{n_verts_cells}" NumberOfLines="{n_lines}" NumberOfStrips="0" NumberOfPolys="{n_polys}">',
    ]

    if point_data:
        xml_lines.append('      <PointData>')
        for name, vals in point_data.items():
            a = np.asarray(vals)
            if len(a) != n_pts:
                continue
            vtk_type, dt = ("Float64", "<f8") if a.dtype.kind == "f" else ("Int32", "<i4")
            n_comp = a.shape[1] if a.ndim > 1 else 1
            safe_name = name.replace('"', "'").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            xml_lines.append(
                f'        <DataArray type="{vtk_type}" Name="{safe_name}" NumberOfComponents="{n_comp}" format="binary">'
            )
            xml_lines.append("          " + _vtk_b64_array(a.astype(dt)))
            xml_lines.append('        </DataArray>')
        xml_lines.append('      </PointData>')

    xml_lines.extend([
        '      <Points>',
        '        <DataArray type="Float64" NumberOfComponents="3" format="binary">',
        "          " + _vtk_b64_array(pts),
        '        </DataArray>',
        '      </Points>',
    ])

    if n_verts_cells > 0:
        conn = np.arange(n_pts, dtype="<i4")
        offs = np.arange(1, n_pts + 1, dtype="<i4")
        xml_lines.extend([
            '      <Verts>',
            '        <DataArray type="Int32" Name="connectivity" format="binary">',
            "          " + _vtk_b64_array(conn),
            '        </DataArray>',
            '        <DataArray type="Int32" Name="offsets" format="binary">',
            "          " + _vtk_b64_array(offs),
            '        </DataArray>',
            '      </Verts>',
        ])

    if lines is not None and n_lines > 0:
        conn = np.asarray(lines, dtype="<i4").reshape(-1)
        offs = np.arange(2, 2 * n_lines + 1, 2, dtype="<i4")
        xml_lines.extend([
            '      <Lines>',
            '        <DataArray type="Int32" Name="connectivity" format="binary">',
            "          " + _vtk_b64_array(conn),
            '        </DataArray>',
            '        <DataArray type="Int32" Name="offsets" format="binary">',
            "          " + _vtk_b64_array(offs),
            '        </DataArray>',
            '      </Lines>',
        ])

    if tris is not None and n_polys > 0:
        conn = np.asarray(tris, dtype="<i4").reshape(-1)
        offs = np.arange(3, 3 * n_polys + 1, 3, dtype="<i4")
        xml_lines.extend([
            '      <Polys>',
            '        <DataArray type="Int32" Name="connectivity" format="binary">',
            "          " + _vtk_b64_array(conn),
            '        </DataArray>',
            '        <DataArray type="Int32" Name="offsets" format="binary">',
            "          " + _vtk_b64_array(offs),
            '        </DataArray>',
            '      </Polys>',
        ])

    xml_lines.extend([
        '    </Piece>',
        '  </PolyData>',
        '</VTKFile>',
    ])
    out_path.write_text("\n".join(xml_lines) + "\n", encoding="utf-8")


def _write_vtm_multiblock(out_path: Path, datasets: list[tuple[str, str]]) -> None:
    """Write a VTK MultiBlock (.vtm) manifest referencing relative .vtp files."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<VTKFile type="vtkMultiBlockDataSet" version="1.0" byte_order="LittleEndian">',
        '  <vtkMultiBlockDataSet>',
    ]
    for idx, (name, rel_file) in enumerate(datasets):
        safe_name = name.replace('"', "'").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        lines.append(f'    <DataSet index="{idx}" name="{safe_name}" file="{rel_file}"/>')
    lines.extend([
        '  </vtkMultiBlockDataSet>',
        '</VTKFile>',
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def eval_fastrbf_solution3(lfdata_path: Path, query_points, batch_size: int = 1024):
    """Evaluate a FastRBF.objects.Solution3 (.lfdata) 3D biharmonic RBF interpolant at query_points (M, 3)."""
    import numpy as np

    _, _, obj = _load_lfdata_file(lfdata_path)
    if not (isinstance(obj, _InertObj) and obj._name == "Solution3" and isinstance(obj.state, dict)):
        raise ValueError(f"{lfdata_path.name} is not a FastRBF.objects.Solution3 file")
    st = obj.state
    if st.get("basicfunc") != "biharm":
        raise NotImplementedError(f"Unsupported FastRBF basicfunc: {st.get('basicfunc')!r}")
    centres = _extract_array_from_lfdata_node(st["centres"]).astype(np.float64)
    coeffs = _extract_array_from_lfdata_node(st["coeffs"]).astype(np.float64)
    polybase = _extract_array_from_lfdata_node(st["polybase"]).astype(np.float64)
    degree = int(st.get("degree", 1))

    n = len(centres)
    w = coeffs[:n]
    p = coeffs[n:]
    q = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    out = np.empty(len(q), dtype=np.float64)

    for start in range(0, len(q), batch_size):
        chunk = q[start : start + batch_size]
        diff = chunk[:, None, :] - centres[None, :, :]
        dists = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        val = dists @ w
        if degree == 0 and len(p) >= 1:
            val += p[0]
        elif degree == 1 and len(p) >= 4:
            val += p[0] + (chunk - polybase) @ p[1:4]
        out[start : start + batch_size] = val
    return out


def lfview_info(path: Path) -> None:
    lfv = LFViewArchive(path)
    print(f"=== LFVIEW INFO: {path.name} ({len(lfv.raw):,} bytes) ===")
    print(f"  Banner: {lfv.banner} | XML version: {lfv.version} | Status: {lfv.status}")
    print(f"  Data table: 0x{lfv.data_off:X}..0x{lfv.data_off + lfv.data_len:X} ({lfv.data_len:,} B, compression={lfv.compression})")
    print(f"  XML region: 0x{lfv.xml_off:X}..0x{lfv.xml_off + lfv.xml_len:X} ({lfv.xml_len:,} B)")
    head = lfv.root.find("head")
    if head is not None:
        for meta in head.findall("meta"):
            print(f"  Meta [{meta.attrib.get('name')}]: {meta.attrib.get('content')}")
    if lfv.dt is not None:
        counts = Counter(el.tag for el in lfv.dt)
        print("  Data-table entries:", ", ".join(f"{k}={v}" for k, v in counts.most_common()))

    scenes = lfv.root.findall("scene")
    print(f"\n  Scenes ({len(scenes)}):")
    for s_idx, scene in enumerate(scenes):
        print(f"\n  [Scene {s_idx}] {scene.findtext('name')!r}")
        bbox = scene.find("bbox")
        if bbox is not None:
            print(f"    BBox : min=[{bbox.findtext('min')}]  max=[{bbox.findtext('max')}]")
        shapes = scene.findall("shape")
        print(f"    Shapes ({len(shapes)}):")
        for idx, sh in enumerate(shapes):
            name_el = sh.find("name")
            nm = "".join(name_el.itertext()).strip() if name_el is not None else "(unnamed)"
            geoms = [c for c in sh if c.tag in ("mesh", "points", "lines", "slicer-preset", "grid", "volume")]
            parts = []
            for g in geoms:
                loc = g.find("locations/array")
                fac = g.find("faces/array")
                seg = g.find("segments/array")
                tag_info = g.tag
                if loc is not None:
                    n_v = lfv.dt_index[loc.attrib["idref"]].attrib.get("n-elements")
                    tag_info += f"(verts={int(n_v):,}"
                    if fac is not None:
                        n_f = lfv.dt_index[fac.attrib["idref"]].attrib.get("n-elements")
                        tag_info += f", tris={int(n_f):,}"
                    if seg is not None:
                        n_s = lfv.dt_index[seg.attrib["idref"]].attrib.get("n-elements")
                        tag_info += f", segs={int(n_s):,}"
                    tag_info += ")"
                parts.append(tag_info)
            print(f"      [{idx:02d}] {nm:42s} | {', '.join(parts)}")


def _extract_lfview_vertex_scalars(lfv: LFViewArchive, geom_el, n_verts: int) -> dict:
    scalars = {}
    sel = geom_el.find("selection")
    if sel is None:
        return scalars
    for det in sel.findall("detail"):
        dname = det.findtext("name") or ""
        num = det.find("value/numeric")
        if num is None or not dname:
            continue
        per = num.findtext("per") or ""
        arr_el = num.find("array")
        if arr_el is not None and per in ("vertex", "point", "primitive"):
            try:
                arr = lfv.read_array(arr_el.attrib["idref"])
                if len(arr) == n_verts:
                    scalars[dname] = arr
            except Exception:
                pass
    return scalars


def lfview_export(path: Path, out_dir: Path, include_images: bool = False, fmt: str = "obj") -> None:
    lfv = LFViewArchive(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = lfv.root.find("scene")
    exported = 0
    vtm_entries: list[tuple[str, str]] = []
    want_obj = fmt in ("obj", "all")
    want_vtp = fmt in ("vtp", "all")
    print(f"=== LFVIEW EXPORT ({fmt}): {path.name} -> {out_dir} ===")
    if scene is not None:
        for idx, sh in enumerate(scene.findall("shape")):
            name_el = sh.find("name")
            nm = "".join(name_el.itertext()).strip() if name_el is not None else f"shape_{idx:02d}"
            slug = f"{idx:02d}_{_sanitize_filename(nm)}"
            for g in sh:
                if g.tag == "mesh":
                    loc = g.find("locations/array")
                    fac = g.find("faces/array")
                    if loc is not None and fac is not None:
                        verts = lfv.read_array(loc.attrib["idref"])
                        faces = lfv.read_array(fac.attrib["idref"])
                        if want_obj:
                            out_p = out_dir / f"{slug}.obj"
                            _write_obj_mesh(out_p, verts, faces)
                            print(f"  [MESH  ] {out_p.name} ({len(verts):,} verts, {len(faces):,} tris)")
                            exported += 1
                        if want_vtp:
                            pdata = _extract_lfview_vertex_scalars(lfv, g, len(verts))
                            out_v = out_dir / f"{slug}.vtp"
                            _write_vtp_polydata(out_v, verts, tris=faces, point_data=pdata)
                            vtm_entries.append((nm, out_v.name))
                            extra = f", attrs={list(pdata.keys())}" if pdata else ""
                            print(f"  [VTP   ] {out_v.name} ({len(verts):,} verts, {len(faces):,} tris{extra})")
                            exported += 1
                elif g.tag == "points":
                    loc = g.find("locations/array")
                    if loc is not None:
                        verts = lfv.read_array(loc.attrib["idref"])
                        if want_obj:
                            out_p = out_dir / f"{slug}.ply"
                            _write_ply_points(out_p, verts)
                            print(f"  [POINTS] {out_p.name} ({len(verts):,} pts)")
                            exported += 1
                        if want_vtp:
                            pdata = _extract_lfview_vertex_scalars(lfv, g, len(verts))
                            out_v = out_dir / f"{slug}.vtp"
                            _write_vtp_polydata(out_v, verts, point_data=pdata)
                            vtm_entries.append((nm, out_v.name))
                            extra = f", attrs={list(pdata.keys())}" if pdata else ""
                            print(f"  [VTP   ] {out_v.name} ({len(verts):,} pts{extra})")
                            exported += 1
                elif g.tag == "lines":
                    loc = g.find("locations/array")
                    seg = g.find("segments/array")
                    if loc is not None and seg is not None:
                        verts = lfv.read_array(loc.attrib["idref"])
                        segs = lfv.read_array(seg.attrib["idref"])
                        if want_obj:
                            out_p = out_dir / f"{slug}_lines.obj"
                            _write_obj_lines(out_p, verts, segs)
                            print(f"  [LINES ] {out_p.name} ({len(verts):,} verts, {len(segs):,} segs)")
                            exported += 1
                        if want_vtp:
                            out_v = out_dir / f"{slug}_lines.vtp"
                            _write_vtp_polydata(out_v, verts, lines=segs)
                            vtm_entries.append((nm, out_v.name))
                            print(f"  [VTP   ] {out_v.name} ({len(verts):,} verts, {len(segs):,} segs)")
                            exported += 1
    if want_vtp and vtm_entries:
        vtm_path = out_dir / f"{_sanitize_filename(path.stem)}.vtm"
        _write_vtm_multiblock(vtm_path, vtm_entries)
        print(f"  [VTM   ] {vtm_path.name} ({len(vtm_entries)} blocks)")
    if include_images and lfv.dt is not None:
        img_dir = out_dir / "images"
        img_dir.mkdir(exist_ok=True)
        for el in lfv.dt.findall("pixels-data"):
            eid = el.attrib["id"]
            ext = el.attrib.get("encoding", "bin")
            data = lfv.read_raw_entry(eid)
            out_img = img_dir / f"{_sanitize_filename(eid)}.{ext}"
            out_img.write_bytes(data)
            exported += 1
        print(f"  [IMAGES] Saved {len(lfv.dt.findall('pixels-data'))} image(s) to {img_dir}")
    print(f"Done. Exported {exported} item(s).")


def _inspect_aproj_blocks(aproj_path: Path):
    conn = sqlite3.connect(f"file:{aproj_path}?mode=ro", uri=True)
    try:
        ver_row = conn.execute("SELECT version FROM version LIMIT 1").fetchone()
        version = ver_row[0] if ver_row else None
        objs = {oid: _load_zodb_record(blob) for oid, blob in conn.execute("SELECT oid, data FROM data")}
    finally:
        conn.close()

    proj_st = objs[1][1]
    proj_label = proj_st.get("label", aproj_path.stem)
    app_key = proj_st.get("applicationKey", "?")
    blocks_oid = proj_st["_blocks"][1]
    blocks_map = objs[blocks_oid][1]["data"]
    data_dir = aproj_path.with_name(aproj_path.name + "_data")

    results = []
    for bid, ref in sorted(blocks_map.items()):
        if not (isinstance(ref, tuple) and ref[0] == "OID"):
            continue
        b_cls, b_st = objs[ref[1]]
        if not isinstance(b_st, dict):
            continue
        cls_name = b_cls.__name__.split(".")[-1] if isinstance(b_cls, type) else str(b_cls)
        label = b_st.get("label") or b_st.get("_name") or b_st.get("name") or ""
        rs_ref = None
        for v in b_st.values():
            if isinstance(v, tuple) and v[0] == "OID" and "ResultStore" in repr(v[2]):
                rs_ref = v
                break
        lf_entries = []
        if rs_ref is not None:
            rs_st = objs[rs_ref[1]][1]
            for rk_name, rk_obj in (rs_st.get("_ResultStore__result_keys") or {}).items():
                if isinstance(rk_obj, _InertObj) and "ResultKey" in rk_obj._name:
                    key_val = None
                    if isinstance(rk_obj.state, dict):
                        key_val = rk_obj.state.get("key")
                    elif rk_obj.args and isinstance(rk_obj.args[0], int):
                        key_val = rk_obj.args[0]
                    if isinstance(key_val, int):
                        rel = result_key_to_relpath(key_val)
                        lf_entries.append((rk_name, key_val, rel, (data_dir / rel).exists()))
        results.append((bid, cls_name, label, lf_entries))
    return version, proj_label, app_key, data_dir, len(objs), results


def aproj_info(path: Path) -> None:
    version, label, app_key, data_dir, n_objs, blocks = _inspect_aproj_blocks(path)
    print(f"=== APROJ INFO: {path.name} ===")
    print(f"  Project: {label!r} | Schema version: {version} | AppKey: {app_key} | ZODB objects: {n_objs:,}")
    print(f"  Data dir: {data_dir} (exists={data_dir.exists()})")
    with_results = [b for b in blocks if b[3]]
    print(f"  Blocks: {len(blocks)} total, {len(with_results)} with stored .lfdata results:\n")
    for bid, cls_name, blabel, lf_entries in with_results:
        summary = ", ".join(f"{n}={r}{'' if ok else ' [MISSING]'}" for n, _, r, ok in lf_entries)
        print(f"    [{bid:4d}] {cls_name:24s} | {blabel!r:28s} -> {summary}")


def aproj_export(path: Path, out_dir: Path, fmt: str = "obj") -> None:
    version, label, app_key, data_dir, _, blocks = _inspect_aproj_blocks(path)
    if not data_dir.exists():
        raise FileNotFoundError(f"Expected companion data directory not found: {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    want_obj = fmt in ("obj", "all")
    want_vtp = fmt in ("vtp", "all")
    vtm_entries: list[tuple[str, str]] = []
    print(f"=== APROJ EXPORT ({fmt}): {path.name} ({label}) -> {out_dir} ===")

    exported_meshes = 0
    seen_files: set[str] = set()
    for bid, cls_name, blabel, lf_entries in blocks:
        for rk_name, _, rel, exists in lf_entries:
            if not exists or rel in seen_files:
                continue
            lf_path = data_dir / rel
            try:
                _, _, obj = _load_lfdata_file(lf_path)
            except Exception:
                continue
            if isinstance(obj, _InertObj) and obj._name == "Mesh3" and isinstance(obj.state, dict):
                verts = _extract_array_from_lfdata_node(obj.state.get("location"))
                tris = _extract_array_from_lfdata_node(obj.state.get("tri"))
                if verts is not None and tris is not None:
                    seen_files.add(rel)
                    slug = _sanitize_filename(f"{bid:04d}_{cls_name}_{blabel}_{rk_name}")
                    if want_obj:
                        out_obj = out_dir / f"{slug}.obj"
                        _write_obj_mesh(out_obj, verts, tris)
                        print(f"  [MESH ] {out_obj.name} ({len(verts):,} verts, {len(tris):,} tris)")
                    if want_vtp:
                        pdata = {}
                        for aname, aobj in (obj.state.get("attr") or {}).items():
                            if isinstance(aobj, _InertObj) and isinstance(aobj.state, dict):
                                aval = _extract_array_from_lfdata_node(aobj.state.get("value"))
                                if aval is not None and len(aval) == len(verts):
                                    pdata[aname] = aval
                        out_vtp = out_dir / f"{slug}.vtp"
                        _write_vtp_polydata(out_vtp, verts, tris=tris, point_data=pdata)
                        vtm_entries.append((f"{cls_name}: {blabel} ({rk_name})", out_vtp.name))
                        extra = f", attrs={list(pdata.keys())}" if pdata else ""
                        print(f"  [VTP  ] {out_vtp.name} ({len(verts):,} verts, {len(tris):,} tris{extra})")
                    exported_meshes += 1

    if want_vtp and vtm_entries:
        vtm_path = out_dir / f"{_sanitize_filename(label)}.vtm"
        _write_vtm_multiblock(vtm_path, vtm_entries)
        print(f"  [VTM  ] {vtm_path.name} ({len(vtm_entries)} blocks)")

    # Export _tabledb/*.lfdb tables to CSV
    tabledb = data_dir / "_tabledb"
    exported_tables = 0
    if tabledb.exists():
        csv_dir = out_dir / "tables"
        csv_dir.mkdir(exist_ok=True)
        for db in sorted(tabledb.glob("*.lfdb")):
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                tables = [
                    r[0] for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB '_t[0-9]*' ORDER BY name"
                    ).fetchall()
                ]
                for tbl in tables:
                    cur = conn.execute(f'SELECT * FROM "{tbl}"')
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                    out_csv = csv_dir / f"{db.stem}_{tbl}.csv"
                    with out_csv.open("w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(cols)
                        w.writerows(rows)
                    print(f"  [TABLE] tables/{out_csv.name} ({len(rows):,} rows, cols={cols})")
                    exported_tables += 1
            finally:
                conn.close()

    print(f"Done. Exported {exported_meshes} mesh(es) and {exported_tables} table(s).")


def lfdata_info(path: Path) -> None:
    raw_head = path.read_bytes()[:8]
    if raw_head == b"\x89HDF\r\n\x1a\n":
        print(f"=== LFDATA INFO: {path.name} ({path.stat().st_size:,} bytes) ===")
        print("  Format: HDF5 / PyTables CArray (Blosc-compressed masked column)")
        try:
            import tables
            with tables.open_file(path, "r") as h5:
                for node in h5.walk_nodes("/", "Array"):
                    arr = node.read()
                    print(f"  Dataset {node._v_pathname:10s}: shape={arr.shape}, dtype={arr.dtype}, sample={arr[:5].tolist()}")
        except ImportError:
            print("  (Install 'tables' / PyTables to inspect Blosc-compressed HDF5 datasets)")
        return

    version, codec, obj = _load_lfdata_file(path)
    tname = f"{obj._module}.{obj._name}" if isinstance(obj, _InertObj) else type(obj).__name__
    print(f"=== LFDATA INFO: {path.name} ({path.stat().st_size:,} bytes) ===")
    print(f"  Format: {version} | Codec: {codec} | Root type: {tname}")
    if isinstance(obj, _InertObj) and obj._name == "Mesh3" and isinstance(obj.state, dict):
        v = _extract_array_from_lfdata_node(obj.state.get("location"))
        t = _extract_array_from_lfdata_node(obj.state.get("tri"))
        attrs = list((obj.state.get("attr") or {}).keys())
        if v is not None:
            print(f"  Vertices : {v.shape} {v.dtype} | min={v.min(axis=0).tolist()} | max={v.max(axis=0).tolist()}")
        if t is not None:
            print(f"  Triangles: {t.shape} {t.dtype} | idx=[{int(t.min())}..{int(t.max())}]")
        print(f"  Attrs    : {attrs}")
    elif isinstance(obj, _InertObj) and obj._name == "Solution3" and isinstance(obj.state, dict):
        st = obj.state
        c = _extract_array_from_lfdata_node(st.get("centres"))
        w = _extract_array_from_lfdata_node(st.get("coeffs"))
        pb = _extract_array_from_lfdata_node(st.get("polybase"))
        print(f"  FastRBF version: {st.get('version')} | basicfunc={st.get('basicfunc')} | degree={st.get('degree')} | fittype={st.get('fittype')}")
        print(f"  Accuracy: achieved={st.get('achievedacc')} | default_eval={st.get('defaultevalacc')}")
        if c is not None and w is not None:
            print(f"  Centres: {c.shape} | Coeffs: {w.shape} (weights={len(c)}, drift={len(w)-len(c)})")
        if pb is not None:
            print(f"  Polybase: {pb.tolist()}")
    elif isinstance(obj, _InertObj) and obj._name == "_load_array":
        arr = _extract_array_from_lfdata_node(obj)
        if arr is not None:
            print(f"  Array: shape={arr.shape} dtype={arr.dtype} sample={arr[:3].tolist()}")
    elif hasattr(obj, "shape") and hasattr(obj, "dtype"):
        sample = obj.ravel()[:5].tolist() if obj.size else []
        print(f"  Array: shape={obj.shape} dtype={obj.dtype} sample={sample}")
    elif isinstance(obj, bytes):
        print(f"  Raw bytes: len={len(obj):,} head={obj[:40]!r}")


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Leapfrog binary format reverse-engineering toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tri = sub.add_parser("triage", help="Magic bytes, embedded streams, entropy, header preview")
    p_tri.add_argument("file", type=Path)

    p_btri = sub.add_parser("batch-triage", help="Unpack zip archives and triage all Leapfrog files into a report")
    p_btri.add_argument("--input", type=Path, default=Path("leapfrog_samples"), help="Folder with downloaded samples")
    p_btri.add_argument("--report", type=Path, default=Path("triage_report.md"), help="Output Markdown report")

    p_str = sub.add_parser("strings", help="Extract ASCII and UTF-16LE strings")
    p_str.add_argument("file", type=Path)
    p_str.add_argument("--min", type=int, default=5)

    p_hunt = sub.add_parser("hunt", help="Search a single file for a known float64/float32 coordinate")
    p_hunt.add_argument("file", type=Path)
    p_hunt.add_argument("value", type=float)
    p_hunt.add_argument("--tol", type=float, default=0.05)

    p_hdir = sub.add_parser("hunt-dir", help="Batch-scan a directory of carved blocks for a coordinate")
    p_hdir.add_argument("dir", type=Path)
    p_hdir.add_argument("value", type=float)
    p_hdir.add_argument("--tol", type=float, default=0.05)
    p_hdir.add_argument("--unaligned", action="store_true")

    p_diff = sub.add_parser("diff", help="Byte-level diff of two files")
    p_diff.add_argument("file_a", type=Path)
    p_diff.add_argument("file_b", type=Path)

    p_msh = sub.add_parser("msh2obj", help="Parse a Leapfrog .msh into Wavefront .obj")
    p_msh.add_argument("file", type=Path)
    p_msh.add_argument("out", type=Path)

    p_lfvi = sub.add_parser("lfview-info", help="Inspect header, data-table, and scene shapes of a .lfview file")
    p_lfvi.add_argument("file", type=Path)

    p_lfve = sub.add_parser("lfview-export", help="Export meshes, points, and lines from .lfview (.vtp/.vtm, .geoh5, .obj/.ply)")
    p_lfve.add_argument("file", type=Path)
    p_lfve.add_argument("--out", type=Path, default=Path("exported_lfview"))
    p_lfve.add_argument("--format", choices=["obj", "vtp", "geoh5", "all"], default="vtp", help="Output geometry format (default: vtp)")
    p_lfve.add_argument("--images", action="store_true", help="Also export embedded PNG icons/textures")

    p_api = sub.add_parser("aproj-info", help="Safely inspect .aproj (SQLite/ZODB) blocks and .lfdata links")
    p_api.add_argument("file", type=Path)

    p_ape = sub.add_parser("aproj-export", help="Export Mesh3 .lfdata blocks and _tabledb/*.lfdb tables (.vtp/.vtm, .geoh5, .obj)")
    p_ape.add_argument("file", type=Path)
    p_ape.add_argument("--out", type=Path, default=Path("exported_aproj"))
    p_ape.add_argument("--format", choices=["obj", "vtp", "geoh5", "all"], default="vtp", help="Output geometry format (default: vtp)")

    p_lfdi = sub.add_parser("lfdata-info", help="Safely inspect a single .lfdata file")
    p_lfdi.add_argument("file", type=Path)

    p_uns = sub.add_parser("unseen", help="Emit a privacy-safe, data-free structural report for unseen formats/versions")
    p_uns.add_argument("file", type=Path)
    p_uns.add_argument("--json", action="store_true", help="Emit raw JSON without Markdown fences")

    p_zlib = sub.add_parser("carve-zlib", help="Carve and decompress embedded zlib streams")
    p_zlib.add_argument("file", type=Path)
    p_zlib.add_argument("--out", type=Path, default=Path("carved_zlib"))
    p_zlib.add_argument("--min-size", type=int, default=32)

    p_sql = sub.add_parser("dump-sqlite", help="Dump schemas from standalone or embedded SQLite DBs")
    p_sql.add_argument("file", type=Path)
    p_sql.add_argument("--out", type=Path, default=None, help="Optional dir to save carved .db files")

    p_ply = sub.add_parser("raw-to-ply", help="Dump packed float64/float32 XYZ triplets from a byte offset to .ply")
    p_ply.add_argument("file", type=Path)
    p_ply.add_argument("out", type=Path)
    p_ply.add_argument("--offset", type=lambda x: int(x, 0), default=0, help="Start byte offset (decimal or 0x hex)")
    p_ply.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p_ply.add_argument("--count", type=int, default=None)
    p_ply.add_argument("--stride", type=int, default=None)
    p_ply.add_argument("--big-endian", action="store_true")

    p_idx = sub.add_parser("index-hunt", help="Scan for triangle index buffers and optionally export .obj")
    p_idx.add_argument("file", type=Path, help="Binary file to scan for triangle indices")
    p_idx.add_argument("num_verts", type=int, help="Vertex count (upper bound for valid indices)")
    p_idx.add_argument("--min-tris", type=int, default=50, help="Minimum consecutive valid triangles")
    p_idx.add_argument("--dtype", choices=["uint32", "int32"], default="uint32")
    p_idx.add_argument("--big-endian", action="store_true")
    p_idx.add_argument("--out", type=Path, default=None, help="Optional .obj path to pair with vertices")
    p_idx.add_argument("--vert-file", type=Path, default=None, help="Vertex binary file (defaults to index file)")
    p_idx.add_argument("--vert-offset", type=lambda x: int(x, 0), default=None, help="Vertex start offset (0x hex or dec)")
    p_idx.add_argument("--vert-dtype", choices=["float64", "float32"], default="float64")
    p_idx.add_argument("--vert-stride", type=int, default=None)

    args = p.parse_args()
    if args.cmd == "triage":
        triage(args.file)
    elif args.cmd == "batch-triage":
        batch_triage(args.input, args.report)
    elif args.cmd == "strings":
        dump_strings(args.file, min_len=args.min)
    elif args.cmd == "hunt":
        hunt_coords(args.file, args.value, args.tol)
    elif args.cmd == "hunt-dir":
        hunt_dir(args.dir, args.value, args.tol, args.unaligned)
    elif args.cmd == "diff":
        diff_files(args.file_a, args.file_b)
    elif args.cmd == "msh2obj":
        parse_msh_to_obj(args.file, args.out)
    elif args.cmd == "lfview-info":
        lfview_info(args.file)
    elif args.cmd == "lfview-export":
        if args.format == "geoh5":
            import lf_convert
            out_path = args.out if args.out.suffix.lower() == ".geoh5" else args.out / f"{_sanitize_filename(args.file.stem)}.geoh5"
            lf_convert.lfview_to_geoh5(args.file, out_path)
        else:
            lfview_export(args.file, args.out, include_images=args.images, fmt=args.format)
    elif args.cmd == "aproj-info":
        aproj_info(args.file)
    elif args.cmd == "aproj-export":
        if args.format == "geoh5":
            import lf_convert
            out_path = args.out if args.out.suffix.lower() == ".geoh5" else args.out / f"{_sanitize_filename(args.file.stem)}.geoh5"
            lf_convert.aproj_to_geoh5(args.file, out_path)
        else:
            aproj_export(args.file, args.out, fmt=args.format)
    elif args.cmd == "lfdata-info":
        lfdata_info(args.file)
    elif args.cmd == "unseen":
        import json
        from openlf.unseen import scan_unseen
        rep = json.dumps(scan_unseen(args.file), indent=2)
        print(rep if args.json else f"```json\n{rep}\n```")
    elif args.cmd == "carve-zlib":
        carve_zlib(args.file, args.out, args.min_size)
    elif args.cmd == "dump-sqlite":
        dump_sqlite(args.file, args.out)
    elif args.cmd == "raw-to-ply":
        raw_to_ply(args.file, args.out, args.offset, args.dtype, args.count, args.stride, args.big_endian)
    elif args.cmd == "index-hunt":
        index_hunt(
            args.file,
            args.num_verts,
            args.min_tris,
            args.dtype,
            args.big_endian,
            args.out,
            args.vert_file,
            args.vert_offset,
            args.vert_dtype,
            args.vert_stride,
        )


if __name__ == "__main__":
    main()