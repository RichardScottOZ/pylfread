#!/usr/bin/env python3
"""
lf_probe.py — All-in-one reverse-engineering toolkit for legacy Leapfrog data formats.

Subcommands:
  triage       Magic bytes, embedded containers, serialization hints, entropy, header preview
  strings      Extract ASCII and UTF-16LE strings
  hunt         Search a single file for a known float64/float32 coordinate
  hunt-dir     Batch-scan a directory of carved files for a coordinate
  diff         Byte-level diff of two witness files
  msh2obj      Parse a standard Leapfrog binary .msh into Wavefront .obj
  carve-zlib   Carve and decompress embedded zlib streams
  dump-sqlite  Dump schemas from standalone or embedded SQLite 3 databases
  raw-to-ply   Dump packed float64/float32 XYZ triplets from a byte offset to .ply
  index-hunt   Scan for triangle index buffers (int32/uint32) and optionally export .obj
"""

import argparse
import math
import re
import sqlite3
import struct
import tempfile
import zlib
from collections import Counter
from pathlib import Path

MAGIC_SIGNATURES = {
    b"PK\x03\x04": "ZIP archive",
    b"SQLite format 3\x00": "SQLite 3 database",
    b"\x89HDF\r\n\x1a\n": "HDF5 container",
    b"\x1f\x8b\x08": "GZIP stream",
    b"BZh": "BZIP2 stream",
    b"\xfd7zXZ\x00": "XZ stream",
    b"%% Leapfrog": "Leapfrog ASCII/Binary header",
}

SERIALIZATION_HINTS = [
    (rb"\[index\]", "Leapfrog [index] block"),
    (rb"\x80[\x02-\x05]", "Possible Python pickle"),
    (rb"serialization::archive", "Boost serialization"),
    (rb"<\?xml", "XML payload"),
    (rb"CREATE TABLE", "SQLite DDL"),
    (rb"Location", "Mesh vertex array label"),
    (rb"Tri", "Mesh triangle index label"),
]

ZLIB_HEADERS = (b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda")


# ---------------------------------------------------------------------------
# 1. Triage, Strings & Diff
# ---------------------------------------------------------------------------

def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def triage(path: Path, block_size: int = 4096) -> None:
    raw = path.read_bytes()
    size = len(raw)
    print(f"=== TRIAGE: {path.name} ({size:,} bytes) ===")

    hits = [desc for sig, desc in MAGIC_SIGNATURES.items() if raw.startswith(sig)]
    print("Magic:", ", ".join(hits) if hits else f"Unknown (first 16B: {raw[:16].hex(' ')})")

    for sig, desc in [
        (b"PK\x03\x04", "ZIP"),
        (b"SQLite format 3", "SQLite"),
        (b"\x78\x9c", "zlib-default"),
        (b"\x78\xda", "zlib-best"),
    ]:
        offsets = [m.start() for m in re.finditer(re.escape(sig), raw)]
        if offsets:
            print(f"  Embedded {desc}: {len(offsets)} hit(s), first 5 offsets = {offsets[:5]}")

    for pat, label in SERIALIZATION_HINTS:
        m = re.search(pat, raw)
        if m:
            print(f"  Hint [{label}] at offset 0x{m.start():X} ({m.start()})")

    entropies = [shannon_entropy(raw[i : i + block_size]) for i in range(0, size, block_size)]
    high = sum(1 for e in entropies if e >= 7.5)
    mid = sum(1 for e in entropies if 3.5 <= e < 7.5)
    low = sum(1 for e in entropies if e < 3.5)
    print(
        f"Entropy ({block_size}B blocks): min={min(entropies):.2f}, max={max(entropies):.2f} "
        f"| high(>7.5)={high}, mid={mid}, low(<3.5)={low}"
    )

    print("\nFirst 256 bytes (printable preview):")
    preview = "".join(chr(b) if 32 <= b < 127 or b in (9, 10, 13) else "." for b in raw[:256])
    print(preview)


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
    # Check all 3 4-byte-aligned phases within a 12-byte triangle triplet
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

    # Sort by triangle count descending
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
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Leapfrog binary format reverse-engineering toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tri = sub.add_parser("triage", help="Magic bytes, embedded streams, entropy, header preview")
    p_tri.add_argument("file", type=Path)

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