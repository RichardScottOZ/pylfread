#!/usr/bin/env python3
"""
openlf.unseen — Privacy-safe, data-free structural scanner for reporting
unseen Leapfrog format versions, codecs, XML tags, and ZODB block classes.

Inspired by jcapriot/pygdb's unseen-feature reporting workflow.
STRICT PRIVACY GUARANTEE:
  This module NEVER emits coordinates, bounding boxes, assay/attribute values,
  filenames, project labels, shape/unit names, drillhole IDs, or free-text
  metadata. It reports ONLY structural/schema metadata (magic bytes, versions,
  codecs, XML tag vocabularies, array datatypes, and internal Python class names).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import struct
from collections import Counter
from pathlib import Path
from typing import Any

import lf_probe

KNOWN_LFVIEW_VERSIONS = {"3.0", "11.0", "14.0", "18.0", "21.0"}
KNOWN_LFVIEW_DT_TAGS = {
    "array-data", "paged-stringlist-data", "stringlist-data",
    "pixels-data", "colourmap-data",
}
KNOWN_LFVIEW_ARRAY_COMBOS = {
    ("vector", "float32"), ("vector", "float64"),
    ("triangle", "uint8"), ("triangle", "uint16"), ("triangle", "uint24"), ("triangle", "uint32"),
    ("segment", "uint8"), ("segment", "uint16"), ("segment", "uint32"),
    ("scalar", "uint8"), ("scalar", "uint16"), ("scalar", "uint32"), ("scalar", "float32"), ("scalar", "float64"),
    ("index", "uint8"), ("index", "uint16"), ("index", "uint32"),
    ("texcoord", "float32"), ("rgb", "uint8"),
}
KNOWN_LFVIEW_GEOM_TAGS = {
    "mesh", "points", "lines", "slicer-preset", "image", "strings", "hide-mesh-controls",
}

KNOWN_APROJ_VERSIONS = {2, 3}
KNOWN_APROJ_APPKEYS = {"GI11", "LG10"}
KNOWN_LFDATA_CODECS = {"pickle_plus_parquet", "pickle_plus_arrays", "buffer", "pytables_blosc_carray"}
KNOWN_LFDATA_ROOT_TYPES = {
    "FastRBF.objects.Mesh3",
    "FastRBF.objects.PointList3",
    "FastRBF.objects.Solution3",
    "common.resultdb._storage._load_array",
    "common.params.Legend",
    "_desurvey.Desurveyor",
    "_desurveyor.MultiHoleGeometry",
    "applibs.image_compression.CompressedImage",
    "lfio.feflow_io.feflow_grid.FeflowProblem",
    "section_stuff.sections.save_and_load.states.SectionState",
    "subblockedmodel.SubBlockedModel",
    "engine.estimation.variable_orientation.VectorFieldInterpolant",
    "numpy.core.numeric._frombuffer",
    "ndarray",
    "bytes",
    "tuple",
    "list",
    "dict",
    "HDF5",
}


def _scan_lfview(path: Path) -> dict[str, Any]:
    lfv = lf_probe.LFViewArchive(path)
    dt_tags = Counter(el.tag for el in lfv.dt) if lfv.dt is not None else Counter()
    arr_combos = Counter(
        (el.attrib.get("class", ""), el.attrib.get("datatype", ""))
        for el in (lfv.dt.findall("array-data") if lfv.dt is not None else [])
    )
    has_shift = any("shift" in el.attrib for el in (lfv.dt.findall("array-data") if lfv.dt is not None else []))

    scenes = lfv.root.findall("scene")
    geom_tags = Counter()
    for sc in scenes:
        for sh in sc.findall("shape"):
            for c in sh:
                if c.tag not in ("name", "alpha", "visible", "icon", "colouring_name", "legend", "controls"):
                    geom_tags[c.tag] += 1

    unseen: dict[str, Any] = {}
    if lfv.version not in KNOWN_LFVIEW_VERSIONS:
        unseen["lfview_version"] = lfv.version
    if lfv.flags != 0:
        unseen["header_flags"] = lfv.flags
    unseen_dt = sorted(set(dt_tags) - KNOWN_LFVIEW_DT_TAGS)
    if unseen_dt:
        unseen["data_table_tags"] = unseen_dt
    unseen_arr = sorted(f"{c}:{d}" for (c, d) in set(arr_combos) - KNOWN_LFVIEW_ARRAY_COMBOS)
    if unseen_arr:
        unseen["array_combos"] = unseen_arr
    unseen_geom = sorted(set(geom_tags) - KNOWN_LFVIEW_GEOM_TAGS)
    if unseen_geom:
        unseen["shape_geom_tags"] = unseen_geom

    # Extract only software product+version string (no user/project paths)
    gen = ""
    for m in lfv.root.findall("head/meta"):
        if m.attrib.get("name") == "generator":
            gen = m.attrib.get("content", "")

    return {
        "format": "lfview",
        "extension": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "banner": lfv.banner,
        "xml_version": lfv.version,
        "generator": gen,
        "compression_attr": lfv.compression,
        "uses_shift_centroid": has_shift,
        "n_scenes": len(scenes),
        "data_table_tags": dict(dt_tags),
        "array_combos": {f"{c}:{d}": cnt for (c, d), cnt in sorted(arr_combos.items())},
        "shape_geom_tags": dict(geom_tags),
        "unseen": unseen,
    }


def _scan_lfdata(path: Path) -> dict[str, Any]:
    raw_head = path.read_bytes()[:64]
    unseen: dict[str, Any] = {}
    if raw_head[:8] == b"\x89HDF\r\n\x1a\n":
        datasets = {}
        try:
            import tables
            with tables.open_file(path, "r") as h5:
                for node in h5.walk_nodes("/", "Array"):
                    datasets[node._v_pathname] = {"dtype": str(node.dtype), "ndim": len(node.shape)}
        except ImportError:
            datasets = {"_note": "pytables_not_installed"}
        return {
            "format": "lfdata",
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "lfdata_kind": "hdf5-pytables",
            "codec": "pytables_blosc_carray",
            "datasets": datasets,
            "unseen": unseen,
        }

    if raw_head[:8] == b"\x80\x81\x82\x84\x88\x90\xa0\xc0":
        ver, codec, obj = lf_probe._load_lfdata_file(path)
        root_type = (
            f"{obj._module}.{obj._name}" if isinstance(obj, lf_probe._InertObj) else type(obj).__name__
        )
        if ver != "lfdata-1.0":
            unseen["lfdata_version"] = ver
        if codec not in KNOWN_LFDATA_CODECS:
            unseen["lfdata_codec"] = codec
        if root_type not in KNOWN_LFDATA_ROOT_TYPES:
            unseen["lfdata_root_type"] = root_type
        return {
            "format": "lfdata",
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "lfdata_kind": ver,
            "codec": codec,
            "root_type": root_type,
            "unseen": unseen,
        }

    return {
        "format": "lfdata",
        "extension": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "magic_hex_16": raw_head[:16].hex(),
        "unseen": {"lfdata_magic": raw_head[:16].hex()},
    }


def _scan_aproj(path: Path) -> dict[str, Any]:
    ver, _, app_key, data_dir, n_objs, blocks = lf_probe._inspect_aproj_blocks(path)
    block_classes = Counter(cls_name for _, cls_name, _, _ in blocks)
    result_names = Counter()
    lfdata_codecs = Counter()
    lfdata_root_types = Counter()
    unseen_lfdata_magics: set[str] = set()

    for _, _, _, lf_entries in blocks:
        for rk_name, _, rel, exists in lf_entries:
            result_names[rk_name] += 1
            if exists:
                lfp = data_dir / rel
                h = lfp.read_bytes()[:64]
                if h[:8] == b"\x89HDF\r\n\x1a\n":
                    lfdata_codecs["pytables_blosc_carray"] += 1
                    lfdata_root_types["HDF5"] += 1
                elif h[:8] == b"\x80\x81\x82\x84\x88\x90\xa0\xc0":
                    codec = h[32:64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    lfdata_codecs[codec] += 1
                    try:
                        _, _, obj = lf_probe._load_lfdata_file(lfp)
                        rt = f"{obj._module}.{obj._name}" if isinstance(obj, lf_probe._InertObj) else type(obj).__name__
                        lfdata_root_types[rt] += 1
                    except Exception:
                        lfdata_root_types["<decode_error>"] += 1
                else:
                    unseen_lfdata_magics.add(h[:16].hex())

    unseen: dict[str, Any] = {}
    if ver not in KNOWN_APROJ_VERSIONS:
        unseen["aproj_schema_version"] = ver
    if app_key not in KNOWN_APROJ_APPKEYS:
        unseen["application_key"] = app_key
    unseen_codecs = sorted(set(lfdata_codecs) - KNOWN_LFDATA_CODECS)
    if unseen_codecs:
        unseen["lfdata_codecs"] = unseen_codecs
    unseen_roots = sorted(set(lfdata_root_types) - KNOWN_LFDATA_ROOT_TYPES)
    if unseen_roots:
        unseen["lfdata_root_types"] = unseen_roots
    if unseen_lfdata_magics:
        unseen["lfdata_magics"] = sorted(unseen_lfdata_magics)

    return {
        "format": "aproj",
        "extension": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "schema_version": ver,
        "application_key": app_key,
        "n_zodb_objects": n_objs,
        "n_blocks": len(blocks),
        "data_dir_present": data_dir.exists(),
        "top_block_classes": dict(block_classes.most_common(25)),
        "lfdata_codecs": dict(lfdata_codecs),
        "lfdata_root_types": dict(lfdata_root_types),
        "unseen": unseen,
    }


def _scan_generic(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    size = len(raw)
    magic_hits = [desc for sig, desc in lf_probe.MAGIC_SIGNATURES.items() if raw.startswith(sig)]
    block_size = 4096
    ents = [lf_probe.shannon_entropy(raw[i : i + block_size]) for i in range(0, min(size, 256 * 1024), block_size)] or [0.0]

    sqlite_tables = None
    if raw.startswith(b"SQLite format 3\x00"):
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            sqlite_tables = sorted(
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            )
        finally:
            conn.close()

    unseen: dict[str, Any] = {}
    if not magic_hits:
        unseen["unknown_magic_hex_16"] = raw[:16].hex()
    elif raw.startswith(b"%Leapfrog-1.2\x00\x00\x00"):
        unseen["encrypted_lfsc_mod16"] = (size - 16) % 16

    return {
        "format": "unknown" if not magic_hits else magic_hits[0],
        "extension": path.suffix.lower(),
        "size_bytes": size,
        "magic_hex_16": raw[:16].hex(),
        "magic_ascii_16": "".join(chr(b) if 32 <= b < 127 else "." for b in raw[:16]),
        "entropy_min": round(min(ents), 3),
        "entropy_max": round(max(ents), 3),
        "sqlite_table_names": sqlite_tables,
        "unseen": unseen,
    }


def scan_unseen(path: str | Path) -> dict[str, Any]:
    """Generate a strictly data-free structural report for any Leapfrog file."""
    p = Path(path)
    head = p.read_bytes()[:16]
    ext = p.suffix.lower()
    if head.startswith(b"\x81\x82\x83\x84LFView"):
        return _scan_lfview(p)
    if ext == ".aproj" and head.startswith(b"SQLite format 3\x00"):
        return _scan_aproj(p)
    if ext == ".lfdata":
        return _scan_lfdata(p)
    return _scan_generic(p)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate a privacy-safe, data-free structural report for unseen Leapfrog formats/versions"
    )
    p.add_argument("file", type=Path, help="Path to .lfview, .aproj, .lfdata, .lfdb, .lfsc, .ara, .lfm, .pl3, or .msh")
    p.add_argument("--json", action="store_true", help="Emit raw JSON (default: Markdown-wrapped JSON for GitHub issues)")
    args = p.parse_args()

    report = scan_unseen(args.file)
    text = json.dumps(report, indent=2, sort_keys=False)
    if args.json:
        print(text)
    else:
        print("```json")
        print(text)
        print("```")


if __name__ == "__main__":
    main()
