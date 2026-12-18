#!/usr/bin/env python3
"""
lf_convert.py — Open-source conversion routines from Leapfrog formats
(.lfview, .aproj + .aproj_data, .lfdata, .msh) to:

  1. VTK XML (.vtp PolyData + .vtm MultiBlock) — zero VTK/PyVista dependency
  2. PyVista (pyvista.MultiBlock / PolyData / ImageData) — direct in-memory conversion
  3. GeoH5 (geoh5py -> .geoh5 for Geoscience ANALYST) — Surfaces, Curves, Points, Drillholes

Python API examples:
    import lf_convert

    # 1. Zero-dependency VTK export (ParaView / PyVista)
    vtm = lf_convert.lfview_to_vtk("model.lfview", "exported/vtk")

    # 2. Direct in-memory PyVista MultiBlock (no temp files)
    mb = lf_convert.lfview_to_pyvista("model.lfview")
    mb.plot()

    # 3. Direct FastRBF Solution3 evaluation onto a 3D PyVista grid
    grid = lf_convert.fastrbf_to_pyvista_grid("d/4aqaaaaaaaaa.lfdata", shape=(40, 40, 25))
    grid.contour([20, 40, 60]).plot()

    # 4. Native GeoH5 workspace (Geoscience ANALYST)
    lf_convert.lfview_to_geoh5("model.lfview", "exported/model.geoh5")
    lf_convert.aproj_to_geoh5("project.aproj", "exported/project.geoh5")
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import struct
from pathlib import Path
from typing import Any

import numpy as np

import lf_probe


# ---------------------------------------------------------------------------
# Internal geometry extraction helpers (normalized intermediate structs)
# ---------------------------------------------------------------------------

def _iter_lfview_items(lfv: lf_probe.LFViewArchive, scene_index: int | None = None):
    """Yield normalized geometry dicts from an LFViewArchive.
    If scene_index is None, deduplicates shapes across all <scene> elements (supporting multi-scene LFView-3.0).
    """
    scenes = lfv.root.findall("scene")
    if not scenes:
        return
    selected = [scenes[scene_index]] if scene_index is not None else scenes
    seen_geom_keys: set[tuple] = set()
    global_idx = 0
    for sc in selected:
        for sh in sc.findall("shape"):
            name_el = sh.find("name")
            name = "".join(name_el.itertext()).strip() if name_el is not None else f"shape_{global_idx:02d}"
            for g in sh:
                if g.tag == "mesh":
                    loc = g.find("locations/array")
                    fac = g.find("faces/array")
                    if loc is not None and fac is not None:
                        gkey = ("mesh", name, loc.attrib["idref"], fac.attrib["idref"])
                        if gkey in seen_geom_keys:
                            continue
                        seen_geom_keys.add(gkey)
                        verts = np.asarray(lfv.read_array(loc.attrib["idref"]), dtype=np.float64)
                        faces = np.asarray(lfv.read_array(fac.attrib["idref"]), dtype=np.int32)
                        pdata = lf_probe._extract_lfview_vertex_scalars(lfv, g, len(verts))
                        yield {"kind": "mesh", "index": global_idx, "name": name, "verts": verts, "faces": faces, "point_data": pdata}
                        global_idx += 1
                elif g.tag == "points":
                    loc = g.find("locations/array")
                    if loc is not None:
                        gkey = ("points", name, loc.attrib["idref"])
                        if gkey in seen_geom_keys:
                            continue
                        seen_geom_keys.add(gkey)
                        verts = np.asarray(lfv.read_array(loc.attrib["idref"]), dtype=np.float64)
                        pdata = lf_probe._extract_lfview_vertex_scalars(lfv, g, len(verts))
                        yield {"kind": "points", "index": global_idx, "name": name, "verts": verts, "point_data": pdata}
                        global_idx += 1
                elif g.tag == "lines":
                    loc = g.find("locations/array")
                    seg = g.find("segments/array")
                    if loc is not None and seg is not None:
                        gkey = ("lines", name, loc.attrib["idref"], seg.attrib["idref"])
                        if gkey in seen_geom_keys:
                            continue
                        seen_geom_keys.add(gkey)
                        verts = np.asarray(lfv.read_array(loc.attrib["idref"]), dtype=np.float64)
                        segs = np.asarray(lfv.read_array(seg.attrib["idref"]), dtype=np.int32)
                        yield {"kind": "lines", "index": global_idx, "name": name, "verts": verts, "segments": segs, "point_data": {}}
                        global_idx += 1


def _iter_aproj_meshes(aproj_path: Path):
    """Yield normalized mesh dicts from a .aproj + .aproj_data/ project."""
    _, proj_label, _, data_dir, _, blocks = lf_probe._inspect_aproj_blocks(aproj_path)
    if not data_dir.exists():
        raise FileNotFoundError(f"Expected companion data directory not found: {data_dir}")

    seen_files: set[str] = set()
    for bid, cls_name, blabel, lf_entries in blocks:
        for rk_name, _, rel, exists in lf_entries:
            if not exists or rel in seen_files:
                continue
            lf_path = data_dir / rel
            try:
                _, _, obj = lf_probe._load_lfdata_file(lf_path)
            except Exception:
                continue
            if isinstance(obj, lf_probe._InertObj) and obj._name == "Mesh3" and isinstance(obj.state, dict):
                verts = lf_probe._extract_array_from_lfdata_node(obj.state.get("location"))
                tris = lf_probe._extract_array_from_lfdata_node(obj.state.get("tri"))
                if verts is None or tris is None:
                    continue
                seen_files.add(rel)
                pdata = {}
                for aname, aobj in (obj.state.get("attr") or {}).items():
                    if isinstance(aobj, lf_probe._InertObj) and isinstance(aobj.state, dict):
                        aval = lf_probe._extract_array_from_lfdata_node(aobj.state.get("value"))
                        if aval is not None and len(aval) == len(verts):
                            pdata[aname] = np.asarray(aval)
                yield {
                    "kind": "mesh",
                    "block_id": bid,
                    "block_class": cls_name,
                    "label": blabel,
                    "result_name": rk_name,
                    "name": f"{cls_name}: {blabel} ({rk_name})",
                    "verts": np.asarray(verts, dtype=np.float64),
                    "faces": np.asarray(tris, dtype=np.int32),
                    "point_data": pdata,
                }


def _read_aproj_drillholes(aproj_path: Path) -> list[dict]:
    """Read drillhole collars (_t1), surveys (_t2), and depth-point tables (_t3+) from _tabledb/*.lfdb."""
    data_dir = aproj_path.with_name(aproj_path.name + "_data")
    tabledb = data_dir / "_tabledb"
    if not tabledb.exists():
        return []

    datasets = []
    for db in sorted(tabledb.glob("*.lfdb")):
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            tables = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB '_t[0-9]*'"
                ).fetchall()
            }
            if "_t1" not in tables:
                continue
            t1_cols = [d[1] for d in conn.execute("PRAGMA table_info(_t1)").fetchall()]
            if not {"holeid", "x", "y", "z"}.issubset(set(t1_cols)):
                continue

            has_maxdepth = "maxdepth" in t1_cols
            q_cols = "holeid, x, y, z, maxdepth" if has_maxdepth else "holeid, x, y, z, NULL"
            collars = {}
            for holeid, x, y, z, maxd in conn.execute(f"SELECT {q_cols} FROM _t1 ORDER BY id"):
                if x is None or y is None or z is None:
                    continue
                collars[str(holeid)] = {
                    "collar": np.array([float(x), float(y), float(z)], dtype=np.float64),
                    "maxdepth": float(maxd) if maxd is not None else None,
                    "surveys": [],
                    "depth_data": {},
                }

            if "_t2" in tables:
                t2_cols = {d[1] for d in conn.execute("PRAGMA table_info(_t2)").fetchall()}
                if {"holeid", "depth", "dip", "azimuth"}.issubset(t2_cols):
                    for holeid, depth, dip, azm in conn.execute(
                        "SELECT holeid, depth, dip, azimuth FROM _t2 ORDER BY holeid, depth"
                    ):
                        h = str(holeid)
                        if h in collars and depth is not None and dip is not None and azm is not None:
                            collars[h]["surveys"].append((float(depth), float(azm), float(dip)))

            # Additional depth-point tables (_t3, _t4, ...)
            for tbl in sorted(tables - {"_t1", "_t2"}):
                cols = [d[1] for d in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                if "holeid" in cols and "depth" in cols:
                    val_cols = [c for c in cols if c not in ("id", "holeid", "depth")]
                    if not val_cols:
                        continue
                    sel = ", ".join(f'"{c}"' for c in ["holeid", "depth"] + val_cols)
                    for row in conn.execute(f'SELECT {sel} FROM "{tbl}" ORDER BY holeid, depth'):
                        h = str(row[0])
                        d = row[1]
                        if h not in collars or d is None:
                            continue
                        for c_idx, cname in enumerate(val_cols):
                            v = row[2 + c_idx]
                            if isinstance(v, (int, float)):
                                entry = collars[h]["depth_data"].setdefault(cname, ([], []))
                                entry[0].append(float(d))
                                entry[1].append(float(v))

            datasets.append({"db_name": db.stem, "holes": collars})
        finally:
            conn.close()
    return datasets


def _read_aproj_voxel_grids(aproj_path: Path) -> list[dict[str, Any]]:
    """Read 3D voxel grids (ExternalGocadGridBlock + ExternalGocadGridValuesBlock) from .aproj."""
    conn = sqlite3.connect(f"file:{aproj_path}?mode=ro", uri=True)
    try:
        objs = {oid: lf_probe._load_zodb_record(blob) for oid, blob in conn.execute("SELECT oid, data FROM data")}
    finally:
        conn.close()

    proj_st = objs[1][1]
    blocks_map = objs[proj_st["_blocks"][1]][1]["data"]
    data_dir = aproj_path.with_name(aproj_path.name + "_data")

    def _result_keys(b_st: dict) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for v in b_st.values():
            if isinstance(v, tuple) and len(v) >= 3 and v[0] == "OID" and "ResultStore" in repr(v[2]):
                rs_st = objs[v[1]][1]
                for rk_name, rk_obj in (rs_st.get("_ResultStore__result_keys") or {}).items():
                    if isinstance(rk_obj, lf_probe._InertObj) and "ResultKey" in rk_obj._name:
                        kv = rk_obj.state.get("key") if isinstance(rk_obj.state, dict) else (
                            rk_obj.args[0] if rk_obj.args and isinstance(rk_obj.args[0], int) else None
                        )
                        if isinstance(kv, int):
                            fpath = data_dir / lf_probe.result_key_to_relpath(kv)
                            if fpath.exists():
                                out[rk_name] = fpath
                break
        return out

    grids_by_oid: dict[int, dict[str, Any]] = {}
    val_blocks: list[tuple[dict, int]] = []

    for bid, ref in sorted(blocks_map.items()):
        if not (isinstance(ref, tuple) and ref[0] == "OID"):
            continue
        oid = ref[1]
        b_cls, b_st = objs[oid]
        if not isinstance(b_st, dict) or b_st.get("_deleted"):
            continue
        cls_name = b_cls.__name__.split(".")[-1] if isinstance(b_cls, type) else str(b_cls)
        if cls_name == "ExternalGocadGridBlock":
            rkeys = _result_keys(b_st)
            if "centroids" not in rkeys:
                continue
            try:
                _, _, centroids = lf_probe._load_lfdata_file(rkeys["centroids"])
                centroids = lf_probe._extract_array_from_lfdata_node(centroids)
            except Exception:
                continue
            if centroids is None or getattr(centroids, "ndim", 0) != 2 or centroids.shape[1] != 3:
                continue
            grids_by_oid[oid] = {
                "name": b_st.get("label") or f"VoxelGrid_{bid}",
                "centroids": np.asarray(centroids, dtype=np.float64),
                "cell_data": {},
            }
        elif cls_name == "ExternalGocadGridValuesBlock":
            parent_ref = b_st.get("gocadGrid")
            if isinstance(parent_ref, tuple) and len(parent_ref) >= 2 and parent_ref[0] == "OID":
                val_blocks.append((b_st, parent_ref[1]))

    for b_st, parent_oid in val_blocks:
        g = grids_by_oid.get(parent_oid)
        if g is None:
            continue
        rkeys = _result_keys(b_st)
        if "values" not in rkeys:
            continue
        try:
            _, _, vals = lf_probe._load_lfdata_file(rkeys["values"])
            vals = lf_probe._extract_array_from_lfdata_node(vals)
        except Exception:
            continue
        if vals is None:
            continue
        vals = np.asarray(vals, dtype=np.float64)
        n_cells = len(g["centroids"])
        vlabel = b_st.get("label") or "values"
        if "filter_array" in rkeys:
            try:
                _, _, filt = lf_probe._load_lfdata_file(rkeys["filter_array"])
                filt = np.asarray(lf_probe._extract_array_from_lfdata_node(filt), dtype=bool)
            except Exception:
                filt = None
            if filt is not None and len(filt) == n_cells and int(filt.sum()) == len(vals):
                full = np.full(n_cells, np.nan, dtype=np.float64)
                full[filt] = vals
                g["cell_data"][vlabel] = full
                continue
        if len(vals) == n_cells:
            g["cell_data"][vlabel] = vals

    # Detect regular axis-aligned Fortran-ordered 3D grids
    results: list[dict[str, Any]] = []
    for g in grids_by_oid.values():
        c = g["centroids"]
        regular = None
        ux = np.unique(np.round(c[:, 0], 4))
        uy = np.unique(np.round(c[:, 1], 4))
        uz = np.unique(np.round(c[:, 2], 4))
        if len(ux) > 1 and len(uy) > 1 and len(uz) > 1 and len(ux) * len(uy) * len(uz) == len(c):
            dx, dy, dz = np.diff(ux), np.diff(uy), np.diff(uz)
            if (
                np.allclose(dx, dx[0], atol=1e-2)
                and np.allclose(dy, dy[0], atol=1e-2)
                and np.allclose(dz, dz[0], atol=1e-2)
            ):
                U, V, Z = np.meshgrid(ux, uy, uz, indexing="ij")
                expected = np.column_stack([U.ravel(order="F"), V.ravel(order="F"), Z.ravel(order="F")])
                if np.allclose(c, expected, atol=1e-1):
                    regular = {
                        "shape": (len(ux), len(uy), len(uz)),
                        "spacing": (float(dx[0]), float(dy[0]), float(dz[0])),
                        "origin": (
                            float(ux[0] - dx[0] / 2.0),
                            float(uy[0] - dy[0] / 2.0),
                            float(uz[0] - dz[0] / 2.0),
                        ),
                    }
        g["regular"] = regular
        results.append(g)
    return results


def _parse_msh_arrays(msh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse vertices (N, 3) and triangles (M, 3) from a standard Leapfrog .msh file."""
    raw = msh_path.read_bytes()
    idx_pos = raw.find(b"[index]")
    end_pos = raw.find(b"[end]")
    if idx_pos == -1 or end_pos == -1:
        raise ValueError(f"{msh_path.name}: not a standard [index]...[end] Leapfrog .msh file")

    header_text = raw[idx_pos:end_pos].decode("utf-8", errors="replace")
    entries = re.findall(r"(\w+)\s+(\w+)\s+(\d+)\s+(\d+)\s*;", header_text)
    type_map = {
        "Double": ("<f8", 8),
        "Float": ("<f4", 4),
        "Integer": ("<i4", 4),
        "UnsignedInteger": ("<u4", 4),
    }

    cursor = end_pos + len(b"[end]")
    if cursor + 0x14 < len(raw):
        cursor += 0x14

    arrays = {}
    for name, dtype, cols, rows in entries:
        cols_i, rows_i = int(cols), int(rows)
        np_dt, itemsize = type_map[dtype]
        nbytes = cols_i * rows_i * itemsize
        arr = np.frombuffer(raw, dtype=np_dt, count=cols_i * rows_i, offset=cursor)
        arrays[name] = arr.reshape((rows_i, cols_i) if cols_i > 1 else (rows_i,))
        cursor += nbytes

    if "Location" not in arrays or "Tri" not in arrays:
        raise ValueError(f"{msh_path.name}: missing Location or Tri array (found {list(arrays.keys())})")
    return arrays["Location"].astype(np.float64), arrays["Tri"].astype(np.int32)


# ---------------------------------------------------------------------------
# 1. VTK XML Converters (.vtp + .vtm) — Zero external VTK dependency
# ---------------------------------------------------------------------------

def lfview_to_vtk(lfview_path: str | Path, out_dir: str | Path, include_images: bool = False) -> Path:
    """Export a .lfview file to VTK XML (.vtp) + MultiBlock (.vtm). Returns path to .vtm."""
    p = Path(lfview_path)
    out = Path(out_dir)
    lf_probe.lfview_export(p, out, include_images=include_images, fmt="vtp")
    return out / f"{lf_probe._sanitize_filename(p.stem)}.vtm"


def aproj_to_vtk(aproj_path: str | Path, out_dir: str | Path) -> Path:
    """Export a .aproj + .aproj_data/ project to VTK XML (.vtp) + MultiBlock (.vtm) + table CSVs."""
    p = Path(aproj_path)
    out = Path(out_dir)
    _, label, _, _, _, _ = lf_probe._inspect_aproj_blocks(p)
    lf_probe.aproj_export(p, out, fmt="vtp")
    return out / f"{lf_probe._sanitize_filename(label)}.vtm"


def msh_to_vtk(msh_path: str | Path, out_vtp: str | Path) -> Path:
    """Convert a Leapfrog binary .msh file to VTK XML PolyData (.vtp)."""
    p = Path(msh_path)
    out = Path(out_vtp)
    out.parent.mkdir(parents=True, exist_ok=True)
    verts, tris = _parse_msh_arrays(p)
    lf_probe._write_vtp_polydata(out, verts, tris=tris)
    return out


# ---------------------------------------------------------------------------
# 2. PyVista Converters (in-memory pyvista.PolyData / MultiBlock / ImageData)
# ---------------------------------------------------------------------------

def _require_pyvista():
    try:
        import pyvista as pv
        return pv
    except ImportError as exc:
        raise ImportError(
            "PyVista is required for in-memory PyVista conversion. Install with: pip install pyvista"
        ) from exc


def _native_array(arr) -> np.ndarray:
    a = np.asarray(arr)
    return np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("="))


def _make_pv_mesh(pv, verts: np.ndarray, faces: np.ndarray, point_data: dict | None = None):
    n_faces = len(faces)
    vtk_faces = np.hstack([np.full((n_faces, 1), 3, dtype=np.int32), faces.astype(np.int32)]).ravel()
    mesh = pv.PolyData(_native_array(verts), vtk_faces)
    for k, v in (point_data or {}).items():
        if len(v) == len(verts):
            mesh.point_data[k] = _native_array(v)
    return mesh


def _make_pv_lines(pv, verts: np.ndarray, segments: np.ndarray):
    n_segs = len(segments)
    vtk_lines = np.hstack([np.full((n_segs, 1), 2, dtype=np.int32), segments.astype(np.int32)]).ravel()
    return pv.PolyData(_native_array(verts), lines=vtk_lines)


def _make_pv_points(pv, verts: np.ndarray, point_data: dict | None = None):
    pts = pv.PolyData(_native_array(verts))
    for k, v in (point_data or {}).items():
        if len(v) == len(verts):
            pts.point_data[k] = _native_array(v)
    return pts


def lfview_to_pyvista(lfview_path: str | Path):
    """Load a Leapfrog Viewer (.lfview) file directly into a pyvista.MultiBlock."""
    pv = _require_pyvista()
    lfv = lf_probe.LFViewArchive(Path(lfview_path))
    mb = pv.MultiBlock()
    for item in _iter_lfview_items(lfv):
        name = item["name"]
        if item["kind"] == "mesh":
            mb[name] = _make_pv_mesh(pv, item["verts"], item["faces"], item["point_data"])
        elif item["kind"] == "points":
            mb[name] = _make_pv_points(pv, item["verts"], item["point_data"])
        elif item["kind"] == "lines":
            mb[name] = _make_pv_lines(pv, item["verts"], item["segments"])
    return mb


def aproj_to_pyvista(aproj_path: str | Path):
    """Load Mesh3 surfaces and 3D voxel grids from a Leapfrog .aproj + .aproj_data/ into a pyvista.MultiBlock."""
    pv = _require_pyvista()
    p = Path(aproj_path)
    mb = pv.MultiBlock()
    for item in _iter_aproj_meshes(p):
        mb[item["name"]] = _make_pv_mesh(pv, item["verts"], item["faces"], item["point_data"])
    for g in _read_aproj_voxel_grids(p):
        reg = g["regular"]
        if reg is not None:
            nx, ny, nz = reg["shape"]
            grid = pv.ImageData(
                dimensions=(nx + 1, ny + 1, nz + 1),
                spacing=reg["spacing"],
                origin=reg["origin"],
            )
            for k, arr in g["cell_data"].items():
                grid.cell_data[k] = _native_array(arr)
            mb[f"VoxelGrid: {g['name']}"] = grid
        else:
            mb[f"VoxelGrid: {g['name']}"] = _make_pv_points(pv, g["centroids"], g["cell_data"])
    return mb


def lfdata_to_pyvista(lfdata_path: str | Path):
    """Load a single Mesh3 .lfdata file directly into a pyvista.PolyData."""
    pv = _require_pyvista()
    _, _, obj = lf_probe._load_lfdata_file(Path(lfdata_path))
    if not (isinstance(obj, lf_probe._InertObj) and obj._name == "Mesh3" and isinstance(obj.state, dict)):
        raise ValueError(f"{lfdata_path}: expected FastRBF.objects.Mesh3")
    verts = lf_probe._extract_array_from_lfdata_node(obj.state["location"]).astype(np.float64)
    tris = lf_probe._extract_array_from_lfdata_node(obj.state["tri"]).astype(np.int32)
    pdata = {}
    for aname, aobj in (obj.state.get("attr") or {}).items():
        if isinstance(aobj, lf_probe._InertObj) and isinstance(aobj.state, dict):
            aval = lf_probe._extract_array_from_lfdata_node(aobj.state.get("value"))
            if aval is not None and len(aval) == len(verts):
                pdata[aname] = np.asarray(aval)
    return _make_pv_mesh(pv, verts, tris, pdata)


def msh_to_pyvista(msh_path: str | Path):
    """Load a Leapfrog binary .msh file directly into a pyvista.PolyData."""
    pv = _require_pyvista()
    verts, tris = _parse_msh_arrays(Path(msh_path))
    return _make_pv_mesh(pv, verts, tris)


def fastrbf_to_pyvista_grid(
    lfdata_path: str | Path,
    shape: tuple[int, int, int] = (30, 30, 20),
    bounds: tuple[float, float, float, float, float, float] | None = None,
    scalar_name: str = "FastRBF",
):
    """Evaluate a FastRBF.objects.Solution3 (.lfdata) onto a 3D pyvista.ImageData grid."""
    pv = _require_pyvista()
    p = Path(lfdata_path)
    _, _, obj = lf_probe._load_lfdata_file(p)
    if not (isinstance(obj, lf_probe._InertObj) and obj._name == "Solution3" and isinstance(obj.state, dict)):
        raise ValueError(f"{p.name}: expected FastRBF.objects.Solution3")
    st = obj.state
    if bounds is None:
        dmin = lf_probe._extract_array_from_lfdata_node(st["datamin"]).astype(np.float64)
        dmax = lf_probe._extract_array_from_lfdata_node(st["datamax"]).astype(np.float64)
        xmin, ymin, zmin = dmin
        xmax, ymax, zmax = dmax
    else:
        xmin, xmax, ymin, ymax, zmin, zmax = bounds

    nx, ny, nz = shape
    spacing = (
        (xmax - xmin) / max(nx - 1, 1),
        (ymax - ymin) / max(ny - 1, 1),
        (zmax - zmin) / max(nz - 1, 1),
    )
    grid = pv.ImageData(dimensions=(nx, ny, nz), spacing=spacing, origin=(xmin, ymin, zmin))
    vals = lf_probe.eval_fastrbf_solution3(p, grid.points)
    grid.point_data[scalar_name] = vals
    return grid


# ---------------------------------------------------------------------------
# 3. GeoH5 Converters (geoh5py -> .geoh5 for Geoscience ANALYST)
# ---------------------------------------------------------------------------

def _require_geoh5py():
    try:
        from geoh5py import Workspace
        from geoh5py.groups import ContainerGroup, DrillholeGroup
        from geoh5py.objects import BlockModel, Curve, Drillhole, Points, Surface
        return Workspace, ContainerGroup, DrillholeGroup, Surface, Curve, Points, Drillhole, BlockModel
    except ImportError as exc:
        raise ImportError(
            "geoh5py is required for GeoH5 (.geoh5) export. Install with: pip install geoh5py"
        ) from exc


def _attach_geoh5_vertex_data(entity: Any, point_data: dict[str, np.ndarray]) -> None:
    payload = {}
    for name, vals in (point_data or {}).items():
        arr = np.asarray(vals)
        if arr.ndim == 1:
            payload[name] = {"association": "VERTEX", "values": arr.astype(np.float32 if arr.dtype.kind == "f" else np.int32)}
    if payload:
        entity.add_data(payload)


def lfview_to_geoh5(lfview_path: str | Path, out_geoh5: str | Path) -> Path:
    """Convert a Leapfrog Viewer (.lfview) scene into a Geoscience ANALYST .geoh5 workspace."""
    Workspace, ContainerGroup, _, Surface, Curve, Points, _, _ = _require_geoh5py()
    p = Path(lfview_path)
    out = Path(out_geoh5)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    lfv = lf_probe.LFViewArchive(p)
    counts = {"mesh": 0, "points": 0, "lines": 0}
    with Workspace.create(out) as ws:
        grp_surf = ContainerGroup.create(ws, name="Surfaces")
        grp_pts = ContainerGroup.create(ws, name="Points")
        grp_lines = ContainerGroup.create(ws, name="Lines")

        for item in _iter_lfview_items(lfv):
            kind = item["kind"]
            name = item["name"]
            if kind == "mesh":
                surf = Surface.create(
                    ws, name=name, parent=grp_surf,
                    vertices=item["verts"], cells=item["faces"].astype(np.uint32),
                )
                _attach_geoh5_vertex_data(surf, item["point_data"])
                counts["mesh"] += 1
            elif kind == "points":
                pts = Points.create(ws, name=name, parent=grp_pts, vertices=item["verts"])
                _attach_geoh5_vertex_data(pts, item["point_data"])
                counts["points"] += 1
            elif kind == "lines":
                Curve.create(
                    ws, name=name, parent=grp_lines,
                    vertices=item["verts"], cells=item["segments"].astype(np.uint32),
                )
                counts["lines"] += 1

    print(
        f"=== GEOH5 EXPORT (.lfview): {p.name} -> {out} ===\n"
        f"  Surfaces={counts['mesh']}, Points={counts['points']}, Curves={counts['lines']}"
    )
    return out


def aproj_to_geoh5(
    aproj_path: str | Path,
    out_geoh5: str | Path,
    invert_dip: bool = True,
) -> Path:
    """Convert a Leapfrog .aproj + .aproj_data/ project (Mesh3 surfaces + _tabledb/*.lfdb drillholes)
    into a Geoscience ANALYST .geoh5 workspace.

    Note: Leapfrog _tabledb surveys store downward dips as positive (+90 = vertical down),
    while GeoH5 / Geoscience ANALYST uses negative-down (-90 = vertical down). Keep
    invert_dip=True (default) to match Geoscience ANALYST's convention.
    """
    Workspace, ContainerGroup, DrillholeGroup, Surface, _, Points, Drillhole, BlockModel = _require_geoh5py()
    p = Path(aproj_path)
    out = Path(out_geoh5)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    _, proj_label, _, _, _, _ = lf_probe._inspect_aproj_blocks(p)
    n_surf = 0
    n_holes = 0
    n_grids = 0

    with Workspace.create(out) as ws:
        grp_surf = ContainerGroup.create(ws, name=f"{proj_label}_Surfaces")
        for item in _iter_aproj_meshes(p):
            surf = Surface.create(
                ws, name=item["name"], parent=grp_surf,
                vertices=item["verts"], cells=item["faces"].astype(np.uint32),
            )
            _attach_geoh5_vertex_data(surf, item["point_data"])
            n_surf += 1

        dh_sets = _read_aproj_drillholes(p)
        for ds in dh_sets:
            dh_group = DrillholeGroup.create(ws, name=f"Drillholes_{ds['db_name']}")
            for holeid, hinfo in ds["holes"].items():
                collar = hinfo["collar"]
                surveys = hinfo["surveys"]
                if surveys:
                    sv = np.array(surveys, dtype=np.float64)  # [depth, azimuth, dip]
                    if invert_dip:
                        sv[:, 2] = -sv[:, 2]
                else:
                    eoh = hinfo["maxdepth"] or 1.0
                    sv = np.array([[0.0, 0.0, -90.0], [eoh, 0.0, -90.0]], dtype=np.float64)

                eoh = hinfo["maxdepth"] if hinfo["maxdepth"] is not None else float(sv[:, 0].max())
                dh = Drillhole.create(
                    ws,
                    name=holeid,
                    parent=dh_group,
                    collar=collar,
                    surveys=sv,
                    end_of_hole=eoh,
                )
                for col_name, (depths, vals) in hinfo["depth_data"].items():
                    if len(depths) > 0:
                        dh.add_data({
                            col_name: {
                                "depth": np.asarray(depths, dtype=np.float32),
                                "values": np.asarray(vals, dtype=np.float32),
                            }
                        })
                n_holes += 1

        voxel_grids = _read_aproj_voxel_grids(p)
        if voxel_grids:
            grp_grids = ContainerGroup.create(ws, name=f"{proj_label}_VoxelGrids")
            for g in voxel_grids:
                reg = g["regular"]
                if reg is not None:
                    nx, ny, nz = reg["shape"]
                    dx, dy, dz = reg["spacing"]
                    bm = BlockModel.create(
                        ws,
                        name=g["name"],
                        parent=grp_grids,
                        origin=list(reg["origin"]),
                        u_cell_delimiters=np.arange(nx + 1, dtype=np.float64) * dx,
                        v_cell_delimiters=np.arange(ny + 1, dtype=np.float64) * dy,
                        z_cell_delimiters=np.arange(nz + 1, dtype=np.float64) * dz,
                    )
                    payload = {}
                    for k, arr in g["cell_data"].items():
                        # Permute Leapfrog Fortran (nx, ny, nz) -> GeoH5 BlockModel C (ny, nx, nz)
                        gh5_vals = arr.reshape((nx, ny, nz), order="F").transpose(1, 0, 2).ravel(order="C")
                        payload[k] = {"association": "CELL", "values": gh5_vals.astype(np.float32)}
                    if payload:
                        bm.add_data(payload)
                else:
                    pts = Points.create(ws, name=g["name"], parent=grp_grids, vertices=g["centroids"])
                    _attach_geoh5_vertex_data(pts, g["cell_data"])
                n_grids += 1

    print(
        f"=== GEOH5 EXPORT (.aproj): {p.name} ({proj_label}) -> {out} ===\n"
        f"  Surfaces={n_surf}, Drillholes={n_holes}, VoxelGrids={n_grids}"
    )
    return out


def msh_to_geoh5(msh_path: str | Path, out_geoh5: str | Path) -> Path:
    """Convert a Leapfrog binary .msh file into a GeoH5 (.geoh5) Surface."""
    Workspace, _, _, Surface, _, _, _, _ = _require_geoh5py()
    p = Path(msh_path)
    out = Path(out_geoh5)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    verts, tris = _parse_msh_arrays(p)
    with Workspace.create(out) as ws:
        Surface.create(ws, name=p.stem, vertices=verts, cells=tris.astype(np.uint32))
    print(f"=== GEOH5 EXPORT (.msh): {p.name} -> {out} ({len(verts):,} verts, {len(tris):,} tris) ===")
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Convert Leapfrog files (.lfview, .aproj, .msh) to VTK (.vtp/.vtm) or GeoH5 (.geoh5)")
    p.add_argument("input", type=Path, help="Input .lfview, .aproj, or .msh file")
    p.add_argument("--to", choices=["vtk", "geoh5"], required=True, help="Target open-source format")
    p.add_argument("--out", type=Path, required=True, help="Output directory (for vtk) or file path (for geoh5 / .msh vtk)")
    p.add_argument("--no-invert-dip", action="store_true", help="Keep raw Leapfrog survey dip signs when exporting GeoH5 drillholes")
    args = p.parse_args()

    ext = args.input.suffix.lower()
    if args.to == "vtk":
        if ext == ".lfview":
            lfview_to_vtk(args.input, args.out)
        elif ext == ".aproj":
            aproj_to_vtk(args.input, args.out)
        elif ext == ".msh":
            msh_to_vtk(args.input, args.out)
        else:
            raise ValueError(f"Unsupported input extension for VTK export: {ext}")
    elif args.to == "geoh5":
        if ext == ".lfview":
            lfview_to_geoh5(args.input, args.out)
        elif ext == ".aproj":
            aproj_to_geoh5(args.input, args.out, invert_dip=not args.no_invert_dip)
        elif ext == ".msh":
            msh_to_geoh5(args.input, args.out)
        else:
            raise ValueError(f"Unsupported input extension for GeoH5 export: {ext}")


if __name__ == "__main__":
    main()
