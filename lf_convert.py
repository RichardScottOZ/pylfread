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
            has_z_terr = "_z_on_terrain" in t1_cols
            q_cols = (
                f"holeid, x, y, z, "
                f"{'maxdepth' if has_maxdepth else 'NULL'}, "
                f"{'_z_on_terrain' if has_z_terr else 'NULL'}"
            )
            collars = {}
            for holeid, x, y, z, maxd, z_terr in conn.execute(f"SELECT {q_cols} FROM _t1 ORDER BY id"):
                if x is None or y is None or z is None:
                    continue
                collars[str(holeid)] = {
                    "collar": np.array([float(x), float(y), float(z)], dtype=np.float64),
                    "z_on_terrain": float(z_terr) if z_terr is not None else None,
                    "maxdepth": float(maxd) if maxd is not None else None,
                    "surveys": [],
                    "depth_data": {},
                    "intervals": [],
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

            # Additional depth-point (_t3+ with depth) and interval (_t3+ with c_from/c_to) tables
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
                elif "holeid" in cols and "c_from" in cols and "c_to" in cols:
                    val_cols = [c for c in cols if c not in ("id", "holeid", "c_from", "c_to")]
                    sel = ", ".join(f'"{c}"' for c in ["holeid", "c_from", "c_to"] + val_cols)
                    for row in conn.execute(f'SELECT {sel} FROM "{tbl}" ORDER BY holeid, c_from'):
                        h = str(row[0])
                        f_d, t_d = row[1], row[2]
                        if h not in collars or f_d is None or t_d is None:
                            continue
                        rec = {"from": float(f_d), "to": float(t_d)}
                        for c_idx, cname in enumerate(val_cols):
                            rec[cname] = row[3 + c_idx]
                        collars[h]["intervals"].append(rec)

            datasets.append({"db_name": db.stem, "holes": collars})
        finally:
            conn.close()
    return datasets


def desurvey_minimum_curvature(
    collar: np.ndarray,
    surveys: list[tuple[float, float, float]],
    query_depths: np.ndarray | list[float],
    positive_down: bool = True,
) -> np.ndarray:
    """Compute 3D (x, y, z) coordinates along a drillhole using the minimum-curvature method.

    Parameters
    ----------
    collar : (3,) array-like [x, y, z]
    surveys : list of (depth, azimuth_deg, dip_deg)
        When positive_down=True (Leapfrog _tabledb convention), +90 deg is vertical down.
    query_depths : 1D array of measured depths >= 0 to evaluate.
    """
    q = np.asarray(query_depths, dtype=np.float64)
    c0 = np.asarray(collar, dtype=np.float64)
    if len(q) == 0:
        return np.empty((0, 3), dtype=np.float64)

    if not surveys:
        sv = [(0.0, 0.0, 90.0 if positive_down else -90.0)]
    else:
        sv = sorted(surveys, key=lambda r: r[0])
        if sv[0][0] > 0.0:
            sv = [(0.0, sv[0][1], sv[0][2])] + sv

    def _unit_vec(azm_deg: float, dip_deg: float) -> np.ndarray:
        dip_down = dip_deg if positive_down else -dip_deg
        inc = np.radians(90.0 - dip_down)  # inclination from vertical down (0 = straight down)
        az = np.radians(azm_deg)
        return np.array([np.sin(inc) * np.sin(az), np.sin(inc) * np.cos(az), -np.cos(inc)], dtype=np.float64)

    def _step(p1: np.ndarray, u1: np.ndarray, u2: np.ndarray, dm: float) -> np.ndarray:
        if dm == 0.0:
            return p1.copy()
        cos_b = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
        beta = float(np.arccos(cos_b))
        rf = (2.0 / beta) * np.tan(beta / 2.0) if beta > 1e-7 else 1.0
        return p1 + 0.5 * dm * (u1 + u2) * rf

    # Build survey station positions and unit tangent vectors
    st_depths = np.array([s[0] for s in sv], dtype=np.float64)
    st_vecs = np.array([_unit_vec(s[1], s[2]) for s in sv], dtype=np.float64)
    st_pos = np.zeros((len(sv), 3), dtype=np.float64)
    st_pos[0] = c0
    for i in range(1, len(sv)):
        st_pos[i] = _step(st_pos[i - 1], st_vecs[i - 1], st_vecs[i], st_depths[i] - st_depths[i - 1])

    out = np.empty((len(q), 3), dtype=np.float64)
    for k, md in enumerate(q):
        if md <= st_depths[0]:
            out[k] = st_pos[0] + (md - st_depths[0]) * st_vecs[0]
        elif md >= st_depths[-1]:
            out[k] = st_pos[-1] + (md - st_depths[-1]) * st_vecs[-1]
        else:
            idx = int(np.searchsorted(st_depths, md, side="right")) - 1
            d0, d1 = st_depths[idx], st_depths[idx + 1]
            t = (md - d0) / (d1 - d0) if d1 > d0 else 0.0
            u0, u1 = st_vecs[idx], st_vecs[idx + 1]
            cos_b = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
            beta = float(np.arccos(cos_b))
            if beta > 1e-7:
                # Spherical linear interpolation (slerp) of tangent vector along circular arc
                u_t = (np.sin((1.0 - t) * beta) * u0 + np.sin(t * beta) * u1) / np.sin(beta)
            else:
                u_t = u0
            out[k] = _step(st_pos[idx], u0, u_t, md - d0)
    return out


def _build_drillhole_polylines(
    aproj_path: Path,
    use_z_on_terrain: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Desurvey all drillholes from .aproj_data/_tabledb/*.lfdb into vertices, segments, point_data, cell_data."""
    dh_sets = _read_aproj_drillholes(aproj_path)
    all_pts: list[np.ndarray] = []
    all_segs: list[tuple[int, int]] = []
    pt_depth: list[float] = []
    pt_hole_idx: list[int] = []
    # Track numeric depth-point columns (point_data) and interval columns (cell_data)
    depth_col_names: set[str] = set()
    iv_num_names: set[str] = set()
    for ds in dh_sets:
        for hinfo in ds["holes"].values():
            depth_col_names.update(hinfo["depth_data"].keys())
            for iv in hinfo["intervals"]:
                for k, v in iv.items():
                    if k not in ("from", "to") and isinstance(v, (int, float)):
                        iv_num_names.add(k)

    pt_scalars: dict[str, list[float]] = {c: [] for c in sorted(depth_col_names)}
    cell_scalars: dict[str, list[float]] = {c: [] for c in sorted(iv_num_names)}
    cell_hole_idx: list[int] = []
    cell_mid_depth: list[float] = []

    v_offset = 0
    hole_counter = 0
    for ds in dh_sets:
        for holeid, hinfo in ds["holes"].items():
            collar = hinfo["collar"].copy()
            if use_z_on_terrain and hinfo.get("z_on_terrain") is not None:
                collar[2] = float(hinfo["z_on_terrain"])
            surveys = hinfo["surveys"]
            knots: set[float] = {0.0}
            if hinfo["maxdepth"] is not None:
                knots.add(float(hinfo["maxdepth"]))
            for d, _, _ in surveys:
                knots.add(float(d))
            for d_list, _ in hinfo["depth_data"].values():
                for d in d_list:
                    knots.add(float(d))
            for iv in hinfo["intervals"]:
                knots.add(float(iv["from"]))
                knots.add(float(iv["to"]))

            depths = np.array(sorted(knots), dtype=np.float64)
            if len(depths) < 2:
                continue
            pts = desurvey_minimum_curvature(collar, surveys, depths, positive_down=True)
            all_pts.append(pts)
            pt_depth.extend(depths.tolist())
            pt_hole_idx.extend([hole_counter] * len(depths))

            # Map depth-point values onto knot depths
            for cname in sorted(depth_col_names):
                if cname in hinfo["depth_data"]:
                    d_arr, v_arr = hinfo["depth_data"][cname]
                    d_map = {float(dd): float(vv) for dd, vv in zip(d_arr, v_arr)}
                    pt_scalars[cname].extend(d_map.get(float(dd), float("nan")) for dd in depths)
                else:
                    pt_scalars[cname].extend([float("nan")] * len(depths))

            # Build line segments between consecutive knots & map interval values onto segments
            ivs = hinfo["intervals"]
            for i in range(len(depths) - 1):
                all_segs.append((v_offset + i, v_offset + i + 1))
                mid = 0.5 * (depths[i] + depths[i + 1])
                cell_hole_idx.append(hole_counter)
                cell_mid_depth.append(float(mid))
                matched_iv = None
                for iv in ivs:
                    if iv["from"] <= mid <= iv["to"]:
                        matched_iv = iv
                        break
                for cname in sorted(iv_num_names):
                    val = matched_iv.get(cname) if matched_iv is not None else None
                    cell_scalars[cname].append(float(val) if isinstance(val, (int, float)) else float("nan"))

            v_offset += len(depths)
            hole_counter += 1

    if not all_pts:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.int32), {}, {}

    verts = np.vstack(all_pts)
    segs = np.array(all_segs, dtype=np.int32)
    pdata = {"depth": np.array(pt_depth, dtype=np.float64), "hole_index": np.array(pt_hole_idx, dtype=np.int32)}
    for k, lst in pt_scalars.items():
        pdata[k] = np.array(lst, dtype=np.float64)
    cdata = {"mid_depth": np.array(cell_mid_depth, dtype=np.float64), "hole_index": np.array(cell_hole_idx, dtype=np.int32)}
    for k, lst in cell_scalars.items():
        cdata[k] = np.array(lst, dtype=np.float64)
    return verts, segs, pdata, cdata


def drillholes_to_pyvista(aproj_path: str | Path, use_z_on_terrain: bool = False):
    """Desurvey all drillholes in .aproj into a 3D pyvista.PolyData polyline dataset."""
    pv = _require_pyvista()
    verts, segs, pdata, cdata = _build_drillhole_polylines(Path(aproj_path), use_z_on_terrain=use_z_on_terrain)
    mesh = _make_pv_lines(pv, verts, segs)
    for k, v in pdata.items():
        if len(v) == len(verts):
            mesh.point_data[k] = _native_array(v)
    for k, v in cdata.items():
        if len(v) == len(segs):
            mesh.cell_data[k] = _native_array(v)
    return mesh


def drillholes_to_vtk(aproj_path: str | Path, out_vtp: str | Path, use_z_on_terrain: bool = False) -> Path:
    """Desurvey all drillholes in .aproj and write a VTK XML PolyData (.vtp) file (zero VTK dep)."""
    verts, segs, pdata, _ = _build_drillhole_polylines(Path(aproj_path), use_z_on_terrain=use_z_on_terrain)
    out = Path(out_vtp)
    out.parent.mkdir(parents=True, exist_ok=True)
    lf_probe._write_vtp_polydata(out, verts, lines=segs, point_data=pdata)
    return out


def _read_aproj_legends(aproj_path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """Decode all LegendBlock and EditableLegendBlock RGB/category maps from a Leapfrog .aproj."""
    conn = sqlite3.connect(f"file:{aproj_path}?mode=ro", uri=True)
    try:
        objs = {oid: lf_probe._load_zodb_record(blob) for oid, blob in conn.execute("SELECT oid, data FROM data")}
    finally:
        conn.close()

    proj_st = objs[1][1]
    blocks_map = objs[proj_st["_blocks"][1]][1]["data"]
    data_dir = aproj_path.with_name(aproj_path.name + "_data")

    def _load_rs(b_st: dict) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for v in b_st.values():
            if isinstance(v, tuple) and len(v) >= 3 and v[0] == "OID" and "ResultStore" in repr(v[2]):
                rs_st = objs[v[1]][1]
                for rk_name, rk_obj in (rs_st.get("_ResultStore__result_keys") or {}).items():
                    if not isinstance(rk_obj, lf_probe._InertObj):
                        continue
                    try:
                        if rk_obj._name == "InlineDataKey" and isinstance(rk_obj.state, dict):
                            blob = rk_obj.state.get("_InlineDataKey__inline_data")
                            if isinstance(blob, (bytes, bytearray)):
                                _, _, out[rk_name] = lf_probe._load_lfdata_bytes(bytes(blob), label=f"inline:{rk_name}")
                        elif "ResultKey" in rk_obj._name:
                            kv = rk_obj.state.get("key") if isinstance(rk_obj.state, dict) else (
                                rk_obj.args[0] if rk_obj.args and isinstance(rk_obj.args[0], int) else None
                            )
                            if isinstance(kv, int):
                                fp = data_dir / lf_probe.result_key_to_relpath(kv)
                                if fp.exists() and fp.read_bytes()[:8] != b"\x89HDF\r\n\x1a\n":
                                    _, _, out[rk_name] = lf_probe._load_lfdata_file(fp)
                    except Exception:
                        pass
                break
        return out

    def _extract_legend_entries(leg_obj) -> dict[int, dict[str, Any]]:
        entries: dict[int, dict[str, Any]] = {}
        if not (isinstance(leg_obj, lf_probe._InertObj) and isinstance(leg_obj.state, dict)):
            return entries
        by_id = leg_obj.state.get("_Legend__by_id")
        if not isinstance(by_id, dict):
            return entries
        for lid, lith in by_id.items():
            if not (isinstance(lith, lf_probe._InertObj) and isinstance(lith.state, dict)):
                continue
            name = str(lith.state.get("name", lid))
            raw_col = lith.state.get("_colour")
            rgb = None
            if isinstance(raw_col, (tuple, list)) and len(raw_col) >= 3:
                vals = [lf_probe._extract_scalar_from_lfdata_node(c) for c in raw_col[:3]]
                if all(isinstance(x, (int, float)) for x in vals):
                    rgb = tuple(float(x) for x in vals)
            entries[int(lid)] = {"name": name, "rgb": rgb}
        return entries

    # Pass 1: collect all raw per-block legends by block UID
    by_uid: dict[int, dict[int, dict[str, Any]]] = {}
    meta_by_uid: dict[int, tuple[str, dict[str, Any]]] = {}
    for bid, ref in sorted(blocks_map.items()):
        if not (isinstance(ref, tuple) and ref[0] == "OID"):
            continue
        b_cls, b_st = objs[ref[1]]
        if not isinstance(b_st, dict) or b_st.get("_deleted"):
            continue
        cls_name = b_cls.__name__.split(".")[-1] if isinstance(b_cls, type) else str(b_cls)
        if "Legend" not in cls_name:
            continue
        rs = _load_rs(b_st)
        if "legend" in rs:
            by_uid[bid] = _extract_legend_entries(rs["legend"])
            meta_by_uid[bid] = (b_st.get("label") or f"{cls_name}_{bid}", rs)

    # Pass 2: resolve EditableLegendBlock id_to_key indirections ({global_id: (source_bid, local_id)})
    resolved: dict[str, dict[int, dict[str, Any]]] = {}
    for bid, (label, rs) in meta_by_uid.items():
        entries = dict(by_uid.get(bid, {}))
        id_to_key = rs.get("id_to_key")
        if isinstance(id_to_key, dict):
            for gid, src_key in id_to_key.items():
                if isinstance(src_key, tuple) and len(src_key) == 2:
                    src_bid, src_lid = src_key
                    if src_bid in by_uid and src_lid in by_uid[src_bid]:
                        entries[int(gid)] = by_uid[src_bid][src_lid]
        if entries:
            key = label if label not in resolved else f"{label} ({bid})"
            resolved[key] = entries
    return resolved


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


class SubBlockedModelData:
    """Read-only handle to a Leapfrog SubBlockedModelBlock (rotated / variable-Z sub-blocked mining model)."""

    def __init__(
        self,
        name: str,
        centroids_path: Path,
        sizes_path: Path | None,
        definition: dict[str, Any],
        column_specs: dict[str, dict[str, Any]],
        n_cells: int | None = None,
    ):
        self.name = name
        self._centroids_path = centroids_path
        self._sizes_path = sizes_path
        self.definition = definition
        self._column_specs = column_specs
        self._n_cells = n_cells
        self._centroids_cache: np.ndarray | None = None
        self._sizes_cache: np.ndarray | None = None

    @property
    def column_names(self) -> list[str]:
        return list(self._column_specs.keys())

    @property
    def n_cells(self) -> int:
        if self._n_cells is None:
            self._n_cells = len(self.centroids())
        return self._n_cells

    def centroids(self) -> np.ndarray:
        if self._centroids_cache is None:
            _, _, node = lf_probe._load_lfdata_file(self._centroids_path)
            arr = lf_probe._extract_array_from_lfdata_node(node)
            self._centroids_cache = np.asarray(arr, dtype=np.float64)
            self._n_cells = len(self._centroids_cache)
        return self._centroids_cache

    def sizes(self) -> np.ndarray | None:
        if self._sizes_cache is None and self._sizes_path is not None and self._sizes_path.exists():
            _, _, node = lf_probe._load_lfdata_file(self._sizes_path)
            arr = lf_probe._extract_array_from_lfdata_node(node)
            self._sizes_cache = np.asarray(arr, dtype=np.float64)
        return self._sizes_cache

    @staticmethod
    def _load_source(src: Path | bytes):
        if isinstance(src, (bytes, bytearray)):
            _, _, obj = lf_probe._load_lfdata_bytes(bytes(src), label="<inline>")
            return obj
        _, _, obj = lf_probe._load_lfdata_file(src)
        return obj

    def read_column(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (full_values, valid_mask) arrays of length n_cells for the named column."""
        if name not in self._column_specs:
            raise KeyError(f"Column {name!r} not found. Available: {self.column_names}")
        spec = self._column_specs[name]
        if "values_and_filter" in spec:
            tup = self._load_source(spec["values_and_filter"])
            vals = np.asarray(lf_probe._extract_array_from_lfdata_node(tup[0]))
            mask = np.asarray(lf_probe._extract_array_from_lfdata_node(tup[1]), dtype=bool)
        elif "values" in spec and "status" in spec:
            vals = np.asarray(lf_probe._extract_array_from_lfdata_node(self._load_source(spec["values"])))
            status = np.asarray(lf_probe._extract_array_from_lfdata_node(self._load_source(spec["status"])))
            mask = status == 0
        elif "values" in spec and "filter" in spec:
            vals = np.asarray(lf_probe._extract_array_from_lfdata_node(self._load_source(spec["values"])))
            mask = np.asarray(lf_probe._extract_array_from_lfdata_node(self._load_source(spec["filter"])), dtype=bool)
        else:
            raise ValueError(f"Unsupported column storage keys for {name!r}: {list(spec.keys())}")

        n = len(mask)
        if vals.dtype.kind == "f":
            full = np.full(n, np.nan, dtype=vals.dtype)
        elif vals.dtype.kind == "b":
            full = np.zeros(n, dtype=bool)
        else:
            full = np.full(n, -1, dtype=vals.dtype)
        if int(mask.sum()) == len(vals):
            full[mask] = vals
        elif len(vals) == n:
            full = vals
        return full, mask

    def to_pyvista(
        self,
        columns: list[str] | None = None,
        active_only: bool = True,
        mask: np.ndarray | None = None,
        as_voxels: bool = False,
    ):
        """Convert sub-blocked model cells into a pyvista.PolyData (centroids) or rotated
        pyvista.UnstructuredGrid (VTK_HEXAHEDRON 3D boxes when as_voxels=True).
        """
        pv = _require_pyvista()
        c = self.centroids()
        s = self.sizes()
        col_list = self.column_names if columns is None else list(columns)

        loaded: dict[str, np.ndarray] = {}
        any_valid = np.zeros(len(c), dtype=bool)
        for cname in col_list:
            vals, vmask = self.read_column(cname)
            loaded[cname] = vals
            any_valid |= vmask

        if mask is not None:
            sel = np.asarray(mask, dtype=bool)
        elif active_only and col_list and any_valid.any():
            sel = any_valid
        else:
            sel = np.ones(len(c), dtype=bool)

        c_sel = c[sel]
        s_sel = s[sel] if s is not None else None

        if not as_voxels:
            data = {}
            if s_sel is not None:
                data["dX"] = s_sel[:, 0]
                data["dY"] = s_sel[:, 1]
                data["dZ"] = s_sel[:, 2]
            for cname, arr in loaded.items():
                data[cname] = arr[sel]
            return _make_pv_points(pv, c_sel, data)

        if s_sel is None:
            raise ValueError(f"{self.name}: cell sizes array is required for as_voxels=True")

        # Build exact rotated VTK_HEXAHEDRON cells using world = centroid + local_offset @ R
        R = self.definition.get("rotation_matrix")
        if R is None:
            R = np.eye(3, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)

        n = len(c_sel)
        # 8 VTK_HEXAHEDRON local corners: bottom CCW (z=-0.5), top CCW (z=+0.5)
        signs = np.array(
            [
                [-0.5, -0.5, -0.5],
                [+0.5, -0.5, -0.5],
                [+0.5, +0.5, -0.5],
                [-0.5, +0.5, -0.5],
                [-0.5, -0.5, +0.5],
                [+0.5, -0.5, +0.5],
                [+0.5, +0.5, +0.5],
                [-0.5, +0.5, +0.5],
            ],
            dtype=np.float64,
        )
        # local_offsets: (n, 8, 3) -> rotate via @ R -> translate by c_sel
        local_offs = s_sel[:, None, :] * signs[None, :, :]
        world_pts = (local_offs @ R + c_sel[:, None, :]).reshape(n * 8, 3)

        idx = np.arange(n * 8, dtype=np.int64).reshape(n, 8)
        cells = np.hstack([np.full((n, 1), 8, dtype=np.int64), idx]).ravel()
        celltypes = np.full(n, 12, dtype=np.uint8)  # VTK_HEXAHEDRON = 12
        ug = pv.UnstructuredGrid(cells, celltypes, _native_array(world_pts))
        ug.cell_data["dX"] = _native_array(s_sel[:, 0])
        ug.cell_data["dY"] = _native_array(s_sel[:, 1])
        ug.cell_data["dZ"] = _native_array(s_sel[:, 2])
        for cname, arr in loaded.items():
            ug.cell_data[cname] = _native_array(arr[sel])
        return ug

    def to_geoh5(
        self,
        out_geoh5: str | Path,
        columns: list[str] | None = None,
        active_only: bool = True,
        mask: np.ndarray | None = None,
    ) -> Path:
        """Export sub-blocked model centroids + dX/dY/dZ + columns into a GeoH5 (.geoh5) Points object."""
        Workspace, _, _, _, _, Points, _, _, _ = _require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        c = self.centroids()
        s = self.sizes()
        col_list = self.column_names if columns is None else list(columns)
        loaded: dict[str, np.ndarray] = {}
        any_valid = np.zeros(len(c), dtype=bool)
        for cname in col_list:
            vals, vmask = self.read_column(cname)
            loaded[cname] = vals
            any_valid |= vmask

        if mask is not None:
            sel = np.asarray(mask, dtype=bool)
        elif active_only and col_list and any_valid.any():
            sel = any_valid
        else:
            sel = np.ones(len(c), dtype=bool)

        pdata = {}
        if s is not None:
            pdata["dX"] = s[sel, 0]
            pdata["dY"] = s[sel, 1]
            pdata["dZ"] = s[sel, 2]
        for cname, arr in loaded.items():
            pdata[cname] = arr[sel]

        with Workspace.create(out) as ws:
            pts = Points.create(ws, name=self.name, vertices=c[sel])
            _attach_geoh5_vertex_data(pts, pdata)
        return out


def _read_aproj_subblocked_models(aproj_path: Path) -> list[SubBlockedModelData]:
    """Read native Leapfrog SubBlockedModelBlock(s) and their evaluated/calculated columns from .aproj."""
    conn = sqlite3.connect(f"file:{aproj_path}?mode=ro", uri=True)
    try:
        objs = {oid: lf_probe._load_zodb_record(blob) for oid, blob in conn.execute("SELECT oid, data FROM data")}
    finally:
        conn.close()

    proj_st = objs[1][1]
    blocks_map = objs[proj_st["_blocks"][1]][1]["data"]
    data_dir = aproj_path.with_name(aproj_path.name + "_data")

    def _result_sources(b_st: dict) -> dict[str, Path | bytes]:
        out: dict[str, Path | bytes] = {}
        for v in b_st.values():
            if isinstance(v, tuple) and len(v) >= 3 and v[0] == "OID" and "ResultStore" in repr(v[2]):
                rs_st = objs[v[1]][1]
                for rk_name, rk_obj in (rs_st.get("_ResultStore__result_keys") or {}).items():
                    if not isinstance(rk_obj, lf_probe._InertObj):
                        continue
                    if "ResultKey" in rk_obj._name:
                        kv = rk_obj.state.get("key") if isinstance(rk_obj.state, dict) else (
                            rk_obj.args[0] if rk_obj.args and isinstance(rk_obj.args[0], int) else None
                        )
                        if isinstance(kv, int):
                            fpath = data_dir / lf_probe.result_key_to_relpath(kv)
                            if fpath.exists():
                                out[rk_name] = fpath
                    elif rk_obj._name == "InlineDataKey" and isinstance(rk_obj.state, dict):
                        blob = rk_obj.state.get("_InlineDataKey__inline_data")
                        if isinstance(blob, (bytes, bytearray)):
                            out[rk_name] = bytes(blob)
                break
        return out

    models_by_oid: dict[int, dict[str, Any]] = {}
    col_blocks: list[tuple[str, dict, int]] = []

    for bid, ref in sorted(blocks_map.items()):
        if not (isinstance(ref, tuple) and ref[0] == "OID"):
            continue
        oid = ref[1]
        b_cls, b_st = objs[oid]
        if not isinstance(b_st, dict) or b_st.get("_deleted"):
            continue
        cls_name = b_cls.__name__.split(".")[-1] if isinstance(b_cls, type) else str(b_cls)
        if cls_name == "SubBlockedModelBlock":
            srcs = _result_sources(b_st)
            cpath = srcs.get("irregular_grid_data_cell_centroids")
            if not isinstance(cpath, Path):
                continue
            spath = srcs.get("irregular_grid_data_subblocked_cell_sizes")
            defn_obj = b_st.get("_SubBlockedModelBlock__definition")
            defn: dict[str, Any] = {
                "n_subblocks": b_st.get("_SubBlockedModelBlock__n_subblocks"),
                "variable_z": bool(b_st.get("_SubBlockedModelBlock__variable_z", False)),
            }
            if isinstance(defn_obj, lf_probe._InertObj) and isinstance(defn_obj.state, dict):
                ds = defn_obj.state
                rot_obj = ds.get("_BigBlockModelDefinition__rotation")
                if isinstance(rot_obj, lf_probe._InertObj) and isinstance(rot_obj.state, dict):
                    rs = rot_obj.state
                    defn["azimuth"] = rs.get("azimuth", 0.0)
                    defn["dip"] = rs.get("dip", 0.0)
                    defn["pitch"] = rs.get("pitch", 0.0)
                    defn["is_rotated"] = bool(rs.get("is_rotated", False))
                    rmat = lf_probe._extract_array_from_lfdata_node(rs.get("matrix"))
                    if rmat is not None:
                        defn["rotation_matrix"] = np.asarray(rmat, dtype=np.float64)
                for src_k, dst_k in (
                    ("_BigBlockModelDefinition__block_size", "parent_block_size"),
                    ("_BigBlockModelDefinition__size_in_blocks", "size_in_blocks"),
                    ("_BigBlockModelDefinition__reference", "reference"),
                ):
                    arr = lf_probe._extract_array_from_lfdata_node(ds.get(src_k))
                    if arr is not None:
                        defn[dst_k] = np.asarray(arr)
            meta = b_st.get("_SubBlockedModelBlock__metadata") or {}
            n_cells = None
            if isinstance(meta, dict) and "n_parent_blocks" in meta and "n_parent_blocks_split" in meta and "n_subblocks" in meta:
                n_cells = int(meta["n_parent_blocks"]) - int(meta["n_parent_blocks_split"]) + int(meta["n_subblocks"])
            models_by_oid[oid] = {
                "name": b_st.get("label") or f"SubBlockedModel_{bid}",
                "centroids_path": cpath,
                "sizes_path": spath if isinstance(spath, Path) else None,
                "definition": defn,
                "n_cells": n_cells,
                "columns": {},
            }
        elif cls_name.startswith("SubBlocked") and cls_name not in ("SubBlockedModelBlock", "SubBlockedModelAndValuesBlock", "SubBlockedNumericMultiEvaluationBlock"):
            parent_ref = b_st.get("subblocked_model") or b_st.get("_SubBlockedCalculatedColumnBlock__subblock_model")
            if isinstance(parent_ref, tuple) and len(parent_ref) >= 2 and parent_ref[0] == "OID":
                col_blocks.append((cls_name, b_st, parent_ref[1]))

    for cls_name, b_st, parent_oid in col_blocks:
        m = models_by_oid.get(parent_oid)
        if m is None:
            continue
        srcs = _result_sources(b_st)
        if not (("values_and_filter" in srcs) or ("values" in srcs and ("status" in srcs or "filter" in srcs))):
            continue
        label = b_st.get("label") or cls_name
        if label in m["columns"]:
            label = f"{label}_{b_st.get('_uid', len(m['columns']))}"
        m["columns"][label] = srcs

    return [
        SubBlockedModelData(
            name=m["name"],
            centroids_path=m["centroids_path"],
            sizes_path=m["sizes_path"],
            definition=m["definition"],
            column_specs=m["columns"],
            n_cells=m["n_cells"],
        )
        for m in models_by_oid.values()
    ]


class Grid2DData:
    """Read-only handle to a Leapfrog TwoDGridBlock (2D geophysical/geochemical raster grid)."""

    def __init__(
        self,
        name: str,
        shape: tuple[int, int],
        origin: tuple[float, float, float],
        spacing: tuple[float, float],
        rotation_deg: float,
        bands: dict[str, np.ndarray],
    ):
        self.name = name
        self.shape = shape  # (nx, ny)
        self.origin = origin  # (x_sw, y_sw, z)
        self.spacing = spacing  # (dx, dy) positive
        self.rotation_deg = rotation_deg
        self.bands = bands  # band_name -> float64 (ny, nx) row 0 = North

    @property
    def band_names(self) -> list[str]:
        return list(self.bands.keys())

    def to_pyvista(self):
        """Convert 2D grid into a georeferenced pyvista.ImageData (dims = (nx+1, ny+1, 1))."""
        pv = _require_pyvista()
        nx, ny = self.shape
        dx, dy = self.spacing
        grid = pv.ImageData(
            dimensions=(nx + 1, ny + 1, 1),
            spacing=(dx, dy, 1.0),
            origin=self.origin,
        )
        for bname, arr in self.bands.items():
            # Flip North-top (ny, nx) -> South-bottom for VTK ImageData cell ordering
            grid.cell_data[bname] = _native_array(arr[::-1, :].ravel(order="C"))
        return grid

    def to_geoh5(self, out_geoh5: str | Path) -> Path:
        """Export 2D grid into a standalone GeoH5 (.geoh5) Grid2D workspace."""
        Workspace, _, _, _, _, _, _, _, Grid2D = _require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        nx, ny = self.shape
        dx, dy = self.spacing
        with Workspace.create(out) as ws:
            g = Grid2D.create(
                ws,
                name=self.name,
                origin=list(self.origin),
                u_count=nx,
                v_count=ny,
                u_cell_size=dx,
                v_cell_size=dy,
                rotation=self.rotation_deg,
                dip=0.0,
            )
            payload = {
                bname: {"association": "CELL", "values": arr[::-1, :].ravel(order="C").astype(np.float32)}
                for bname, arr in self.bands.items()
            }
            if payload:
                g.add_data(payload)
        return out

    def to_xarray(self):
        """Convert 2D geophysical grid into an xarray.Dataset with (y, x) cell-center coordinates.

        From the returned Dataset, call ``.to_netcdf('grid.nc')`` or ``.to_zarr('grid.zarr')`` directly.
        """
        xr = _require_xarray()
        nx, ny = self.shape
        dx, dy = self.spacing
        xll, yll, z0 = self.origin
        x_centers = xll + (np.arange(nx, dtype=np.float64) + 0.5) * dx
        # Row 0 is North (top-down), flip to South-to-North ascending y for CF/xarray convention
        y_centers = yll + (np.arange(ny, dtype=np.float64) + 0.5) * dy
        data_vars = {
            bname: (("y", "x"), arr[::-1, :].copy())
            for bname, arr in self.bands.items()
        }
        return xr.Dataset(
            data_vars=data_vars,
            coords={"y": ("y", y_centers), "x": ("x", x_centers)},
            attrs={
                "name": self.name,
                "elevation": float(z0),
                "dx": float(dx),
                "dy": float(dy),
                "rotation_deg": float(self.rotation_deg),
                "source_format": "Leapfrog TwoDGridBlock",
            },
        )

    def to_netcdf(self, out_nc: str | Path, engine: str | None = None) -> Path:
        """Write 2D geophysical grid to a CF-style NetCDF (.nc) file via xarray."""
        out = Path(out_nc)
        out.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {"engine": engine} if engine else {}
        self.to_xarray().to_netcdf(out, **kwargs)
        return out

    def to_zarr(self, out_zarr: str | Path, mode: str = "w") -> Path:
        """Write 2D geophysical grid to a cloud-native Zarr store (.zarr) via xarray."""
        out = Path(out_zarr)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_xarray().to_zarr(out, mode=mode)
        return out

    def to_ascii_grid(self, out_dir: str | Path, nodata: float = -9999.0) -> list[Path]:
        """Export each band to an Esri ASCII Grid (.asc) file (zero external dependencies).

        Readable directly in QGIS, ArcGIS, GDAL, Surfer, and Oasis montaj.
        """
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        nx, ny = self.shape
        dx, dy = self.spacing
        xll, yll, _ = self.origin
        written: list[Path] = []
        for bname, arr in self.bands.items():
            slug = lf_probe._sanitize_filename(f"{self.name}_{bname}")
            fp = out_p / f"{slug}.asc"
            data = np.where(np.isfinite(arr), arr, nodata)
            hdr_lines = [
                f"ncols         {nx}",
                f"nrows         {ny}",
                f"xllcorner     {xll:.6f}",
                f"yllcorner     {yll:.6f}",
            ]
            if abs(dx - dy) < 1e-6:
                hdr_lines.append(f"cellsize      {dx:.6f}")
            else:
                hdr_lines.append(f"dx            {dx:.6f}")
                hdr_lines.append(f"dy            {dy:.6f}")
            hdr_lines.append(f"NODATA_value  {nodata}")
            with fp.open("w", encoding="utf-8") as f:
                f.write("\n".join(hdr_lines) + "\n")
                np.savetxt(f, data, fmt="%.6g")
            written.append(fp)
        return written

    def to_geotiff(self, out_tif: str | Path, crs: str | None = None) -> Path:
        """Export all bands to a multi-band GeoTIFF (.tif) using rasterio (optional dependency)."""
        try:
            import rasterio
            from rasterio.transform import from_origin
        except ImportError as exc:
            raise ImportError("rasterio is required for GeoTIFF export. Install with: pip install rasterio") from exc
        out = Path(out_tif)
        out.parent.mkdir(parents=True, exist_ok=True)
        nx, ny = self.shape
        dx, dy = self.spacing
        xll, yll, _ = self.origin
        y_north = yll + ny * dy
        transform = from_origin(xll, y_north, dx, dy)
        band_names = list(self.bands.keys())
        with rasterio.open(
            out,
            "w",
            driver="GTiff",
            height=ny,
            width=nx,
            count=len(band_names),
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=np.nan,
        ) as dst:
            for idx, bname in enumerate(band_names, start=1):
                dst.write(self.bands[bname].astype(np.float32), idx)
                dst.set_band_description(idx, bname)
        return out


def _read_aproj_2d_grids(aproj_path: Path) -> list[Grid2DData]:
    """Read TwoDGridBlock + TwoDGridValuesBlock 2D geophysical grids from .aproj."""
    conn = sqlite3.connect(f"file:{aproj_path}?mode=ro", uri=True)
    try:
        objs = {oid: lf_probe._load_zodb_record(blob) for oid, blob in conn.execute("SELECT oid, data FROM data")}
    finally:
        conn.close()

    proj_st = objs[1][1]
    blocks_map = objs[proj_st["_blocks"][1]][1]["data"]
    data_dir = aproj_path.with_name(aproj_path.name + "_data")

    def _result_paths(b_st: dict) -> dict[str, Path]:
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
        if cls_name == "TwoDGridBlock":
            nc = b_st.get("number_of_cells")
            if not (isinstance(nc, (tuple, list)) and len(nc) == 2):
                continue
            nx, ny = int(nc[0]), int(nc[1])
            reg = b_st.get("registration") or b_st.get("geo_reference")
            origin = (0.0, 0.0, float(b_st.get("fixed_elevation") or 0.0))
            spacing = (1.0, 1.0)
            rot_deg = 0.0
            if isinstance(reg, lf_probe._InertObj) and isinstance(reg.state, dict):
                pts = {}
                for mk in ("marker1", "marker2", "marker3"):
                    m_obj = reg.state.get(mk)
                    if isinstance(m_obj, lf_probe._InertObj) and isinstance(m_obj.state, dict):
                        wd = lf_probe._extract_array_from_lfdata_node(m_obj.state.get("_world"))
                        if wd is not None and len(wd) >= 2:
                            pts[mk] = np.asarray(wd, dtype=np.float64)
                if {"marker1", "marker2", "marker3"}.issubset(pts.keys()):
                    p1, p2, p3 = pts["marker1"], pts["marker2"], pts["marker3"]
                    du = (p2 - p1) / max(nx, 1)
                    dv = (p3 - p1) / max(ny, 1)
                    dx = float(np.hypot(du[0], du[1]))
                    dy = float(np.hypot(dv[0], dv[1]))
                    spacing = (dx, dy)
                    # marker3 is South-West (bottom-left) corner for top-down North-up rasters
                    z0 = float(p3[2]) if len(p3) >= 3 else float(b_st.get("fixed_elevation") or 0.0)
                    origin = (float(p3[0]), float(p3[1]), z0)
                    rot_deg = float(np.degrees(np.arctan2(du[1], du[0])))
            grids_by_oid[oid] = {
                "name": b_st.get("label") or f"Grid2D_{bid}",
                "shape": (nx, ny),
                "origin": origin,
                "spacing": spacing,
                "rotation_deg": rot_deg,
                "bands": {},
            }
        elif cls_name == "TwoDGridValuesBlock":
            gref = b_st.get("grid")
            if isinstance(gref, tuple) and len(gref) >= 2 and gref[0] == "OID":
                val_blocks.append((b_st, gref[1]))

    for b_st, parent_oid in val_blocks:
        g = grids_by_oid.get(parent_oid)
        if g is None:
            continue
        rpaths = _result_paths(b_st)
        if "values" not in rpaths:
            continue
        try:
            _, _, vals = lf_probe._load_lfdata_file(rpaths["values"])
            vals = np.asarray(lf_probe._extract_array_from_lfdata_node(vals), dtype=np.float64)
        except Exception:
            continue
        nx, ny = g["shape"]
        n_cells = nx * ny
        bname = b_st.get("label") or b_st.get("band_name") or "Band"
        if "filter_mask" in rpaths:
            try:
                _, _, fm = lf_probe._load_lfdata_file(rpaths["filter_mask"])
                fm = np.asarray(lf_probe._extract_array_from_lfdata_node(fm), dtype=bool)
            except Exception:
                fm = None
            if fm is not None and len(fm) == n_cells and int(fm.sum()) == len(vals):
                full = np.full(n_cells, np.nan, dtype=np.float64)
                full[fm] = vals
                g["bands"][bname] = full.reshape((ny, nx))
                continue
        if len(vals) == n_cells:
            g["bands"][bname] = vals.reshape((ny, nx))

    return [
        Grid2DData(
            name=g["name"],
            shape=g["shape"],
            origin=g["origin"],
            spacing=g["spacing"],
            rotation_deg=g["rotation_deg"],
            bands=g["bands"],
        )
        for g in grids_by_oid.values()
        if g["bands"]
    ]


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


def _require_xarray():
    try:
        import xarray as xr
        return xr
    except ImportError as exc:
        raise ImportError(
            "xarray is required for NetCDF / Zarr / Dataset export. Install with: pip install xarray h5netcdf zarr"
        ) from exc


def voxel_grid_to_xarray(grid_dict: dict[str, Any]):
    """Convert a regular 3D ExternalGocadGridBlock dict into an xarray.Dataset with (z, y, x) coords."""
    xr = _require_xarray()
    reg = grid_dict.get("regular")
    if reg is None:
        raise ValueError(f"Voxel grid {grid_dict.get('name')!r} is irregular/rotated; cannot build rectilinear xarray.Dataset")
    nx, ny, nz = reg["shape"]
    dx, dy, dz = reg["spacing"]
    ox, oy, oz = reg["origin"]
    x_c = ox + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y_c = oy + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    z_c = oz + (np.arange(nz, dtype=np.float64) + 0.5) * dz
    data_vars = {}
    for k, arr in grid_dict["cell_data"].items():
        # Leapfrog centroids are Fortran (nx, ny, nz) -> transpose to CF-friendly (z, y, x)
        cube = np.asarray(arr).reshape((nx, ny, nz), order="F").transpose(2, 1, 0).copy()
        data_vars[k] = (("z", "y", "x"), cube)
    return xr.Dataset(
        data_vars=data_vars,
        coords={"z": ("z", z_c), "y": ("y", y_c), "x": ("x", x_c)},
        attrs={
            "name": grid_dict["name"],
            "dx": float(dx),
            "dy": float(dy),
            "dz": float(dz),
            "source_format": "Leapfrog ExternalGocadGridBlock",
        },
    )


def fastrbf_to_xarray(
    lfdata_path: str | Path,
    shape: tuple[int, int, int] = (30, 30, 20),
    bounds: tuple[float, float, float, float, float, float] | None = None,
    scalar_name: str = "FastRBF",
):
    """Evaluate a FastRBF.objects.Solution3 (.lfdata) directly onto a 3D xarray.Dataset (z, y, x)."""
    xr = _require_xarray()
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
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    zs = np.linspace(zmin, zmax, nz)
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    vals = lf_probe.eval_fastrbf_solution3(p, pts).reshape((nz, ny, nx))
    return xr.Dataset(
        data_vars={scalar_name: (("z", "y", "x"), vals)},
        coords={"z": ("z", zs), "y": ("y", ys), "x": ("x", xs)},
        attrs={"source_format": "Leapfrog FastRBF Solution3", "basicfunc": str(st.get("basicfunc", ""))},
    )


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
    """Load Mesh3 surfaces, 3D voxel grids, and 2D geophysical grids from a Leapfrog .aproj into a pyvista.MultiBlock."""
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
    for g2 in _read_aproj_2d_grids(p):
        mb[f"Grid2D: {g2.name}"] = g2.to_pyvista()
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
        from geoh5py.objects import BlockModel, Curve, Drillhole, Grid2D, Points, Surface
        return Workspace, ContainerGroup, DrillholeGroup, Surface, Curve, Points, Drillhole, BlockModel, Grid2D
    except ImportError as exc:
        raise ImportError(
            "geoh5py is required for GeoH5 (.geoh5) export. Install with: pip install geoh5py"
        ) from exc


def _attach_geoh5_vertex_data(entity: Any, point_data: dict[str, np.ndarray]) -> None:
    payload = {}
    for name, vals in (point_data or {}).items():
        arr = np.asarray(vals)
        if arr.ndim == 1:
            if arr.dtype.kind == "f":
                cast = arr.astype(np.float32)
            elif arr.dtype.kind == "b":
                cast = arr.astype(np.int32)
            else:
                cast = arr.astype(np.int32)
            payload[name] = {"association": "VERTEX", "values": cast}
    if payload:
        entity.add_data(payload)


def lfview_to_geoh5(lfview_path: str | Path, out_geoh5: str | Path) -> Path:
    """Convert a Leapfrog Viewer (.lfview) scene into a Geoscience ANALYST .geoh5 workspace."""
    Workspace, ContainerGroup, _, Surface, Curve, Points, _, _, _ = _require_geoh5py()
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
    Workspace, ContainerGroup, DrillholeGroup, Surface, _, Points, Drillhole, BlockModel, Grid2D = _require_geoh5py()
    p = Path(aproj_path)
    out = Path(out_geoh5)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    _, proj_label, _, _, _, _ = lf_probe._inspect_aproj_blocks(p)
    n_surf = 0
    n_holes = 0
    n_grids = 0
    n_grids_2d = 0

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

        grids_2d = _read_aproj_2d_grids(p)
        if grids_2d:
            grp_2d = ContainerGroup.create(ws, name=f"{proj_label}_Grids2D")
            for g2 in grids_2d:
                nx, ny = g2.shape
                dx, dy = g2.spacing
                ent = Grid2D.create(
                    ws,
                    name=g2.name,
                    parent=grp_2d,
                    origin=list(g2.origin),
                    u_count=nx,
                    v_count=ny,
                    u_cell_size=dx,
                    v_cell_size=dy,
                    rotation=g2.rotation_deg,
                    dip=0.0,
                )
                payload = {
                    bname: {"association": "CELL", "values": arr[::-1, :].ravel(order="C").astype(np.float32)}
                    for bname, arr in g2.bands.items()
                }
                if payload:
                    ent.add_data(payload)
                n_grids_2d += 1

    print(
        f"=== GEOH5 EXPORT (.aproj): {p.name} ({proj_label}) -> {out} ===\n"
        f"  Surfaces={n_surf}, Drillholes={n_holes}, VoxelGrids={n_grids}, Grids2D={n_grids_2d}"
    )
    return out


def msh_to_geoh5(msh_path: str | Path, out_geoh5: str | Path) -> Path:
    """Convert a Leapfrog binary .msh file into a GeoH5 (.geoh5) Surface."""
    Workspace, _, _, Surface, _, _, _, _, _ = _require_geoh5py()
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
    p = argparse.ArgumentParser(description="Convert Leapfrog files (.lfview, .aproj, .msh) to VTK (.vtp/.vtm/.vtu) or GeoH5 (.geoh5)")
    p.add_argument("input", type=Path, help="Input .lfview, .aproj, or .msh file")
    p.add_argument("--to", choices=["vtk", "geoh5"], required=True, help="Target open-source format")
    p.add_argument("--out", type=Path, required=True, help="Output directory (for vtk) or file path (for geoh5 / .msh / --block-model)")
    p.add_argument("--no-invert-dip", action="store_true", help="Keep raw Leapfrog survey dip signs when exporting GeoH5 drillholes")
    p.add_argument("--block-model", action="store_true", help="Export native SubBlockedModelBlock from .aproj (to .vtu/.vtp or .geoh5)")
    p.add_argument("--voxels", action="store_true", help="With --block-model --to vtk, write exact 3D rotated VTK_HEXAHEDRON cells (.vtu)")
    p.add_argument("--columns", type=str, default=None, help="Comma-separated block model column names to include (default: all)")
    p.add_argument("--filter-column", type=str, default=None, help="Boolean block model column name used to filter exported blocks")
    args = p.parse_args()

    ext = args.input.suffix.lower()
    if args.block_model:
        if ext != ".aproj":
            raise ValueError("--block-model requires a .aproj input file")
        bms = _read_aproj_subblocked_models(args.input)
        if not bms:
            raise ValueError(f"No SubBlockedModelBlock found in {args.input.name}")
        bm = bms[0]
        col_list = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
        mask = None
        if args.filter_column:
            fvals, fvalid = bm.read_column(args.filter_column)
            mask = np.asarray(fvals, dtype=bool) & fvalid
        if args.to == "geoh5":
            bm.to_geoh5(args.out, columns=col_list, active_only=(mask is None), mask=mask)
            print(f"=== BLOCK MODEL GEOH5 EXPORT: {bm.name!r} -> {args.out} ===")
        else:
            mesh = bm.to_pyvista(columns=col_list, active_only=(mask is None), mask=mask, as_voxels=args.voxels)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            mesh.save(str(args.out))
            print(f"=== BLOCK MODEL VTK EXPORT: {bm.name!r} ({mesh.n_cells:,} cells) -> {args.out} ===")
        return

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
