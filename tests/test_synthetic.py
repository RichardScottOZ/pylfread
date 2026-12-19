"""Pure synthetic unit tests (no downloaded datasets required)."""

from __future__ import annotations

import io
import json
import pickle
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

import lf_convert
import lf_probe
from openlf import LFData, LFView, MSH, scan_unseen


def _build_synthetic_lfview(
    out_path: Path,
    *,
    version: str = "21.0",
    use_shift: bool = True,
    tri_dtype: str = "uint24",
    omit_compression_attr: bool = False,
    secret_shape_name: str = "SECRET_OREBODY_999",
    multi_scene: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a valid minimal .lfview binary file for testing."""
    shift = np.array([400000.0, 4370000.0, 1200.0], dtype=np.float64)
    verts_world = np.array(
        [
            [400000.0, 4370000.0, 1200.0],
            [400100.0, 4370000.0, 1210.0],
            [400100.0, 4370100.0, 1220.0],
            [400000.0, 4370100.0, 1205.0],
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    elev = verts_world[:, 2].astype(">f4")

    if use_shift:
        v_raw = (verts_world - shift).astype(">f4").tobytes()
        shift_attr = f' shift="{shift[0]} {shift[1]} {shift[2]}"'
    else:
        v_raw = verts_world.astype(">f4").tobytes()
        shift_attr = ""

    if tri_dtype == "uint24":
        flat = tris.ravel()
        t_bytes = bytearray()
        for val in flat:
            t_bytes.extend([(val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF])
        t_raw = bytes(t_bytes)
    elif tri_dtype == "uint16":
        t_raw = tris.astype(">u2").tobytes()
    elif tri_dtype == "uint8":
        t_raw = tris.astype(">u1").tobytes()
    else:
        raise ValueError(tri_dtype)

    v_z = zlib.compress(v_raw)
    t_z = zlib.compress(t_raw)
    e_z = zlib.compress(elev.tobytes())
    data_blob = v_z + t_z + e_z

    off_v = 0
    off_t = len(v_z)
    off_e = off_t + len(t_z)

    dt_attr = "" if omit_compression_attr else ' compression="zlib"'
    scene_block = f"""  <scene>
    <name>SECRET_SCENE_ALPHA</name>
    <shape>
      <name>{secret_shape_name}</name>
      <mesh>
        <locations><array idref="array_0" /></locations>
        <faces><array idref="array_1" /></faces>
        <selection>
          <detail>
            <name>Elevation</name>
            <value><numeric><per>vertex</per><array idref="array_2" /></numeric></value>
          </detail>
        </selection>
      </mesh>
    </shape>
  </scene>"""

    extra_scene = ""
    if multi_scene:
        extra_scene = """
  <scene>
    <name>SECRET_SCENE_BETA</name>
    <shape>
      <name>SECOND_SHAPE</name>
      <points>
        <locations><array idref="array_0" /></locations>
      </points>
    </shape>
  </scene>"""

    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<lfview version="{version}">
  <head>
    <meta name="generator" content="SyntheticTest 1.0" />
    <meta name="created" content="2026-01-01T00:00:00" />
  </head>
  <data-table{dt_attr}>
    <array-data id="array_0" offset="{off_v}" length="{len(v_z)}" class="vector" datatype="float32" n-elements="4"{shift_attr} />
    <array-data id="array_1" offset="{off_t}" length="{len(t_z)}" class="triangle" datatype="{tri_dtype}" n-elements="2" />
    <array-data id="array_2" offset="{off_e}" length="{len(e_z)}" class="scalar" datatype="float32" n-elements="4" />
  </data-table>
{scene_block}{extra_scene}
</lfview>
""".encode("utf-8")

    data_off = 0x100
    data_len = len(data_blob)
    xml_off = data_off + data_len
    xml_len = len(xml)

    banner = f"LFView-{version}".ljust(16).encode("ascii") + b"\r\n\x1a\n"
    header = bytearray(0x100)
    header[0:4] = b"\x81\x82\x83\x84"
    header[4:24] = banner
    struct.pack_into(">QQQQQ", header, 0x18, 0, data_off, data_len, xml_off, xml_len)
    header[0x40 : 0x40 + 10] = b"successful"

    out_path.write_bytes(bytes(header) + data_blob + xml)
    return verts_world, tris


@pytest.mark.parametrize("tri_dtype", ["uint8", "uint16", "uint24"])
def test_synthetic_lfview_v21_roundtrip(tmp_path: Path, tri_dtype: str):
    p = tmp_path / f"syn_{tri_dtype}.lfview"
    expected_v, expected_t = _build_synthetic_lfview(p, version="21.0", tri_dtype=tri_dtype)

    scene = LFView(p)
    assert scene.version == "21.0"
    assert scene.status == "successful"
    assert scene.generator == "SyntheticTest 1.0"

    vtm = scene.to_vtk(tmp_path / f"vtk_{tri_dtype}")
    assert vtm.exists()

    pv = pytest.importorskip("pyvista")
    mb = scene.to_pyvista()
    assert len(mb) == 1
    mesh = mb[0]
    assert np.allclose(mesh.points, expected_v, atol=1e-4)
    assert "Elevation" in mesh.point_data
    assert np.allclose(mesh.point_data["Elevation"], expected_v[:, 2], atol=1e-4)

    mb_vtm = pv.read(vtm)
    assert np.allclose(mb_vtm[0].points, expected_v, atol=1e-4)

    geoh5py = pytest.importorskip("geoh5py")
    g5 = scene.to_geoh5(tmp_path / f"syn_{tri_dtype}.geoh5")
    with geoh5py.Workspace(g5) as ws:
        assert len(ws.objects) == 1
        surf = ws.objects[0]
        assert np.allclose(surf.vertices, expected_v, atol=1e-4)
        assert np.array_equal(surf.cells, expected_t)


def test_synthetic_lfview_v3_multiscene_and_auto_zlib(tmp_path: Path):
    p = tmp_path / "syn_v3.lfview"
    _build_synthetic_lfview(
        p,
        version="3.0",
        use_shift=False,
        tri_dtype="uint16",
        omit_compression_attr=True,
        multi_scene=True,
    )
    scene = LFView(p)
    assert scene.version == "3.0"
    assert len(scene.scenes) == 2
    assert len(scene.shape_names) == 2

    pv = pytest.importorskip("pyvista")
    mb = scene.to_pyvista()
    assert len(mb) == 2
    assert len(scene.to_pyvista(scene_index=0)) == 1


def test_synthetic_msh_roundtrip(tmp_path: Path):
    verts = np.array([[10.0, 20.0, 30.0], [11.0, 20.0, 31.0], [10.0, 21.0, 32.0]], dtype="<f8")
    tris = np.array([[0, 1, 2]], dtype="<i4")
    header = b"%% Leapfrog\n[index]\nLocation Double 3 3;\nTri Integer 3 1;\n[end]" + b"\x00" * 0x14
    msh_path = tmp_path / "tri.msh"
    msh_path.write_bytes(header + verts.tobytes() + tris.tobytes())

    m = MSH(msh_path)
    assert np.array_equal(m.vertices, verts)
    assert np.array_equal(m.triangles, tris)

    vtp = m.to_vtk(tmp_path / "tri.vtp")
    assert vtp.exists()

    pv = pytest.importorskip("pyvista")
    mesh = m.to_pyvista()
    assert np.array_equal(mesh.points, verts)
    assert np.array_equal(pv.read(vtp).points, verts)

    geoh5py = pytest.importorskip("geoh5py")
    g5 = m.to_geoh5(tmp_path / "tri.geoh5")
    with geoh5py.Workspace(g5) as ws:
        assert np.array_equal(ws.objects[0].vertices, verts)


def test_result_key_base32_mapping():
    assert lf_probe.result_key_to_relpath(0) == "a/aaaaaaaaaaaa.lfdata"
    assert lf_probe.result_key_to_relpath(146) == "s/iaaaaaaaaaaa.lfdata"
    assert lf_probe.result_key_to_relpath(151) == "s/4aaaaaaaaaaa.lfdata"


def test_lfsc_detection_and_unseen_privacy(tmp_path: Path):
    # 1. Encrypted .lfsc detection
    lfsc = tmp_path / "legacy.lfsc"
    lfsc.write_bytes(b"%Leapfrog-1.2\x00\x00\x00" + bytes(range(256)) * 4)
    tri = lf_probe.triage_text(lfsc)
    assert "Legacy Leapfrog Encrypted Scene" in tri
    rep_lfsc = scan_unseen(lfsc)
    assert rep_lfsc["unseen"]["encrypted_lfsc_mod16"] == 0

    # 2. Strict privacy guarantee on scan_unseen()
    secret_lfv = tmp_path / "TOP_SECRET_GOLD_MINE.lfview"
    _build_synthetic_lfview(secret_lfv, secret_shape_name="CONFIDENTIAL_AU_ZONE_77")
    rep_json = json.dumps(scan_unseen(secret_lfv))
    for canary in ("TOP_SECRET_GOLD_MINE", "CONFIDENTIAL_AU_ZONE_77", "SECRET_SCENE_ALPHA", "400000", "4370000"):
        assert canary not in rep_json, f"Privacy leak detected: {canary!r} appeared in unseen report!"


def test_synthetic_lfdata_pickle_plus_arrays_and_buffer(tmp_path: Path):
    """Test lfdata-1.0 'pickle_plus_arrays' (16-byte aligned trailing .npy streams) and 'buffer' codecs."""
    magic = b"\x80\x81\x82\x84\x88\x90\xa0\xc0"

    # 1. Synthetic 'buffer' codec .lfdata
    hdr_buf = magic + b"lfdata-1.0".ljust(24, b"\x00") + b"buffer".ljust(32, b"\x00")
    payload = b"\x01\x02\x03\x04RGBA_PIXEL_BYTES"
    buf_path = tmp_path / "syn_buf.lfdata"
    buf_path.write_bytes(hdr_buf + payload)

    lfd_buf = LFData(buf_path)
    assert lfd_buf.version == "lfdata-1.0"
    assert lfd_buf.codec == "buffer"
    assert lfd_buf.root_type == "bytes"
    assert lfd_buf._obj == payload
    assert scan_unseen(buf_path)["unseen"] == {}

    # 2. Synthetic 'pickle_plus_arrays' .lfdata with two persistent NumPy arrays
    arr0 = np.array([[10.0, 20.0, 30.0], [11.0, 20.0, 31.0], [10.0, 21.0, 32.0]], dtype=np.float64)
    arr1 = np.array([[0, 1, 2]], dtype=np.int32)

    class _ArrayRef:
        def __init__(self, key: str):
            self.key = key

    class _ArrayPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, _ArrayRef):
                return obj.key
            return None

    pkl_io = io.BytesIO()
    _ArrayPickler(pkl_io, protocol=3).dump({"location": _ArrayRef("array_0"), "tri": _ArrayRef("array_1")})
    pkl_bytes = pkl_io.getvalue()

    hdr_pa = magic + b"lfdata-1.0".ljust(24, b"\x00") + b"pickle_plus_arrays".ljust(32, b"\x00")
    out = bytearray(hdr_pa)
    out.extend(pkl_bytes)
    for arr in (arr0, arr1):
        rem = len(out) % 16
        if rem:
            out.extend(b"\x00" * (16 - rem))
        abio = io.BytesIO()
        np.save(abio, arr, allow_pickle=False)
        out.extend(abio.getvalue())

    pa_path = tmp_path / "syn_pa.lfdata"
    pa_path.write_bytes(bytes(out))

    lfd_pa = LFData(pa_path)
    assert lfd_pa.version == "lfdata-1.0"
    assert lfd_pa.codec == "pickle_plus_arrays"
    assert np.array_equal(lfd_pa._obj["location"], arr0)
    assert np.array_equal(lfd_pa._obj["tri"], arr1)
    assert scan_unseen(pa_path)["unseen"] == {}


def test_synthetic_subblocked_rotated_voxels_and_inline_key(tmp_path: Path):
    """Test rotated SubBlockedModelData (world = centroid + local @ R), InlineDataKey bytes, and _reconstruct."""
    # 1. Verify inert numpy.core.multiarray._reconstruct decoding
    orig = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pkl_arr = pickle.dumps(orig, protocol=4)
    inert_arr = lf_probe._InertUnpickler(io.BytesIO(pkl_arr)).load()
    decoded_arr = lf_probe._extract_array_from_lfdata_node(inert_arr)
    assert np.array_equal(decoded_arr, orig)

    # 2. Build a 2-cell rotated SubBlockedModelData using pickle_plus_arrays + inline bytes column
    magic = b"\x80\x81\x82\x84\x88\x90\xa0\xc0"

    def _write_pa(path: Path | None, obj_dict_or_arr) -> bytes:
        class _Ref:
            def __init__(self, k: str):
                self.k = k

        class _P(pickle.Pickler):
            def persistent_id(self, o):
                return o.k if isinstance(o, _Ref) else None

        arrs = []
        def _pack(x):
            if isinstance(x, np.ndarray):
                k = f"array_{len(arrs)}"
                arrs.append(x)
                return _Ref(k)
            if isinstance(x, tuple):
                return tuple(_pack(i) for i in x)
            return x

        pbio = io.BytesIO()
        _P(pbio, protocol=3).dump(_pack(obj_dict_or_arr))
        buf = bytearray(magic + b"lfdata-1.0".ljust(24, b"\x00") + b"pickle_plus_arrays".ljust(32, b"\x00"))
        buf.extend(pbio.getvalue())
        for a in arrs:
            rem = len(buf) % 16
            if rem:
                buf.extend(b"\x00" * (16 - rem))
            abio = io.BytesIO()
            np.save(abio, a, allow_pickle=False)
            buf.extend(abio.getvalue())
        raw = bytes(buf)
        if path is not None:
            path.write_bytes(raw)
        return raw

    centroids = np.array([[100.0, 200.0, -50.0], [100.0, 190.0, -50.0]], dtype=np.float64)
    sizes = np.array([[10.0, 20.0, 4.0], [10.0, 20.0, 2.0]], dtype=np.float64)
    c_path = tmp_path / "centroids.lfdata"
    s_path = tmp_path / "sizes.lfdata"
    _write_pa(c_path, centroids)
    _write_pa(s_path, sizes)

    # InlineDataKey-style bytes payload (values + status)
    vals_inline = _write_pa(None, np.array([1.25], dtype=np.float64))
    status_inline = _write_pa(None, np.array([0, 3], dtype=np.uint8))

    bm = lf_convert.SubBlockedModelData(
        name="SyntheticBM",
        centroids_path=c_path,
        sizes_path=s_path,
        definition={"azimuth": 90.0, "dip": 0.0, "pitch": 0.0, "is_rotated": True, "rotation_matrix": orig},
        column_specs={"Au": {"values": vals_inline, "status": status_inline}},
        n_cells=2,
    )
    vals, mask = bm.read_column("Au")
    assert mask.tolist() == [True, False]
    assert vals[0] == pytest.approx(1.25)
    assert np.isnan(vals[1])

    pv = pytest.importorskip("pyvista")
    ug = bm.to_pyvista(columns=["Au"], active_only=True, as_voxels=True)
    assert ug.n_cells == 1
    assert ug.n_points == 8
    # Corner 0 = centroid + (-5, -10, -2) @ R; with R=[[0,-1,0],[1,0,0],[0,0,1]], (-5,-10,-2)@R = (-10, +5, -2)
    assert np.allclose(ug.points[0], [90.0, 205.0, -52.0], atol=1e-9)

    geoh5py = pytest.importorskip("geoh5py")
    g5 = bm.to_geoh5(tmp_path / "syn_bm.geoh5", columns=["Au"], active_only=True)
    with geoh5py.Workspace(g5, mode="r") as ws:
        assert len(ws.objects) == 1
        assert ws.objects[0].n_vertices == 1


def test_synthetic_2d_grid_roundtrip(tmp_path: Path):
    """Test Grid2DData North-top (ny, nx) -> PyVista ImageData and GeoH5 Grid2D export."""
    # 3 cols (nx=3) x 2 rows (ny=2); row 0 = North, row 1 = South
    band = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    g2 = lf_convert.Grid2DData(
        name="TMI_test",
        shape=(3, 2),
        origin=(100.0, 200.0, 0.0),
        spacing=(10.0, 20.0),
        rotation_deg=0.0,
        bands={"TMI": band},
    )
    pv = pytest.importorskip("pyvista")
    img = g2.to_pyvista()
    assert img.dimensions == (4, 3, 1)
    # Flipped South-up: [1, 2, 3, 10, 20, 30]
    assert np.allclose(img.cell_data["TMI"], [1.0, 2.0, 3.0, 10.0, 20.0, 30.0])

    geoh5py = pytest.importorskip("geoh5py")
    g5 = g2.to_geoh5(tmp_path / "tmi.geoh5")
    with geoh5py.Workspace(g5, mode="r") as ws:
        assert len(ws.objects) == 1
        ent = ws.objects[0]
        assert ent.shape == (3, 2)
        assert np.allclose(ent.children[0].values, [1.0, 2.0, 3.0, 10.0, 20.0, 30.0])

    # xarray -> NetCDF (.nc) and Zarr (.zarr) round-trip
    xr = pytest.importorskip("xarray")
    ds = g2.to_xarray()
    assert ds["TMI"].shape == (2, 3)
    assert np.allclose(ds["TMI"].values, [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    nc_path = g2.to_netcdf(tmp_path / "tmi.nc")
    with xr.open_dataset(nc_path) as ds_nc:
        assert np.allclose(ds_nc["TMI"].values, ds["TMI"].values)
    try:
        import zarr
        if int(zarr.__version__.split(".")[0]) >= 3:
            zarr_path = g2.to_zarr(tmp_path / "tmi.zarr")
            with xr.open_zarr(zarr_path) as ds_z:
                assert np.allclose(ds_z["TMI"].values, ds["TMI"].values)
    except ImportError:
        pass


def test_synthetic_minimum_curvature_desurvey_and_scalar_decode():
    # 1. Vertical hole (+90 deg positive-down)
    pts_v = lf_convert.desurvey_minimum_curvature(
        [100.0, 200.0, 50.0], [(0.0, 0.0, 90.0), (100.0, 0.0, 90.0)], [0.0, 25.0, 100.0]
    )
    assert np.allclose(pts_v, [[100.0, 200.0, 50.0], [100.0, 200.0, 25.0], [100.0, 200.0, -50.0]])

    # 2. Inclined straight hole (dip=60 deg down toward East az=90 deg)
    pts_i = lf_convert.desurvey_minimum_curvature(
        [0.0, 0.0, 0.0], [(0.0, 90.0, 60.0), (100.0, 90.0, 60.0)], [0.0, 100.0]
    )
    assert np.allclose(pts_i[1], [50.0, 0.0, -50.0 * np.sqrt(3.0)], atol=1e-9)

    # 3. Curved quarter-circle build from vertical (dip=90) to horizontal North (dip=0, az=0) over arc length pi*R/2
    R = 100.0
    arc = 0.5 * np.pi * R
    pts_c = lf_convert.desurvey_minimum_curvature(
        [0.0, 0.0, 0.0], [(0.0, 0.0, 90.0), (arc, 0.0, 0.0)], [0.0, arc / 2.0, arc]
    )
    assert np.allclose(pts_c[-1], [0.0, R, -R], atol=1e-6)

    # 4. Safe inert numpy.core.multiarray.scalar decoding (used by Legend RGB)
    s_pkl = pickle.dumps(np.float64(0.3), protocol=4)
    s_inert = lf_probe._InertUnpickler(io.BytesIO(s_pkl)).load()
    assert lf_probe._extract_scalar_from_lfdata_node(s_inert) == pytest.approx(0.3)
