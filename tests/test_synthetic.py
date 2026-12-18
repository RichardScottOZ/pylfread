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
