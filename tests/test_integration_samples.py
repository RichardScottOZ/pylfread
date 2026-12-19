"""Integration tests against real public Leapfrog datasets.

The Dixie Valley test bundle is shipped in leapfrog_samples/ and always runs.
Additional historical/multi-edition datasets (2011 LFView-3.0, 2016 Cloncurry IOCG LFView-11.0,
2022 GNS Pukekohe LFView-18.0, 2021 Bellemare Leapfrog Geo HDF5 .lfdata, 2012/2015 .lfsc)
run automatically when present locally and skip cleanly otherwise.
"""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import numpy as np
import pytest

from openlf import AProj, LFData, LFView, scan_unseen

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = REPO_ROOT / "leapfrog_samples"
UNPACKED = SAMPLES / "_unpacked"


@pytest.fixture(scope="module")
def dixie_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    existing = UNPACKED / "dixie_valley"
    if (existing / "BRIDGE_N_Dixie_Leapfrog_Model_Pirouette_Mountain").exists():
        return existing
    zp = SAMPLES / "BRIDGE_Leafrog_Models_DixieValley.zip"
    if not zp.exists():
        pytest.skip("Dixie Valley test archive not present")
    dest = tmp_path_factory.mktemp("dixie_valley")
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(dest)
    for nz in sorted(dest.rglob("*.zip")):
        out = nz.parent / (nz.stem + "_unpacked")
        out.mkdir(exist_ok=True)
        with zipfile.ZipFile(nz) as zf:
            zf.extractall(out)
    return dest


def test_dixie_lfview_v21_vs_lfdata_and_csv(dixie_root: Path, tmp_path: Path):
    ndir = dixie_root / "BRIDGE_N_Dixie_Leapfrog_Model_Pirouette_Mountain"
    lfv = LFView(ndir / "N Dixie Viewer.lfview")
    assert lfv.version == "21.0"
    assert len(lfv.shape_names) == 11

    # Topography .lfview vs .lfdata float64 ground truth
    pv = pytest.importorskip("pyvista")
    mb = lfv.to_pyvista()
    topo_lfv = mb["Topography"]

    topo_lfdata = LFData(ndir / "N Dixie_unpacked/N Dixie.aproj_data/c/uaqaaaaaaaaa.lfdata").to_pyvista()
    assert topo_lfv.n_points == topo_lfdata.n_points == 249994
    assert np.max(np.abs(topo_lfv.points - topo_lfdata.points)) < 0.001  # < 1 mm (0.486 mm)
    assert np.array_equal(topo_lfv.faces, topo_lfdata.faces)

    # Well collars .lfview vs CSV
    with (ndir / "TGH_Hunt_Location_NDixie.csv").open(encoding="utf-8-sig") as f:
        csv_ref = {r["Name"].strip(): np.array([float(r["UTMX"]), float(r["UTMY"]), float(r["Elevation"])]) for r in csv.DictReader(f)}
    names = lfv._archive.read_paged_strings("pstrings_0")
    well_pts = mb["Wells: location"].points
    errs = [np.max(np.abs(pt - csv_ref[nm])) for nm, pt in zip(names, well_pts) if nm in csv_ref]
    assert len(errs) == 63
    assert max(errs) < 0.001  # < 1 mm (0.32 mm)

    # GeoH5 export round-trip
    geoh5py = pytest.importorskip("geoh5py")
    g5 = lfv.to_geoh5(tmp_path / "n_dixie.geoh5")
    with geoh5py.Workspace(g5) as ws:
        assert len(ws.objects) == 11


def test_dixie_aproj_v2_and_v3_plus_fastrbf(dixie_root: Path, tmp_path: Path):
    ndir = dixie_root / "BRIDGE_N_Dixie_Leapfrog_Model_Pirouette_Mountain"
    sdir = dixie_root / "BRIDGE_S_Dixie_Leapfrog_Model_Elevenmile_Canyon"

    n_proj = AProj(ndir / "N Dixie_unpacked/N Dixie.aproj")
    s_proj = AProj(sdir / "S Dixie.aproj_data_unpacked/S Dixie.aproj")
    assert n_proj.schema_version == 3
    assert s_proj.schema_version == 2
    assert n_proj.app_key == s_proj.app_key == "GI11"

    # FastRBF Solution3 evaluation on 50.0 C raw isosurface
    sol = LFData(ndir / "N Dixie_unpacked/N Dixie.aproj_data/d/4aqaaaaaaaaa.lfdata")
    assert sol.root_type == "FastRBF.objects.Solution3"
    pv = pytest.importorskip("pyvista")
    iso50 = LFData(ndir / "N Dixie_unpacked/N Dixie.aproj_data/f/aaqaaaaaaaaa.lfdata").to_pyvista()
    pred = sol.eval_fastrbf(iso50.points)
    assert abs(float(np.median(pred)) - 50.0) < 0.25

    # GeoH5 export with drillholes
    geoh5py = pytest.importorskip("geoh5py")
    g5 = n_proj.to_geoh5(tmp_path / "n_dixie_aproj.geoh5")
    with geoh5py.Workspace(g5) as ws:
        assert len(ws.objects) == 88  # 25 surfaces + 63 drillholes

    # 3D desurveyed drillholes -> PyVista & VTK
    dh_pv = n_proj.drillholes_to_pyvista()
    assert dh_pv.n_points > 30000
    assert "temp_c" in dh_pv.point_data
    vtp_dh = n_proj.drillholes_to_vtk(tmp_path / "nd_dh.vtp")
    assert vtp_dh.exists()

    assert scan_unseen(n_proj.path)["unseen"] == {}


def test_optional_2011_lfview3_christchurch():
    p = SAMPLES / "legacy_wayback/2016_christchurch_west_melton.lfview"
    if not p.exists():
        pytest.skip("Optional 2011 LFView-3.0 sample not downloaded")
    scene = LFView(p)
    assert scene.version == "3.0"
    assert len(scene.scenes) == 8
    pv = pytest.importorskip("pyvista")
    mb = scene.to_pyvista()
    assert len(mb) == 15
    assert scan_unseen(p)["unseen"] == {}


def test_optional_2016_lfview11_cloncurry_iocg():
    p = SAMPLES / "cloncurry_iocg_2016/SP453.4_si_004_Cloncurry_IOCG_LFView11.lfview"
    if not p.exists():
        pytest.skip("Optional 2016 Cloncurry IOCG LFView-11.0 sample not downloaded")
    scene = LFView(p)
    assert scene.version == "11.0"
    pv = pytest.importorskip("pyvista")
    mb = scene.to_pyvista()
    assert len(mb) == 238
    assert scan_unseen(p)["unseen"] == {}


def test_optional_2022_pukekohe_lfview18_vs_gocad():
    p = UNPACKED / "gns_pukekohe_lfview/LF_ViewerFiles/NZL_GNS_GM12a_3D_Viewer_File.lfview"
    ts = UNPACKED / "gns_pukekohe_gocad/Model_Outputs_3D/Geological_Volume_3D/NZL_GNS_GM12a_Waipapa_Group_volumeM.ts"
    if not (p.exists() and ts.exists()):
        pytest.skip("Optional GNS Pukekohe sample not downloaded")
    scene = LFView(p)
    assert scene.version == "18.0"
    pv = pytest.importorskip("pyvista")
    mb = scene.to_pyvista()
    assert len(mb) == 24
    waipapa = next(mb[k] for k in mb.keys() if "Waipapa Group" in k)

    ts_v = np.array(
        [[float(x) for x in line.split()[2:5]] for line in ts.read_text(errors="replace").splitlines() if line.startswith(("VRTX ", "PVRTX "))],
        dtype=np.float64,
    )
    assert np.max(np.abs(waipapa.points.min(axis=0) - ts_v.min(axis=0))) < 0.001


def test_optional_bellemare_hdf5_lfdata():
    ap = UNPACKED / "borealis_bellemare/Bellemare3D_model_LeapFrog_Geo.aproj"
    h5 = UNPACKED / "borealis_bellemare/Bellemare3D_model_LeapFrog_Geo.aproj_data/z/eoaaaaaaaaaa.lfdata"
    if not (ap.exists() and h5.exists()):
        pytest.skip("Optional Borealis Bellemare sample not downloaded")
    proj = AProj(ap)
    assert proj.app_key == "LG10"
    pytest.importorskip("tables")
    lfd = LFData(h5)
    assert lfd.format_kind == "hdf5-pytables"
    ds = lfd.read_hdf5()
    assert {"data", "index", "mask"}.issubset(ds.keys())
    assert scan_unseen(ap)["unseen"] == {}


def test_optional_sandstone_pickle_plus_arrays_and_voxel_grid(tmp_path: Path):
    ap = UNPACKED / "sandstone_leapfrog/Sandstone_3D.aproj"
    if not ap.exists():
        pytest.skip("Optional GSWA Sandstone 3D sample not downloaded")
    proj = AProj(ap)
    assert proj.schema_version == 2
    assert proj.app_key == "LG10"
    assert scan_unseen(ap)["unseen"] == {}

    grids = proj.voxel_grids()
    assert len(grids) == 1
    g = grids[0]
    assert g["name"] == "3D_geology"
    assert g["regular"]["shape"] == (52, 88, 52)
    assert {"VPmg_density", "VPmg_susceptibility"}.issubset(g["cell_data"].keys())
    assert int(np.isfinite(g["cell_data"]["VPmg_density"]).sum()) == 187616

    grids_2d = proj.grids_2d()
    assert len(grids_2d) == 3
    by_name = {g2.name: g2 for g2 in grids_2d}
    assert by_name["sandstone_grav_MGA50"].shape == (131, 222)
    assert by_name["sandstone_tmi_MGA50"].shape == (660, 1106)
    assert len(by_name["sandstone_KTU"].band_names) == 3

    pv = pytest.importorskip("pyvista")
    mb = proj.to_pyvista()
    assert len(mb) == 73  # 69 surfaces + 1 ImageData voxel grid + 3 2D geophysical grids
    vg = mb["VoxelGrid: 3D_geology"]
    assert isinstance(vg, pv.ImageData)
    assert vg.n_cells == 237952

    geoh5py = pytest.importorskip("geoh5py")
    from geoh5py.objects import BlockModel, Grid2D
    g5 = proj.to_geoh5(tmp_path / "sandstone_3d.geoh5")
    with geoh5py.Workspace(g5) as ws:
        bms = [o for o in ws.objects if isinstance(o, BlockModel)]
        g2s = [o for o in ws.objects if isinstance(o, Grid2D)]
        assert len(bms) == 1
        assert bms[0].shape == (52, 88, 52)
        assert len(g2s) == 3

    # xarray 3D voxel grid + 2D grid NetCDF export
    xr = pytest.importorskip("xarray")
    xr_vox = proj.voxel_grids_to_xarray()
    assert len(xr_vox) == 1
    assert xr_vox[0]["VPmg_density"].shape == (52, 88, 52)
    nc_vox = tmp_path / "vpmg.nc"
    xr_vox[0].to_netcdf(nc_vox)
    with xr.open_dataset(nc_vox) as ds_r:
        assert ds_r["VPmg_susceptibility"].shape == (52, 88, 52)

    # Optional cross-validation against paired GSWA GOCAD 3D_geology.vo (sub_sample_rate=2)
    vo_bin = UNPACKED / "sandstone_gocad/3D_Sandstone_GOCAD/3D_geology_VPmg_density@@"
    if not vo_bin.exists():
        matches = list((UNPACKED / "sandstone_gocad").rglob("3D_geology_VPmg_density@@")) if (UNPACKED / "sandstone_gocad").exists() else []
        vo_bin = matches[0] if matches else vo_bin
    if vo_bin.exists():
        raw_vo = np.fromfile(vo_bin, dtype=">f4").reshape((103, 175, 103), order="F")[::2, ::2, ::2]
        raw_vo = np.where(np.isclose(raw_vo, -99999.0, atol=1e-2), np.nan, raw_vo.astype(np.float64))
        lf_cube = g["cell_data"]["VPmg_density"].reshape((52, 88, 52), order="F")
        assert np.array_equal(np.isfinite(raw_vo), np.isfinite(lf_cube))
        assert np.nanmax(np.abs(raw_vo - lf_cube)) == 0.0


def test_optional_fryer_guyot_subblocked_model(tmp_path: Path):
    ap = UNPACKED / "fryer_guyot/project/Fryer_Guyot_30/Fryer_Guyot_30.aproj"
    if not ap.exists():
        pytest.skip("Optional Mendeley Fryer Guyot sample not downloaded")
    proj = AProj(ap)
    assert proj.schema_version == 3
    assert proj.app_key == "LG10"
    assert scan_unseen(ap)["unseen"] == {}

    bms = proj.block_models()
    assert len(bms) == 1
    bm = bms[0]
    assert bm.n_cells == 3446557
    assert bm.definition["azimuth"] == pytest.approx(90.0)
    assert bm.definition["dip"] == pytest.approx(20.0)
    assert len(bm.column_names) == 39

    filt_col = next(c for c in bm.column_names if c.startswith("filter"))
    econ_vals, econ_valid = bm.read_column(filt_col)
    econ_mask = econ_vals & econ_valid
    assert int(econ_valid.sum()) == 649123
    assert int(econ_mask.sum()) == 77532

    pv = pytest.importorskip("pyvista")
    # Verify exact rotated corner 0 of cell 0 against Block Model_30.csv.txt minimum corner
    m0 = np.zeros(bm.n_cells, dtype=bool)
    m0[0] = True
    ug0 = bm.to_pyvista(columns=[], mask=m0, as_voxels=True)
    assert np.allclose(ug0.points[0], [632224.6218710068, 2279400.0, -1881.843358707318], atol=1e-6)

    geoh5py = pytest.importorskip("geoh5py")
    g5 = bm.to_geoh5(tmp_path / "fryer_econ.geoh5", columns=["Co (%)", "Value (USD/block)"], mask=econ_mask)
    with geoh5py.Workspace(g5, mode="r") as ws:
        assert len(ws.objects) == 1
        assert ws.objects[0].n_vertices == 77532

    # Verify Legends (EditableLegendBlock id_to_key) and 256 angled drillholes
    legs = proj.legends()
    assert "Lithologies" in legs
    assert legs["Lithologies"][2]["name"] == "Crust"
    assert legs["Lithologies"][4]["name"] == "Substrate"
    assert legs["Lithologies"][1]["name"] == "Unknown"
    dh_fg = proj.drillholes_to_pyvista(use_z_on_terrain=True)
    assert dh_fg.n_cells == 512
    assert "co" in dh_fg.cell_data
