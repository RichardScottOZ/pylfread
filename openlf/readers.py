"""High-level read-only Python classes wrapping lf_probe and lf_convert."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import lf_convert
import lf_probe


class LFView:
    """Read-only reader for Leapfrog Viewer (.lfview) files (verified LFView-3.0 through 21.0)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._archive = lf_probe.LFViewArchive(self.path)

    @property
    def banner(self) -> str:
        return self._archive.banner

    @property
    def version(self) -> str:
        return self._archive.version

    @property
    def status(self) -> str:
        return self._archive.status

    @property
    def metadata(self) -> dict[str, str]:
        return {
            m.attrib.get("name", ""): m.attrib.get("content", "")
            for m in self._archive.root.findall("head/meta")
        }

    @property
    def generator(self) -> str:
        return self.metadata.get("generator", "")

    @property
    def created(self) -> str:
        return self.metadata.get("created", "")

    @property
    def scenes(self) -> list[str]:
        return [sc.findtext("name") or f"Scene {i}" for i, sc in enumerate(self._archive.root.findall("scene"))]

    @property
    def shape_names(self) -> list[str]:
        return [item["name"] for item in lf_convert._iter_lfview_items(self._archive)]

    def to_pyvista(self, scene_index: int | None = None):
        """Convert scene geometry directly into an in-memory pyvista.MultiBlock."""
        pv = lf_convert._require_pyvista()
        mb = pv.MultiBlock()
        for item in lf_convert._iter_lfview_items(self._archive, scene_index=scene_index):
            name = item["name"]
            if item["kind"] == "mesh":
                mb[name] = lf_convert._make_pv_mesh(pv, item["verts"], item["faces"], item["point_data"])
            elif item["kind"] == "points":
                mb[name] = lf_convert._make_pv_points(pv, item["verts"], item["point_data"])
            elif item["kind"] == "lines":
                mb[name] = lf_convert._make_pv_lines(pv, item["verts"], item["segments"])
        return mb

    def to_vtk(self, out_dir: str | Path, include_images: bool = False) -> Path:
        return lf_convert.lfview_to_vtk(self.path, out_dir, include_images=include_images)

    def to_geoh5(self, out_geoh5: str | Path) -> Path:
        return lf_convert.lfview_to_geoh5(self.path, out_geoh5)

    def report_unseen(self) -> dict[str, Any]:
        from openlf.unseen import scan_unseen
        return scan_unseen(self.path)


class AProj:
    """Read-only reader for Leapfrog Project (.aproj + .aproj_data/) containers (schema v2 & v3)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        (
            self.schema_version,
            self.label,
            self.app_key,
            self.data_dir,
            self.n_objects,
            self._blocks,
        ) = lf_probe._inspect_aproj_blocks(self.path)

    @property
    def blocks(self) -> list[dict[str, Any]]:
        return [
            {
                "id": bid,
                "class": cls_name,
                "label": blabel,
                "results": {rk: {"key": kv, "relpath": rel, "exists": ok} for rk, kv, rel, ok in lf_entries},
            }
            for bid, cls_name, blabel, lf_entries in self._blocks
        ]

    def drillholes(self) -> list[dict[str, Any]]:
        return lf_convert._read_aproj_drillholes(self.path)

    def drillholes_to_pyvista(self, use_z_on_terrain: bool = False):
        return lf_convert.drillholes_to_pyvista(self.path, use_z_on_terrain=use_z_on_terrain)

    def drillholes_to_vtk(self, out_vtp: str | Path, use_z_on_terrain: bool = False) -> Path:
        return lf_convert.drillholes_to_vtk(self.path, out_vtp, use_z_on_terrain=use_z_on_terrain)

    def legends(self) -> dict[str, dict[int, dict[str, Any]]]:
        return lf_convert._read_aproj_legends(self.path)

    def voxel_grids(self) -> list[dict[str, Any]]:
        return lf_convert._read_aproj_voxel_grids(self.path)

    def voxel_grids_to_xarray(self):
        return [lf_convert.voxel_grid_to_xarray(g) for g in self.voxel_grids() if g.get("regular") is not None]

    def grids_2d(self) -> list[lf_convert.Grid2DData]:
        return lf_convert._read_aproj_2d_grids(self.path)

    def block_models(self) -> list[lf_convert.SubBlockedModelData]:
        return lf_convert._read_aproj_subblocked_models(self.path)

    def to_pyvista(self):
        return lf_convert.aproj_to_pyvista(self.path)

    def to_vtk(self, out_dir: str | Path) -> Path:
        return lf_convert.aproj_to_vtk(self.path, out_dir)

    def to_geoh5(self, out_geoh5: str | Path, invert_dip: bool = True) -> Path:
        return lf_convert.aproj_to_geoh5(self.path, out_geoh5, invert_dip=invert_dip)

    def report_unseen(self) -> dict[str, Any]:
        from openlf.unseen import scan_unseen
        return scan_unseen(self.path)


class LFData:
    """Read-only reader for Leapfrog .lfdata blobs (lfdata-1.0 pickle_plus_parquet & PyTables HDF5)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        head = self.path.read_bytes()[:8]
        if head == b"\x89HDF\r\n\x1a\n":
            self.format_kind = "hdf5-pytables"
            self.version = "hdf5"
            self.codec = "pytables_blosc_carray"
            self.root_type = "HDF5"
            self._obj = None
        else:
            self.format_kind = "lfdata-1.0"
            self.version, self.codec, self._obj = lf_probe._load_lfdata_file(self.path)
            self.root_type = (
                f"{self._obj._module}.{self._obj._name}"
                if isinstance(self._obj, lf_probe._InertObj)
                else type(self._obj).__name__
            )

    def read_hdf5(self) -> dict[str, np.ndarray]:
        if self.format_kind != "hdf5-pytables":
            raise ValueError(f"{self.path.name} is {self.format_kind}, not hdf5-pytables")
        import tables
        out = {}
        with tables.open_file(self.path, "r") as h5:
            for node in h5.walk_nodes("/", "Array"):
                out[node._v_pathname.lstrip("/")] = node.read()
        return out

    def to_pyvista(self):
        return lf_convert.lfdata_to_pyvista(self.path)

    def eval_fastrbf(self, query_points, batch_size: int = 1024) -> np.ndarray:
        return lf_probe.eval_fastrbf_solution3(self.path, query_points, batch_size=batch_size)

    def to_pyvista_grid(
        self,
        shape: tuple[int, int, int] = (30, 30, 20),
        bounds: tuple[float, float, float, float, float, float] | None = None,
        scalar_name: str = "FastRBF",
    ):
        return lf_convert.fastrbf_to_pyvista_grid(self.path, shape=shape, bounds=bounds, scalar_name=scalar_name)

    def to_xarray_grid(
        self,
        shape: tuple[int, int, int] = (30, 30, 20),
        bounds: tuple[float, float, float, float, float, float] | None = None,
        scalar_name: str = "FastRBF",
    ):
        return lf_convert.fastrbf_to_xarray(self.path, shape=shape, bounds=bounds, scalar_name=scalar_name)

    def report_unseen(self) -> dict[str, Any]:
        from openlf.unseen import scan_unseen
        return scan_unseen(self.path)


class MSH:
    """Read-only reader for standard Leapfrog binary .msh meshes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.vertices, self.triangles = lf_convert._parse_msh_arrays(self.path)

    def to_pyvista(self):
        return lf_convert.msh_to_pyvista(self.path)

    def to_vtk(self, out_vtp: str | Path) -> Path:
        return lf_convert.msh_to_vtk(self.path, out_vtp)

    def to_geoh5(self, out_geoh5: str | Path) -> Path:
        return lf_convert.msh_to_geoh5(self.path, out_geoh5)
