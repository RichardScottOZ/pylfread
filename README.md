# `pylfread` (`openlf`) — Clean-Room Leapfrog Binary Format Reader & Converter

[![CI](https://github.com/RichardScottOZ/pylfread/actions/workflows/ci.yml/badge.svg)](https://github.com/RichardScottOZ/pylfread/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A clean-room Python reader, triage toolkit, and open-format converter (**PyVista**, **VTK**, **GeoH5**) for ARANZ Geo / Seequent Leapfrog binary formats (`.lfview`, `.aproj`, `.lfdata`, `.lfdb`, `.msh`, `.lfsc`, 3D geophysical voxel grids, 2D geophysical grids, and native rotated variable-Z sub-blocked mining models).

> [!IMPORTANT]
> **Clean-Room & Non-Affiliation Notice:** This project has **no affiliation with, and is not endorsed, sponsored, or certified by, ARANZ Geo, Seequent, Bentley Systems, or any of their successors.** All specifications and parsers were derived solely by clean-room byte-level analysis of publicly downloadable datasets and paired open exports (CSV, GOCAD `.ts`, OMF) — no Leapfrog/Seequent software was installed, imported, executed, or disassembled. Reading proprietary formats only; writing proprietary Leapfrog formats is out of scope. See [docs/provenance.md](docs/provenance.md) for the full dataset & validation trail.

## Showcase: Clean-Room Extraction & Verification (Dixie Valley Test Set)

All figures below were generated **without any Leapfrog software** directly from the public DOE OpenEI GDR Dixie Valley bundle ([`examples/render_dixie_showcase.py`](examples/render_dixie_showcase.py)):

![Clean-room 3D extraction of N Dixie and S Dixie .lfview models](examples/figures/dixie_3d_overview.png)

![Clean-room FastRBF Solution3 implicit cross-section vs Leapfrog exported isosurface meshes](examples/figures/dixie_fastrbf_cross_section.png)

![Quantitative validation: .lfview vs .lfdata, .lfdb vs CSV, and FastRBF Solution3 residuals](examples/figures/dixie_validation_summary.png)

### Multi-Era PyVista 3D Showcase (Leapfrog Geo 5.1 `LFView-18.0` & Geo 2021.2 `.aproj`)

Rendered directly in-memory with `lf_convert.lfview_to_pyvista()` and `lf_convert.aproj_to_pyvista()` ([`examples/render_pyvista_showcase.py`](examples/render_pyvista_showcase.py)):

![PyVista 3D renders of GNS Pukekohe LFView-18.0 and Borealis Bellemare Leapfrog Geo .aproj](examples/figures/pyvista_multi_edition_3d.png)

### 2016 Cloncurry E1 Group IOCG Deposit (`LFView-11.0`, *Leapfrog Geo 3.0.0*, 238 Meshes)

Extracted directly from Geological Society SP453.4 with original Leapfrog RGB colors and rendered in PyVista ([`examples/render_cloncurry_iocg.py`](examples/render_cloncurry_iocg.py)):

![PyVista 3D render of 2016 Cloncurry E1 Group IOCG lithology, faults, and Cu-Au-Fe grade shells](examples/figures/cloncurry_iocg_2016_pyvista.png)

### WA GSWA Sandstone 3D Geology (`Leapfrog Geo 2021.1.3`, `.aproj v2`, `pickle_plus_arrays` & 3D Geophysical Voxel Grid)

Decoded directly from `Sandstone_3D.aproj` (`ResultKey2`, pre-Parquet `pickle_plus_arrays` `.lfdata`, and `ExternalGocadGridBlock` `3D_geology` 237,952-voxel VPmg inversion grid — exported cleanly to both PyVista `ImageData` and GeoH5 `BlockModel`) via [`examples/render_sandstone_3d.py`](examples/render_sandstone_3d.py):

![PyVista 3D render of WA GSWA Sandstone 3D crustal shear zones, greenstone belt, and VPmg geophysical inversion voxel grid](examples/figures/sandstone_3d_pyvista.png)

### Fryer Guyot Seamount Ferromanganese Crust — Native Rotated Sub-Blocked Mining Model (`3.45M` Sub-Blocks, `39` Grade & Economic Columns)

Decoded directly from `Fryer_Guyot_30.aproj` (`SubBlockedModelBlock` at `Az 90° / Dip 20°`, `5×5m × variable-Z` sub-blocks, `InlineDataKey` boolean economic filter, rendered as exact 3D rotated `VTK_HEXAHEDRON` blocks in PyVista and cross-validated to `0.0` error against the paired 921 MB `Block Model_30.csv`) via [`examples/render_fryer_guyot.py`](examples/render_fryer_guyot.py):

![PyVista 3D render of Fryer Guyot rotated variable-Z sub-blocked mining model colored by Cobalt grade and economic USD block value](examples/figures/fryer_guyot_blockmodel_pyvista.png)

---

## 1. Format Triage & Version Lineage

Before writing custom parsers, separate already-solved formats from undocumented containers:

| Extension | Status | Notes |
| :--- | :--- | :--- |
| **`.msh`** | **Solved** | Leapfrog Binary Mesh. Already supported in open-source tools (**GemGIS**, **`leapfrogmshreader`**). Uses an ASCII/UTF-8 `[index]...[end]` header declaring arrays (`Location`, `Tri`), followed by raw binary arrays (typically starting at `end_of_[end] + 0x14`). |
| **`.lfview`** | **Decoded** | Verified across **12 years (`LFView-3.0`, `11.0`, `14.0`, `18.0`, `21.0`; 2011–2023; Hydro, Geo & Geothermal)**: 256-byte big-endian header (`81 82 83 84`), zlib data table (raw `float32`/`float64` in v3.0; `float64` `shift` centroids in v11+, `uint8/16/24` triangles, `rgb`, multi-scene slideshows, paged strings, PNGs), and trailing UTF-8 XML manifest. See [FORMATS.md](FORMATS.md). |
| **`.aproj`** (+ `.aproj_data/`) | **Decoded** | SQLite 3 ZODB project store (`v2` & `v3`, `GI11` Geothermal & `LG10` Geo) linked via base32 `ResultKey2`/`ResultKey3` & inline `InlineDataKey` blobs to `.lfdata` (`pickle_plus_parquet`, pre-Parquet `pickle_plus_arrays`, `buffer`, PyTables HDF5/Blosc), `ExternalGocadGridBlock` 3D voxel grids, native rotated variable-Z **`SubBlockedModelBlock`** mining models, and `_tabledb/*.lfdb` SQLite databases. See [FORMATS.md](FORMATS.md). |
| **`.lfsc`** | **Documented (Encrypted)** | Legacy 2012–2015 ARANZ Scene (`%Leapfrog-1.2\x00\x00\x00` 16-byte header + 128-bit block-cipher encrypted payload). Flagged automatically by `lf_probe.py triage`. |
| **`.ara`** | **Target** | Legacy ARANZ Geo mesh/data format (pre-2013). |
| **`.lfm`** / **`.pl3`** | **Target** | Legacy Leapfrog Model File / 3D Point Data format. |
| **`.aproj` (`v1`) / Regular `BlockModelBlock`** | **Target** | Pre-2020 `.aproj` v1 projects and non-sub-blocked regular `BlockModelBlock` layouts (rotated sub-blocked mining models & 3D GOCAD voxel grids are already supported). |

### Release Eras
Leapfrog has roughly **25+ major releases** across four eras, though underlying binary layouts changed far less frequently than version numbers:

1. **Legacy ARANZ Geo (pre-2013):** Leapfrog Mining 1.x–2.x, Hydro, Geothermal (`.ara`, `.pl3`, early `.msh` and project formats).
2. **Semantic Era (2013–2020):** Leapfrog Geo 1.0–6.0, Works 1.x–4.0, Geothermal 2.x–4.0 (major internal shifts around Geo 3.0–4.x: multicore engine, Central integration, EDGE).
3. **Calendar Era (2021–2026):** 2021.1 through 2026.2 (Geo, Works, Energy — ~1–3 releases/year).
4. **Viewer / Exchange:** `.lfview`, `.lfm`, `.msh`, `.ara`.

### Stack Context
Leapfrog historically combines a **C++ geometry engine** with a **Python application layer**. Container triage therefore specifically probes for:
* Standard containers: ZIP (`50 4B 03 04`), SQLite 3 (`53 51 4C 69 74 65`), HDF5 (`89 48 44 46`), raw `zlib` streams (`78 01`, `78 5E`, `78 9C`, `78 DA`).
* Serialization signatures: `[index]` headers, `boost::serialization`, Python `pickle`, `protobuf`, `msgpack`, XML/JSON manifests, and SQLite DDL.

---

## 2. Public Test Datasets

Paired exports (a Leapfrog binary alongside `.csv`, `.dxf`, `.omf`, GOCAD, or Geoscience Analyst files of the same geology) are the fastest way to locate vertex arrays via coordinate hunting.

### Automated (CKAN APIs)
Handled by `fetch_leapfrog_samples.py`:
* **US Data.gov / DOE GDR:** Queries for `Leapfrog`, `lfview`, and `Leapfrog msh` (includes datasets such as *DEEPEN Newberry Volcano* and *EGS Collab*, which pair `.lfview`, `.msh`, `.omf`, and `.dxf` files).
* **WA Open Data:** Queries for `3D geology` and `Leapfrog`.

### Manual Portals (Browser Download)
* **WA DMPE / GSWA DASC (`https://dasc.dmirs.wa.gov.au`):** No public CKAN API. Navigate to *Datasets [GDA1994] → Statewide spatial datasets → 3D geology*.
  * *Recommended starter:* **Sandstone 3D geology** (72.94 MB) — ships native Leapfrog Geo files alongside GOCAD and Geoscience Analyst equivalents.
* **OpenEI GDR — Steptoe Valley, NV (`https://gdr.openei.org/submissions/1568`):** Pairs a 133.4 MB `.lfview` bundle and a 1.13 GB full Leapfrog package with standalone CSVs of exact fault vertices and stratigraphic contact XYZ coordinates.

---

## 3. Reverse-Engineering Heuristics & Gotchas

* **Entropy Profiling (1–4 KB blocks):**
  * **~7.5–8.0 bits/byte (flat high):** Compressed (`zlib`/LZ4/zstd) or encrypted payload. Carve/decompress before hunting coordinates.
  * **~3.5–7.5 bits/byte (mid):** Raw IEEE-754 float arrays or integer index buffers.
  * **< 3.5 bits/byte (low):** ASCII headers, sparse tables, or zero-padded structs.
* **Local-Origin / Centroid Shifts:** Mining software frequently stores a `float64` bounding-box origin or centroid in the header and encodes vertices as `float32` offsets to avoid precision loss on 6- and 7-digit UTM coordinates. If `hunt` / `hunt-dir` misses raw coordinates, hunt for coordinate **deltas** (`x2 - x1`) between two known vertices.
* **`.msh` Payload Offset Caveat:** Classic `.msh` files place a 20-byte (`0x14`) binary sentinel after `[end]` before the raw arrays begin. If parsed vertices look nonsensical, toggle or inspect the bytes immediately following `[end]`.
* **Minimal Witness Files:** If you have access to an old Leapfrog executable, export minimal test cases (a single triangle, two triangles, a 2-sample drillhole) and run `lf_probe.py diff` to isolate header lengths, record counts, and strides.
* **Geometric Invariants:**
  * Every triangle index must fall in `[0, num_vertices - 1]` with `a != b != c`.
  * Parsed vertex bounding boxes must match expected project extents.
  * Drillhole/block-model row counts should match collar/assay/survey totals.

---

## 4. End-to-End CLI Runbook

### Requirements & Installation
* Core reader: Python 3.10+ with `numpy` (`pyarrow`, `tables`/`h5py`, `pyvista`, `geoh5py`, `matplotlib`, `requests` optional depending on format/converter).
* Install as an editable Python package (`pylfread`, importable as `openlf`, plus `lf-probe`, `lf-convert`, `lf-unseen` commands):
  ```bash
  # Recommended isolated Conda environment (PyVista + geoh5py + PyTables + PyArrow)
  conda env create -f environment.yml
  conda activate openlf
  pip install -e ".[dev]" --no-deps
  ```

### Reporting Unseen Formats / Versions (Privacy-Safe)
Have an older `.ara`, `.lfm`, `.pl3`, `.aproj v1`, or mining block-model project? Run the data-free structural scanner and open an **Unseen Format** issue — it never prints coordinates, assay values, hole IDs, project/shape names, or filenames:
```bash
python -m openlf.unseen path/to/file.aproj
# or: lf-unseen path/to/file.lfview
```

### Step 1: Fetch Public Samples
```bash
# Dry run: list candidate Leapfrog files on DOE OpenEI GDR and check remote sizes
python fetch_leapfrog_samples.py

# Download files under 150 MB
python fetch_leapfrog_samples.py --download --max-mb 150

# Include paired .omf / .dxf / .csv exports for coordinate hunting
python fetch_leapfrog_samples.py --include-paired --download --max-mb 150
```

### Step 2: Inspect, Export (VTK / GeoH5 / PyVista / OBJ), & Reproduce Plots
```bash
# Inspect and export a .lfview scene to VTK (.vtp + .vtm), GeoH5 (.geoh5), or .obj/.ply
python lf_probe.py lfview-info "path/to/model.lfview"
python lf_probe.py lfview-export "path/to/model.lfview" --out exported/lfview --format vtp --images
python lf_probe.py lfview-export "path/to/model.lfview" --out exported/model.geoh5 --format geoh5

# Safely inspect and export a .aproj project + .aproj_data/ (.lfdata + _tabledb/*.lfdb)
python lf_probe.py aproj-info "path/to/project.aproj"
python lf_probe.py aproj-export "path/to/project.aproj" --out exported/aproj --format vtp
python lf_probe.py aproj-export "path/to/project.aproj" --out exported/project.geoh5 --format geoh5

# Or call lf_convert.py / lf-convert directly (supports .msh, 2D/3D grids, and --block-model)
python lf_convert.py "path/to/model.lfview" --to geoh5 --out exported/model.geoh5
python lf_convert.py "path/to/project.aproj" --to vtk --out exported/vtk
python lf_convert.py "path/to/project.aproj" --to vtk --out exported/bm.vtu --block-model --voxels --columns "Co (%),Value (USD/block)" --filter-column "filter (...)"
python lf_convert.py "path/to/project.aproj" --to geoh5 --out exported/bm.geoh5 --block-model --columns "Co (%),Value (USD/block)"

# Safely inspect an individual .lfdata blob (Mesh3, FastRBF Solution3, Parquet arrays)
python lf_probe.py lfdata-info "path/to/result.lfdata"

# Reproduce the showcase 3D, FastRBF cross-section, and validation figures
python examples/render_dixie_showcase.py
```

#### Python API (`openlf` / `pylfread` & `lf_convert` — PyVista, VTK, and `geoh5py`)
```python
from openlf import LFView, AProj, LFData

# High-level read-only readers
scene = LFView("N Dixie Viewer.lfview")
mb = scene.to_pyvista()                  # Direct in-memory pyvista.MultiBlock
scene.to_vtk("exported/vtk")             # Zero-dep VTK .vtp + .vtm
scene.to_geoh5("exported/model.geoh5")   # Native Geoscience ANALYST .geoh5

proj = AProj("N Dixie.aproj")
proj.to_geoh5("exported/project.geoh5")        # Surfaces + Drillholes + 2D/3D Grids
dh = proj.drillholes_to_pyvista()              # Minimum-curvature 3D drillholes + assays
legs = proj.legends()                          # Exact Leapfrog unit names & RGB colors

# 2D & 3D regular geophysical grids -> xarray / NetCDF / Zarr / GeoTIFF
for ds in proj.voxel_grids_to_xarray():
    ds.to_netcdf("exported/vpmg_3d.nc")
for g2 in proj.grids_2d():
    g2.to_netcdf(f"exported/{g2.name}.nc")     # or g2.to_zarr(...) / g2.to_geotiff(...)

# Native rotated variable-Z sub-blocked mining block model
bm = AProj("Fryer_Guyot_30.aproj").block_models()[0]
vals, mask = bm.read_column("Co (%)")
ug = bm.to_pyvista(columns=["Co (%)", "Value (USD/block)"], as_voxels=True)  # Exact rotated VTK_HEXAHEDRON
bm.to_geoh5("exported/block_model.geoh5", columns=["Co (%)", "Value (USD/block)"])

# Evaluate a FastRBF Solution3 (.lfdata) directly onto a 3D PyVista ImageData grid
rbf = LFData("N Dixie.aproj_data/d/4aqaaaaaaaaa.lfdata")
grid = rbf.to_pyvista_grid(shape=(40, 40, 25), scalar_name="Temp_C")
grid.contour([20, 40, 60]).plot()
```

See [FORMATS.md](FORMATS.md) for the verified byte-level format specifications and validation benchmarks.

---

## Related Open-Source Geological Format Readers

- [`pymmread`](https://github.com/RichardScottOZ/pymmread) — Clean-room reader for Micromine formats (`.TRIDB`, `.TDB`, `.DHDB`, `.DAT`, `.GRD`)
- [`pysrread`](https://github.com/RichardScottOZ/pysrread) — Clean-room reader for GEOVIA Surpac formats (`.str`, `.dtm`, `.mdl` v3.0 & v4.0)
- [`pygocad`](https://github.com/RichardScottOZ/pygocad) — Pure-Python reader & open-format converter for GOCAD formats (`.ts`, `.vo`, `.sg`, `.vs`, `.pl`)
- [`gmchicot/ryan-tools`](https://github.com/gmchicot/ryan-tools) — Surpac binary `.dtm` / `.str` format notes & tooling
- [`matthew-nimmo/mining-ds-toolkit`](https://github.com/matthew-nimmo/mining-ds-toolkit) — Datamine binary `.dm` converter ([Python conversion fork](https://github.com/RichardScottOZ/mining-ds-toolkit))
- [`ObjectivitySRC/PVGPlugins`](https://github.com/ObjectivitySRC/PVGPlugins) — Legacy C++ Datamine `.dm` reader (`DataMineReader`)
- [`pyvnread`](https://github.com/RichardScottOZ/pyvnread) — Clean-room reader for Maptek Vulcan formats (`.00t`, `.bmf`, `.isis`, `.dgd.isis`, `.arch_d`, `vulZ`)
- [`jcapriot/pygdb`](https://github.com/jcapriot/pygdb) — Clean-room Geosoft `.gdb` / `.grd` reader in Rust & Python ([HTTP-206 remote-scan fork](https://github.com/RichardScottOZ/pygdb))