# Leapfrog Binary Format Specifications (Clean-Room Findings)

This document records verified clean-room binary specifications derived from public Leapfrog datasets spanning **2011–2023** across **Leapfrog Hydro**, **Leapfrog Geo**, and **Leapfrog Geothermal**:
* **Wayback Archive — Christchurch-West Melton (`2011-07-13`)** (`Leapfrog Hydro 1.4.0 build 432`, **`LFView-3.0`**, 8 scenes)
* **Wayback Archive — 2012 Example Scenes & 2015 Sunrise Dam** (**`.lfsc`**, `%Leapfrog-1.2`)
* **Geological Society SP453.4 — Cloncurry E1 Group IOCG (`2016-04-28`)** (`Leapfrog Geo 3.0.0`, **`LFView-11.0`**, 238 meshes)
* **NZJGG Figshare — Taupo Volcanic Zone (`2017-09-13`)** (`Leapfrog Geothermal 3.3.1`, **`LFView-14.0`**)
* **GNS Science NZ — Pukekohe 3D Model (`2022`)** (`Leapfrog Geo 5.1.0`, **`LFView-18.0`**, paired with GOCAD `.ts`)
* **GSWA Western Australia — Sandstone 3D Geology (`2021–2024`)** (`Leapfrog Geo 2021.1.3`, `.aproj` v2, `ResultKey2`, pre-Parquet `pickle_plus_arrays` & `buffer` `.lfdata`, `ExternalGocadGridBlock` 3D VPmg inversion voxel grid)
* **Borealis Canada — Bellemare 3D (`2021–2025`)** (`Leapfrog Geo 2021.2.3`, `.aproj` v3, `lfdata-1.0` + PyTables HDF5 `.lfdata`)
* **Mendeley Data `j9mpp8svbm` — Fryer Guyot Ferromanganese Crust (`2023`)** (`Leapfrog Geo`, `.aproj` v3, native rotated variable-Z `SubBlockedModelBlock` with 3.45M sub-blocks, 39 evaluated/calculated columns, `InlineDataKey`, paired 921 MB ground-truth CSV)
* **DOE OpenEI GDR — BRIDGE Dixie Valley (`2023`)** (`Leapfrog Geothermal 2022.1.1`, `.aproj` v2 & v3, **`LFView-21.0`**, `lfdata-1.0`)

---

## 1. `.lfview` — Leapfrog Viewer Standalone Scene (`LFView-3.0` through `LFView-21.0`)

Verified byte-compatible across **12 years and five major versions (2011–2023)**: `LFView-3.0`, `LFView-11.0`, `LFView-14.0`, `LFView-18.0`, and `LFView-21.0`. Every version shares the exact same three-region layout:

```text
+--------------------------------------------------+ 0x00000000
| 256-byte Fixed Header (magic, version, pointers) |
+--------------------------------------------------+ data_offset (0x00000100)
| Binary Data Table (zlib streams + raw PNGs)      | length = data_length
+--------------------------------------------------+ xml_offset (data_offset + data_length)
| UTF-8 XML Scene Manifest (<lfview>...</lfview>)  | length = xml_length (= EOF)
+--------------------------------------------------+ EOF
```

### 1.1 Fixed 256-Byte Header

All integer fields in both the header and the binary data table are **big-endian** (network byte order).

| Offset | Size | Type | Description |
| :--- | ---: | :--- | :--- |
| `0x00` | 4 | `bytes` | Magic bytes: `81 82 83 84` |
| `0x04` | 20 | `ascii` | Version banner + PNG-style binary guard, e.g. `LFView-21.0     \r\n\x1a\n` |
| `0x18` | 8 | `>Q` | Flags / reserved (`0` in observed files) |
| `0x20` | 8 | `>Q` | `data_offset`: byte offset where the binary data table begins (typically `0x100` = `256`) |
| `0x28` | 8 | `>Q` | `data_length`: byte length of the binary data table |
| `0x30` | 8 | `>Q` | `xml_offset`: byte offset of the UTF-8 XML manifest (`data_offset + data_length`) |
| `0x38` | 8 | `>Q` | `xml_length`: byte length of the XML manifest (`xml_offset + xml_length == file_size`) |
| `0x40` | 192 | `ascii` | Null-padded export status string (`"successful\x00..."`) |

### 1.2 XML Manifest (`<lfview version="21.0">`)

The manifest has three top-level sections:
1. `<head>`: `<meta name="created" .../>` and `<meta name="generator" .../>`.
2. `<data-table compression="zlib">`: Indexes every blob in the binary data table by `id`, `offset` (relative to `data_offset`), and `length`.
3. `<scene>`: Scene name, `<bbox>`, `<thumbnail>`, `<camera>`, `<slicer>`, `<axes>`, `<legend>`, and a list of `<shape>` nodes referencing `<data-table>` entries via `idref="..."`.

### 1.3 `<data-table>` Entry Types

* **`<array-data>`**: Attributes: `id`, `offset`, `length`, `class`, `datatype`, `n-elements`, optional `shift="sx sy sz"`.
  * Compressed with `zlib` (when `<data-table compression="zlib">`).
  * All numeric values are **big-endian** (`>f4`, `>f8`, `>u1`, `>u2`, `>u4`, `>i4`, and custom 3-byte big-endian `uint24`).
  * Observed `(class, components)` mappings:
    * `scalar`, `index`, `texcoord` → 1 value per element (`texcoord` is a 1D colormap lookup coordinate when coloring surfaces by scalar values)
    * `segment` → 2 vertex indices per element
    * `vector`, `triangle`, `rgb` → 3 values per element (`triangle` indices use `uint8`, `uint16`, `uint24`, or `uint32` depending on vertex count; `rgb` uses `uint8` per-vertex color)
  * **Centroid Shift (`shift`):** Vertex arrays (`class="vector"`, `datatype="float32"`) store `float32` offsets relative to a `float64` centroid specified in the `shift` attribute:
    $$\mathbf{p}_{\text{world}} = \text{float64}(\mathbf{p}_{\text{raw}}) + \mathbf{s}_{\text{shift}}$$
* **`<paged-stringlist-data>`**: Attributes: `id`, `offset`, `length`, `n-strings`, with child `<page-lengths><array idref="..."/></page-lengths>` and `<page-n-strings><array idref="..."/></page-n-strings>`.
  * Stores concatenated individually `zlib`-compressed pages; each decompressed page contains NUL-delimited (`\x00`) UTF-8 strings.
* **`<stringlist-data>`**: Single `zlib`-compressed stream of NUL-delimited UTF-8 strings.
* **`<colourmap-data>`**: `zlib`-compressed `n-elements × 3` `uint8` RGB LUT (e.g. `1024 × 3 = 3072` bytes).
* **`<pixels-data>`**: Uncompressed image payload (e.g. `encoding="png"`, starting directly with `\x89PNG\r\n\x1a\n`).

### 1.4 Historical `.lfview` Version Differences (2011–2023)

| Version | Verified Sample (Generator & Date) | Notable Format Differences |
| :--- | :--- | :--- |
| **`LFView-3.0`** | Christchurch-West Melton (*Leapfrog Hydro 1.4.0*, `2011-07-13`) | `<data-table>` omits `compression="zlib"` attribute even though binary entries are `zlib`-compressed; `<array-data class="vector">` has **no `shift` centroid** (stores raw big-endian `float32` or `float64` UTM coords directly); supports multiple `<scene>` slideshow nodes and `<decals>` inside `<mesh>`. |
| **`LFView-11.0`** | Cloncurry E1 IOCG (*Leapfrog Geo 3.0.0*, `2016-04-28`) | Explicit `<data-table compression="zlib">`; introduces `float64` `shift="sx sy sz"` centroid offsets on `float32` vectors; adds `uint8` and `uint24` triangle index buffers. |
| **`LFView-14.0`** | Taupo Volcanic Zone (*Leapfrog Geothermal 3.3.1*, `2017-09-13`) | Adds `<stringlist-data>`, `<image>` / `<slicer-preset>`, and `class="rgb"` `uint8` vertex colors. |
| **`LFView-18.0`** | Pukekohe (*Leapfrog Geo 5.1.0*, `2022`) & NZJGG (*Geo 5.0.3*, `2020`) | Adds `<paged-stringlist-data>` (chunked zlib string pages) and `<colourmap-data>` (`1024 × 3` RGB LUTs). |
| **`LFView-21.0`** | Dixie Valley (*Geothermal 2022.1.1*, `2023`) & Figshare (*Geo 2022.1.0*, `2022`) | Full modern schema with `<selection><detail>` per-vertex numeric attributes (`Elevation`, `Temp_C`, etc.). |

### 1.5 Cross-Validation Results
* **N Dixie Topography (`LFView-21.0`, `249,994` verts, `497,988` tris, `uint24` indices)** vs `.lfdata` ground truth:
  * Triangles: **100% bit-exact match** (`497,988 / 497,988`).
  * Vertices: max abs error **`0.00048 m`** in X/Y (`float32` quantization over ~10 km radius around `shift`) and **`0.000000 m`** in Z.
* **N Dixie Well collars (`63 / 63` wells)** vs `TGH_Hunt_Location_NDixie.csv`:
  * Max abs error: **`0.00032 m`**.
* **GNS Pukekohe Waipapa Group (`LFView-18.0`, Leapfrog Geo 5.1.0, `21,718` tris)** vs paired GOCAD `.ts` volume:
  * Triangles: exact count (`21,718 == 21,718`); bounding-box min error **`0.0002 m` (0.2 mm)**.

---

## 2. `.aproj` — Leapfrog Project Container (Versions 2 & 3)

A `.aproj` file is a **standard SQLite 3 database** implementing a ZODB-style persistent object store, paired with a sibling `<ProjectName>.aproj_data/` directory. Verified identically on both **schema version `2`** (`S Dixie.aproj`, 1,247 objects) and **schema version `3`** (`N Dixie.aproj`, 1,480 objects).

### 2.1 SQLite Schema
```sql
CREATE TABLE version (version integer);                            -- observed: 2, 3
CREATE TABLE data (oid integer primary key, serial integer, data blob);
```

### 2.2 ZODB Blob Layout
Each `data.data` blob contains **two back-to-back Python Pickle Protocol 4 streams** (loaded sequentially with a single unpickler / shared memo):
1. **Class pickle:** The class reference (e.g., `persistent.mapping.PersistentMapping`, `engine.project.LeapfrogProject`, `engine.base.ResultStore`, `engine.numericblocks.NMIsosurfaceBlock`).
2. **State pickle:** The object's `__dict__` state, with cross-object references encoded as Pickle persistent IDs `(oid_8bytes_be, cls)`.

> [!IMPORTANT]
> Always inspect `.aproj` and `.lfdata` pickles using a **safe inert unpickler** (returning placeholder objects without importing or executing external code).

### 2.3 Object Graph & `ResultKey2` / `ResultKey3` → `.lfdata` Path Formula
* `oid = 0`: `PersistentMapping({'__base__': OID(1)})`
* `oid = 1`: `engine.project.LeapfrogProject` (`label`, `applicationKey`, `_blocks` → `PersistentMapping[block_id → Block]`, `extents`, etc.).
  * Observed `applicationKey` product codes: `'GI11'` = **Leapfrog Geothermal**, `'LG10'` = **Leapfrog Geo** (identical binary storage architecture).
* Companion `.aproj_data/metadata.json` (present in Geo 2021.2+) stores CRS metadata (`coordinate_system`: `well_known_id`, `well_known_text`, `local_datum`, `unit`).
* Each `Block` references an `engine.base.ResultStore` whose `_ResultStore__result_keys` maps logical names (e.g. `'mesh'`, `'interp'`, `'locations'`, `'centroids'`, `'values'`, `'filter_array'`, `'values_and_filter'`, `'status'`, `'desurveyor'`) to one of three key types:
  * **`common.resultdb.ResultKey2(key=<uint64>)`** (Geo 2021.1.3, schema `v2`; integer key stored in constructor `args[0]`),
  * **`common.resultdb.keys.ResultKey3(key=<uint64>, result_hash=<sha256_hex>)`** (Geo 2021.2+ / Geothermal 2022.1+; integer key stored in `state['key']`), or
  * **`common.resultdb.keys.InlineDataKey(_InlineDataKey__inline_data=<bytes>, result_hash=<sha256_hex>)`** (small `lfdata-1.0` blobs stored inline directly inside the `.aproj` SQLite ZODB instead of on disk — observed for boolean filters such as `SubBlockedBooleanColumnBlock`).
* Both `ResultKey2` and `ResultKey3` map to the exact same on-disk path inside `<Project>.aproj_data/` (verified across Sandstone 3D `260/260`, Dixie Valley `v2`/`v3`, and Bellemare Geo with 0 misses):

```python
import base64, struct

def result_key_to_relpath(key: int) -> str:
    b32 = base64.b32encode(struct.pack("<Q", key)).decode("ascii").rstrip("=").lower()
    return f"{b32[0]}/{b32[1:]}.lfdata"
```

---

## 3. `.lfdata` — Cached Geometry, Arrays, and RBF Solutions (`lfdata-1.0`)

Each `.lfdata` file stores one serialized calculation result behind a **64-byte fixed header**:

| Offset | Size | Type | Description |
| :--- | ---: | :--- | :--- |
| `0x00` | 8 | `bytes` | Magic bytes: `80 81 82 84 88 90 a0 c0` (`0x80 + 2^k` progression) |
| `0x08` | 24 | `ascii` | Null-padded format version: `"lfdata-1.0\x00..."` |
| `0x20` | 32 | `ascii` | Null-padded payload codec: `"pickle_plus_parquet"`, `"pickle_plus_arrays"`, or `"buffer"` |
| `0x40` | EOF | `bytes` | Payload stream (depends on codec — see below) |

### 3.1 Observed `lfdata-1.0` Codecs
1. **`pickle_plus_parquet`** (*Geo 2021.2+ / Geothermal 2022.1+*): Python Pickle Protocol 5 stream at `0x40`. Large arrays are serialized via `common.resultdb._storage._load_array(parquet_bytes, shape, dtype)` containing raw **Apache Parquet (`PAR1...PAR1`)** buffers (`parquet-cpp-arrow`); small/structured arrays may also use `numpy.core.numeric._frombuffer(raw_bytes, dtype, shape, order)`.
2. **`pickle_plus_arrays`** (*pre-Parquet, verified in Leapfrog Geo 2021.1.3 Sandstone 3D*): Python Pickle Protocol 3 stream at `0x40` referencing external arrays via Pickle persistent IDs `'array_0'`, `'array_1'`, ..., followed immediately by standard NumPy `.npy` (`\x93NUMPY`) streams each aligned to a **16-byte file offset boundary** (`pos = (pos + 15) & ~15`). Used for `FastRBF.objects.Mesh3`, raw `ndarray` grid/voxel buffers, and attribute arrays.
3. **`buffer`** (*verified in Leapfrog Geo 2021.1.3*): Unwrapped raw binary payload starting directly at `0x40` (e.g. uncompressed RGB raster pixel buffers).

### 3.2 Embedded Payload Types
* **3D Meshes (`FastRBF.objects.Mesh3`):** State dict containing:
  * `location`: `float64[N, 3]` world-space vertex coordinates (Parquet or persistent `.npy`)
  * `tri`: `int32[M, 3]` 0-based triangle vertex indices (Parquet or persistent `.npy`)
  * `attr`: `dict[str, FastRBF.objects.Attr3]` per-vertex/face attributes (e.g. `elevation`)
* **3D Geophysical Voxel Grids (`ExternalGocadGridBlock` + `ExternalGocadGridValuesBlock`):**
  * Parent block (`ExternalGocadGridBlock`) stores `centroids` (`float64[N, 3]`) in Fortran order (`X` fastest, then `Y`, then `Z` — matching VTK `ImageData` cell order directly; permute `(nx, ny, nz)` Fortran → `transpose(1, 0, 2)` C-order for GeoH5 `BlockModel`).
  * Child value blocks (`ExternalGocadGridValuesBlock`, linked via `gocadGrid` OID) store packed `values` (`float64[M]`) plus a `filter_array` (`bool[N]`, with `filter_array.sum() == M`) masking active cells vs padding/air (`NaN`). Verified on Sandstone 3D `'3D_geology'` (`52 × 88 × 52 = 237,952` cells, `187,616` active VPmg density/susceptibility voxels).
* **2D Geophysical / Raster Grids (`TwoDGridBlock` + `TwoDGridValuesBlock`):**
  * Parent block (`TwoDGridBlock`) stores `number_of_cells = (nx, ny)` and `registration` (`applibs.image_types.ImageRegistration` with three `ImageMarker` control points: `marker1` = `(0, 0)` NW corner, `marker2` = `(nx, 0)` NE corner, `marker3` = `(0, ny)` SW corner).
  * Child band blocks (`TwoDGridValuesBlock`, linked via `grid` OID) store packed `values` (`float64[M]`) + `filter_mask` (`bool[nx * ny]`) in standard C-order `(ny, nx)` top-to-bottom scanlines (row `0` = North edge; flip `arr[::-1, :]` for South-up VTK `ImageData` and GeoH5 `Grid2D`). Verified on Sandstone 3D TMI magnetics (`660×1106`, `80 m` cells), Bouguer gravity (`131×222`, `400 m` cells, `+0.71` spatial correlation with 3D `VPmg_density`), and K-Th-U radiometrics (3 bands).
* **Native Mining Sub-Blocked Models (`SubBlockedModelBlock` + Child Evaluation/Column Blocks):**
  * Verified on Mendeley Fryer Guyot (`3,446,557` rotated `Az=90°, Dip=20°` variable-Z sub-blocks, `39` evaluated/calculated columns):
  * Parent `SubBlockedModelBlock` stores `_SubBlockedModelBlock__definition` (`BigBlockModelDefinition`, containing `LeapfrogRotation` with `azimuth`, `dip`, `pitch`, and `3×3` world-to-local rotation matrix $R$, plus `parent_block_size`, `size_in_blocks`, `reference`), `_SubBlockedModelBlock__n_subblocks`, and `_SubBlockedModelBlock__variable_z`.
  * Geometry `.lfdata` results on `SubBlockedModelBlock`:
    * `irregular_grid_data_cell_centroids`: `float64[N, 3]` world-space cell centroids (bit-exact vs CSV export).
    * `irregular_grid_data_subblocked_cell_sizes`: `float64[N, 3]` per-cell `(dX, dY, dZ)` in local rotated block coordinates (bit-exact vs CSV export).
    * `irregular_grid_data_subblocked_cell_human_indices`: `uint16[6*N]` `(parent_i, parent_j, parent_k, sub_i, sub_j, sub_k)`.
    * **Exact 3D corner formula:** Because `LeapfrogRotation.matrix` ($R$) stores the local `(X', Y', Z')` unit basis vectors as **rows**, any rotated 3D block corner is $\mathbf{p}_{\text{world}} = \mathbf{c} + (\pm \frac{dX}{2}, \pm \frac{dY}{2}, \pm \frac{dZ}{2}) \cdot R$ (verified to **`0.0` error** against `Block Model_30.csv.txt` minimum corner).
  * Child column blocks (linked to parent `SubBlockedModelBlock` via `subblocked_model` or `_SubBlockedCalculatedColumnBlock__subblock_model`):
    * `SubBlockedCategoryEvaluationBlock`, `SubBlockedNumericEvaluationBlock`, `SubBlockedNumericColumnBlock`: `values_and_filter` = `(values[M], valid_mask[N])`.
    * `SubBlockedNumericSubEvaluationBlock` & `SubBlockedBooleanColumnBlock`: `values` (`ResultKey3` or `InlineDataKey`, length `M`) + `status` (`uint8[N]`, where `status == 0` marks valid cells and `status == 3` marks `OUT`/unassigned).
  * **Cross-Validation (Fryer Guyot vs 921 MB `Block Model_30.csv`):** `0` OUT/NaN mismatches across 600 sampled rows (500 active crust blocks), `0.000e+00` error on `X`, `Y`, `dX`, `dY`, `Value (USD/block)`, `4.55e-13` on `Z`, `5.55e-17` on `dZ`, and exact match to the last printed CSV decimal digit across `Co`, `Cu`, `Ni`, `Mn`, `Density`, `Thickness`, `Rot2X`, and `Abundance`.
* **Implicit RBF Interpolants (`FastRBF.objects.Solution3`):** State dict containing `centres` (`float64[N, 3]`), `coeffs` (`float64[N + D]`), `polybase` (`float64[3]`), `datamin`, `datamax`, `basicfunc` (e.g. `'biharm'`), `degree` (e.g. `1`), `version` (`'FastRBF V 1.4.2'`).
  * For 3D biharmonic (`basicfunc='biharm'`, `degree=1`), the scalar field evaluates as:
    $$f(\mathbf{x}) = \sum_{i=1}^{N} w_i \|\mathbf{x} - \mathbf{c}_i\|_2 + p_0 + p_1(x - x_0) + p_2(y - y_0) + p_3(z - z_0)$$
    where $w = \text{coeffs}[:N]$, $p = \text{coeffs}[N:]$, and $(x_0, y_0, z_0) = \text{polybase}$.
  * Verified on `N Dixie` `50.0 °C` isosurface vertices: evaluates to **`50.008 – 50.467 °C`** (within `achievedacc = 0.217 °C`).
* **Drillhole Desurveying (`_desurvey.Desurveyor`):** Structured NumPy buffers storing collar segments (`collar_id, is_linear, segment_start, segment_end`), depth knots (`depth, type, index`), circular arc segments (`centre, x_dir, y_dir, radius`), and linear segments (`start_location, direction`).
* **Legends (`common.params.Legend`):** Category ID/name/RGB color maps (`common.params.Lithology`).
* **Saved Scenes (`gaze-state-2.0\x00...`):** Nested Pickle stream describing saved scene/camera state.
* **Spatial Acceleration Trees (`TriangleTreeBuffer` / `PanelTreeBuffer`):** Raw C++ binary spatial tree cache for fast 2D/3D ray/surface queries (not required to reconstruct geometry, since vertices/triangles live in `Mesh3`).

### 3.3 Variant 2 — PyTables HDF5 + Blosc `.lfdata` (Observed in Leapfrog Geo 2021.1–2021.2)
Some tabular/polyline attribute blocks (`PolylineAttributesTableBlock`, `IDColumnBlock`, `meta.status`, `meta.valid_rows`) store `.lfdata` files as **raw HDF5 containers** (`89 48 44 46 0d 0a 1a 0a` starting at offset `0x0`, no 64-byte `lfdata-1.0` header) written by **PyTables** (`PYTABLES_FORMAT_VERSION`) with **Blosc-compressed `CARRAY`** datasets in two layouts:
* **Masked numeric columns:** `/data` (column values, e.g. `int64`), `/index` (`uint32`), `/mask` (`bool`).
* **Chunked string columns** (observed in Geo 2021.1.3): `/chunks` (`uint8` concatenated string bytes), `/index` (`uint32`), `/meta` (`(N, 6) uint64`).

Readable directly with `tables.open_file(path, "r")` (or `lf_probe.py lfdata-info`).

---

## 4. `.lfdb` — Drillhole & Tabular Data (`_tabledb/<block_id>.lfdb`)

Standard **SQLite 3** database named after the owning block ID (e.g. `27.lfdb`, `2202.lfdb`), plus an optional `_tabledb/changelog.lfdb` audit database (`user`, `event`, `identity`, `object`, `changelog` tables).

* `_t1`: Collar / point / structural table (e.g. collars: `id, holeid, x, y, z, _z_on_terrain, maxdepth, trench`; structural disks: `id, x, y, z, dip, azimuth, polarity`; polylines: `id, c_index, x, y, z`)
* `_t2`: Survey / segment table (e.g. surveys: `id, holeid, depth, dip, azimuth[, dogleg_severity]`, storing **positive-downward** dips such as `+90.0` for vertical down; polylines: `id, startindex, endindex, fid`)
* `_t3`, `_t4`, ...: Imported interval (`c_from, c_to, litho`) or depth-point (`depth, temp_c`) tables
* `_m__tN`: Per-row metadata (`id, import_date, status, collar_id`)
* `_c__tN`: Change-tracking row IDs
* Triggers (`_tN_INSERT_trig`, `_tN_UPDATE_trig`, `_tN_DELETE_trig`) maintain `_m__tN` status bitmasks (e.g. `status | 2048` on update).

**Validation:** All `63 / 63` N Dixie and `52 / 52` S Dixie well collars match their paired CSVs with **`0.0` error (bit-exact)**.

---

## 5. `.lfsc` — Legacy Encrypted Leapfrog Scene (`%Leapfrog-1.2`, 2012–2015)

Observed in pre-Geo/early-Geo ARANZ standalone scene samples (`2012_examplescenesmall.lfsc` = 841,376 B; `2015_SunriseDam.lfsc` = 194,672 B):

| Offset | Size | Type | Description |
| :--- | ---: | :--- | :--- |
| `0x00` | 16 | `ascii` | Fixed magic banner: `%Leapfrog-1.2\x00\x00\x00` (`25 4c 65 61 70 66 72 6f 67 2d 31 2e 32 00 00 00`) |
| `0x10` | EOF | `bytes` | **128-bit block-cipher encrypted payload** |

**Forensic evidence:**
* Payload length `(file_size - 16)` is an exact multiple of 16 bytes on every sample (`194,656 = 12,166 × 16`; `841,360 = 52,585 × 16`).
* Uniform byte distribution across all 256 byte values (`7.89–7.97 bits/byte` across every 4 KB block), zero repeated 16-byte blocks (chained/IV mode such as CBC, not ECB), and no valid `zlib`/deflate/`gzip`/`bz2`/`lzma` stream at any offset.
* **Clean-room status:** Encrypted container — cannot be decoded without the legacy ARANZ cipher key. Documented here so triage tools (`lf_probe.py`) flag it immediately rather than attempting fruitless decompression carving.

---

## 6. Open Targets (Next Reverse-Engineering Phases)

| Format / Era | Status | Next Steps |
| :--- | :--- | :--- |
| **Legacy `.ara`** | Pending sample | Acquire pre-2013 ARANZ Geo `.ara` mesh/point sample and triage |
| **Legacy `.lfm` / `.pl3`** | Pending sample | Acquire legacy Leapfrog Model / 3D Point Data sample |
| **Older `.aproj` (`version 1`)** | Pending sample | Check pre-2020 `.aproj` v1 schemas (pre-`pickle_plus_arrays` codecs) |
| **Regular Mining Block Models (`BlockModelBlock`)** | Pending sample | Verify non-sub-blocked `BlockModelBlock` layout (rotated variable-Z `SubBlockedModelBlock` & `ExternalGocadGridBlock` are now decoded & cross-validated) |
