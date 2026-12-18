# Leapfrog Binary Format Specifications (Clean-Room Findings)

This document records verified clean-room binary specifications derived from public Leapfrog datasets (starting with the DOE OpenEI GDR **BRIDGE Dixie Valley** datasets, created with *Leapfrog Geothermal 2022.1.1*, project format version `3`, `LFView-21.0`, `lfdata-1.0`).

---

## 1. `.lfview` — Leapfrog Viewer Standalone Scene (`LFView-21.0`)

A single self-contained file consisting of three contiguous regions:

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
    * `vector`, `triangle` → 3 values per element
  * **Centroid Shift (`shift`):** Vertex arrays (`class="vector"`, `datatype="float32"`) store `float32` offsets relative to a `float64` centroid specified in the `shift` attribute:
    $$\mathbf{p}_{\text{world}} = \text{float64}(\mathbf{p}_{\text{raw}}) + \mathbf{s}_{\text{shift}}$$
* **`<paged-stringlist-data>`**: Attributes: `id`, `offset`, `length`, `n-strings`, with child `<page-lengths><array idref="..."/></page-lengths>` and `<page-n-strings><array idref="..."/></page-n-strings>`.
  * Stores concatenated individually `zlib`-compressed pages; each decompressed page contains NUL-delimited (`\x00`) UTF-8 strings.
* **`<stringlist-data>`**: Single `zlib`-compressed stream of NUL-delimited UTF-8 strings.
* **`<colourmap-data>`**: `zlib`-compressed `n-elements × 3` `uint8` RGB LUT (e.g. `1024 × 3 = 3072` bytes).
* **`<pixels-data>`**: Uncompressed image payload (e.g. `encoding="png"`, starting directly with `\x89PNG\r\n\x1a\n`).

### 1.4 Cross-Validation Results (N Dixie)
* **Topography mesh** (`249,994` vertices, `497,988` triangles, `uint24` indices) vs `.lfdata` ground truth:
  * Triangles: **100% bit-exact match** (`497,988 / 497,988`).
  * Vertices: max abs error **`0.00048 m`** in X/Y (`float32` quantization over ~10 km radius around `shift`) and **`0.000000 m`** in Z.
* **Well collars** (`63 / 63` wells) vs `TGH_Hunt_Location_NDixie.csv`:
  * Max abs error: **`0.00032 m`**.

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

### 2.3 Object Graph & `ResultKey3` → `.lfdata` Path Formula
* `oid = 0`: `PersistentMapping({'__base__': OID(1)})`
* `oid = 1`: `engine.project.LeapfrogProject` (`label`, `applicationKey`, `_blocks` → `PersistentMapping[block_id → Block]`, `extents`, etc.)
* Each `Block` references an `engine.base.ResultStore` whose `_ResultStore__result_keys` maps logical names (e.g. `'mesh'`, `'interp'`, `'locations'`, `'desurveyor'`) to `common.resultdb.keys.ResultKey3(key=<uint64>, result_hash=<sha256_hex>)`.
* The on-disk path inside `<Project>.aproj_data/` is computed directly from `key` (verified **63 / 63** exact matches with 0 misses):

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
| `0x20` | 32 | `ascii` | Null-padded payload codec: `"pickle_plus_parquet\x00..."` |
| `0x40` | EOF | `bytes` | Python Pickle Protocol 5 stream (`\x80\x05\x95...`) |

### 3.1 Embedded Payload Types
* **Arrays (`common.resultdb._storage._load_array`):** First argument is a raw **Apache Parquet (`PAR1...PAR1`)** byte buffer (`parquet-cpp-arrow`) storing 1D (`value`) or 2D (`'0', '1', '2'`) columns, paired with target `(shape, dtype)`. Small/structured arrays may also use `numpy.core.numeric._frombuffer(raw_bytes, dtype, shape, order)`.
* **3D Meshes (`FastRBF.objects.Mesh3`):** State dict containing:
  * `location`: `float64[N, 3]` world-space vertex coordinates (Parquet)
  * `tri`: `int32[M, 3]` 0-based triangle vertex indices (Parquet)
  * `attr`: `dict[str, FastRBF.objects.Attr3]` per-vertex/face attributes (e.g. `elevation`)
* **Implicit RBF Interpolants (`FastRBF.objects.Solution3`):** State dict containing `centres` (`float64[N, 3]`), `coeffs` (`float64[N + D]`), `polybase` (`float64[3]`), `datamin`, `datamax`, `basicfunc` (e.g. `'biharm'`), `degree` (e.g. `1`), `version` (`'FastRBF V 1.4.2'`).
  * For 3D biharmonic (`basicfunc='biharm'`, `degree=1`), the scalar field evaluates as:
    $$f(\mathbf{x}) = \sum_{i=1}^{N} w_i \|\mathbf{x} - \mathbf{c}_i\|_2 + p_0 + p_1(x - x_0) + p_2(y - y_0) + p_3(z - z_0)$$
    where $w = \text{coeffs}[:N]$, $p = \text{coeffs}[N:]$, and $(x_0, y_0, z_0) = \text{polybase}$.
  * Verified on `N Dixie` `50.0 °C` isosurface vertices: evaluates to **`50.008 – 50.467 °C`** (within `achievedacc = 0.217 °C`).
* **Drillhole Desurveying (`_desurvey.Desurveyor`):** Structured NumPy buffers storing collar segments (`collar_id, is_linear, segment_start, segment_end`), depth knots (`depth, type, index`), circular arc segments (`centre, x_dir, y_dir, radius`), and linear segments (`start_location, direction`).
* **Legends (`common.params.Legend`):** Category ID/name/RGB color maps (`common.params.Lithology`).
* **Saved Scenes (`gaze-state-2.0\x00...`):** Nested Pickle Protocol 5 stream describing saved scene/camera state.
* **Spatial Acceleration Trees (`TriangleTreeBuffer` / `PanelTreeBuffer`):** Raw C++ binary spatial tree cache for fast 2D/3D ray/surface queries (not required to reconstruct geometry, since vertices/triangles live in `Mesh3`).

---

## 4. `.lfdb` — Drillhole & Tabular Data (`_tabledb/<block_id>.lfdb`)

Standard **SQLite 3** database named after the owning `CollarTableBlock` / table block ID (e.g. `27.lfdb`).

* `_t1`: Collar table (`id, holeid, x, y, z, _z_on_terrain, maxdepth, trench`)
* `_t2`: Survey table (`id, holeid, depth, dip, azimuth`)
* `_t3`, `_t4`, ...: Imported interval/depth-point tables (e.g. `id, holeid, depth, temp_c`)
* `_m__tN`: Per-row metadata (`id, import_date, status, collar_id`)
* `_c__tN`: Change-tracking row IDs
* Triggers (`_tN_INSERT_trig`, `_tN_UPDATE_trig`, `_tN_DELETE_trig`) maintain `_m__tN` status bitmasks (e.g. `status | 2048` on update).

**Validation:** All `63 / 63` well collars in `27.lfdb:_t1` match `TGH_Hunt_Location_NDixie.csv` with **`0.0` error (bit-exact)**.

---

## 5. Open Targets (Next Reverse-Engineering Phases)

| Format / Era | Status | Next Steps |
| :--- | :--- | :--- |
| **Legacy `.ara`** | Pending sample | Acquire pre-2013 ARANZ Geo `.ara` mesh/point sample and triage |
| **Legacy `.lfm` / `.pl3`** | Pending sample | Acquire legacy Leapfrog Model / 3D Point Data sample |
| **Older `.lfview` (`< 21.0`)** | Pending sample | Compare older viewer headers (e.g. `LFView-1x.x`) for schema differences |
| **Older `.aproj` (`version < 3`)** | Pending sample | Check pre-Parquet `.lfdata` codecs (likely raw zlib/numpy before `pickle_plus_parquet`) |
| **`.msh` variations** | Known baseline | Validate against GDR 1195 (`Laser_4100L_drift...msh`) and multi-attribute `.msh` files |
