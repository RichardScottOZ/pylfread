"""Render a 2-panel 3D PyVista showcase of the Fryer Guyot Seamount Ferromanganese Crust
Sub-Blocked Economic Mining Model (Leapfrog Geo .aproj schema v3).

Demonstrates clean-room decoding of:
  - SubBlockedModelBlock (3,446,557 rotated 90 deg az / 20 deg dip variable-Z sub-blocks)
  - Evaluated kriged/interpolated grade columns (Co, Cu, Ni, Mn, Thickness, Density)
  - InlineDataKey boolean economic filter & calculated Value (USD/block) columns
  - Exact rotated VTK_HEXAHEDRON 3D block geometry (world = centroid + local_offset @ R)
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pyvista as pv

import openlf


def main() -> None:
    aproj_path = (
        ROOT
        / "leapfrog_samples"
        / "_unpacked"
        / "fryer_guyot"
        / "project"
        / "Fryer_Guyot_30"
        / "Fryer_Guyot_30.aproj"
    )
    out_png = ROOT / "examples" / "figures" / "fryer_guyot_blockmodel_pyvista.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    proj = openlf.AProj(aproj_path)
    bm = proj.block_models()[0]

    # Load seamount bathymetry mesh directly from TerrainBlock 'Topography (10 m)'
    topo_block = [b for b in proj.blocks if b["class"] == "TerrainBlock"][0]
    topo_path = proj.data_dir / topo_block["results"]["mesh"]["relpath"]
    topo = openlf.LFData(topo_path).to_pyvista()

    # Load Cobalt grade (all 649,123 active crust sub-blocks) + inline economic filter (77,532 blocks)
    filt_name = [c for c in bm.column_names if c.startswith("filter")][0]
    econ_vals, econ_valid = bm.read_column(filt_name)
    econ_mask = econ_vals & econ_valid

    active_pts = bm.to_pyvista(columns=["Co (%)", "Thickness (cm)"], active_only=True, as_voxels=False)
    econ_hex = bm.to_pyvista(columns=["Value (USD/block)", "Co (%)"], mask=econ_mask, as_voxels=True)

    # Clip seamount bathymetry cleanly to the block model footprint (+200 m margin)
    b = active_pts.bounds
    pad = 200.0
    topo_clip = topo.clip_box([b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad, b[4] - 500.0, b[5] + 500.0], invert=False)

    # Apply subtle vertical exaggeration (1.5x) for crisp 3D relief
    z_exag = 1.5
    topo_s = topo_clip.scale([1.0, 1.0, z_exag], inplace=False)
    active_s = active_pts.scale([1.0, 1.0, z_exag], inplace=False)
    econ_s = econ_hex.scale([1.0, 1.0, z_exag], inplace=False)

    cx, cy, cz = np.mean(active_s.points, axis=0)

    # Steep oblique camera looking down onto the east-dipping seamount flank
    cam = [
        (cx + 5000.0, cy - 6200.0, cz + 8200.0),
        (cx, cy - 150.0, cz),
        (0.0, 0.0, 1.0),
    ]

    pv.global_theme.background = "#0b1120"
    pv.global_theme.font.color = "#f8fafc"
    pl = pv.Plotter(shape=(1, 2), window_size=(1850, 840), off_screen=True, border=False)

    # ---- Left panel: Full seamount bathymetry + 649,123 active crust sub-blocks colored by Co (%) ----
    pl.subplot(0, 0)
    pl.add_text(
        "Fryer Guyot Seamount — Native Sub-Blocked Model (3,446,557 cells)\n"
        "Az 90 deg / Dip 20 deg, 5x5m x Variable-Z Sub-Blocks (1.5x V.E.)\n"
        "649,123 Active Ferromanganese Crust Blocks Colored by Cobalt Grade",
        position="upper_left",
        font_size=11,
        color="#f8fafc",
    )
    pl.add_mesh(topo_s, color="#475569", opacity=0.60, smooth_shading=True)
    pl.add_mesh(
        active_s,
        scalars="Co (%)",
        cmap="plasma",
        clim=(0.25, 0.85),
        point_size=2.2,
        render_points_as_spheres=False,
        scalar_bar_args={
            "title": "Cobalt Grade — Co (%)\n",
            "color": "#f8fafc",
            "title_font_size": 12,
            "label_font_size": 10,
            "n_labels": 5,
            "position_x": 0.22,
            "position_y": 0.03,
            "width": 0.56,
            "height": 0.055,
        },
    )
    pl.show_bounds(
        grid="back",
        location="outer",
        color="#94a3b8",
        font_size=8,
        xtitle="Easting (m)",
        ytitle="Northing (m)",
        ztitle="1.5x Depth (m)",
    )
    pl.camera_position = cam

    # ---- Right panel: 77,532 Economic Ore Blocks (True 3D Rotated VTK_HEXAHEDRON) ----
    pl.subplot(0, 1)
    pl.add_text(
        "Economic Filter (InlineDataKey Boolean): 77,532 Economic Sub-Blocks\n"
        "Thickness >= 4 cm, 4 < Slope <= 25 deg, Value >= 0 USD\n"
        "Exact 3D Rotated VTK_HEXAHEDRON Blocks Colored by Value (USD/block)",
        position="upper_left",
        font_size=11,
        color="#f8fafc",
    )
    pl.add_mesh(topo_s, color="#334155", opacity=0.75, smooth_shading=True)
    pl.add_mesh(
        econ_s,
        scalars="Value (USD/block)",
        cmap="turbo",
        clim=(0.0, 220.0),
        show_edges=False,
        scalar_bar_args={
            "title": "Economic Block Value (USD/block)\n",
            "color": "#f8fafc",
            "title_font_size": 12,
            "label_font_size": 10,
            "n_labels": 5,
            "position_x": 0.22,
            "position_y": 0.03,
            "width": 0.56,
            "height": 0.055,
        },
    )
    pl.show_bounds(
        grid="back",
        location="outer",
        color="#94a3b8",
        font_size=8,
        xtitle="Easting (m)",
        ytitle="Northing (m)",
        ztitle="1.5x Depth (m)",
    )
    pl.camera_position = cam

    pl.screenshot(str(out_png))
    pl.close()
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
