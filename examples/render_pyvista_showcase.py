#!/usr/bin/env python3
"""
examples/render_pyvista_showcase.py — Off-screen PyVista 3D rendering showcase
for multi-era, multi-edition Leapfrog datasets:
  1. GNS Pukekohe 3D Geological Model (LFView-18.0, Leapfrog Geo 5.1.0)
  2. Borealis Bellemare 3D Geological Model (.aproj + .lfdata, Leapfrog Geo 2021.2.3)

Run inside the `leapfrog-re` conda environment:
    conda activate leapfrog-re
    python examples/render_pyvista_showcase.py
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import lf_convert

FIG_DIR = REPO_ROOT / "examples" / "figures"
UNPACK_DIR = REPO_ROOT / "leapfrog_samples" / "_unpacked"


def render_pukekohe_and_bellemare() -> None:
    pv.OFF_SCREEN = True
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    puk_path = UNPACK_DIR / "gns_pukekohe_lfview/LF_ViewerFiles/NZL_GNS_GM12a_3D_Viewer_File.lfview"
    bel_path = UNPACK_DIR / "borealis_bellemare/Bellemare3D_model_LeapFrog_Geo.aproj"

    mb_puk = lf_convert.lfview_to_pyvista(puk_path)
    mb_bel = lf_convert.aproj_to_pyvista(bel_path)

    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1800, 820))
    pl.set_background("#0d1117")

    # --- Left subplot: GNS Pukekohe (LFView-18.0, Leapfrog Geo 5.1.0) ---
    pl.subplot(0, 0)
    pl.set_background("#0d1117")
    pl.add_text(
        "GNS Pukekohe 3D Model (LFView-18.0 / Leapfrog Geo 5.1)\n"
        "8 Stratigraphic Volumes + 10 Fault Planes + 3,083 Boreholes",
        font_size=11, color="white", position="upper_edge",
    )

    unit_palette = [
        "#38bdf8", "#f59e0b", "#ef4444", "#22c55e",
        "#a855f7", "#ec4899", "#14b8a6", "#eab308",
    ]
    u_idx = 0
    for name in mb_puk.keys():
        mesh = mb_puk[name]
        if mesh is None or mesh.n_points == 0:
            continue
        # Apply vertical exaggeration (6x) so regional 60 km x 2 km stratigraphy pops clearly
        m = mesh.copy()
        m.points[:, 2] *= 6.0
        if "Fault Plane" in name:
            pl.add_mesh(m, color="#f43f5e", opacity=0.85, smooth_shading=True)
        elif name == "Topography":
            pl.add_mesh(m, color="#94a3b8", opacity=0.22, smooth_shading=True)
        elif name == "Topo250":
            continue
        elif "borehole" in name.lower():
            pl.add_mesh(m, color="#e2e8f0", line_width=0.6, opacity=0.45)
        elif name == "collar":
            continue
        elif "Road" in name or "Coastline" in name:
            if "Coastline" in name:
                pl.add_mesh(m, color="#67e8f9", line_width=1.5)
        elif "Pukekohe_Model:" in name:
            pl.add_mesh(m, color=unit_palette[u_idx % len(unit_palette)], opacity=0.88, smooth_shading=True)
            u_idx += 1

    pl.camera_position = "iso"
    pl.camera.azimuth = -35
    pl.camera.elevation = 18
    pl.camera.zoom(1.25)
    pl.add_axes(color="white")

    # --- Right subplot: Borealis Bellemare (.aproj + .lfdata, Leapfrog Geo 2021.2.3) ---
    pl.subplot(0, 1)
    pl.set_background("#0d1117")
    pl.add_text(
        "Bellemare 3D Model (.aproj + .lfdata / Leapfrog Geo 2021.2)\n"
        "7 Quaternary Lithology Volumes + LiDAR Topography (6x Z)",
        font_size=11, color="white", position="upper_edge",
    )

    bel_palette = [
        "#facc15", "#38bdf8", "#fb923c", "#a78bfa",
        "#34d399", "#f472b6", "#60a5fa",
    ]
    b_idx = 0
    for name in mb_bel.keys():
        mesh = mb_bel[name]
        if mesh is None or mesh.n_points == 0:
            continue
        m = mesh.copy()
        m.points[:, 2] *= 6.0
        if name.startswith("LithologyVolumeBlock:"):
            pl.add_mesh(m, color=bel_palette[b_idx % len(bel_palette)], opacity=0.92, smooth_shading=True)
            b_idx += 1
        elif name.startswith("TerrainBlock:"):
            pl.add_mesh(m, color="#cbd5e1", opacity=0.20, smooth_shading=True)

    pl.camera_position = "iso"
    pl.camera.azimuth = -55
    pl.camera.elevation = 28
    pl.camera.zoom(0.95)
    pl.add_axes(color="white")

    out = FIG_DIR / "pyvista_multi_edition_3d.png"
    pl.screenshot(str(out))
    pl.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    render_pukekohe_and_bellemare()
