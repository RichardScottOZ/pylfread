"""Render a 2-panel 3D PyVista showcase of GSWA Sandstone 3D (Yilgarn Craton, WA).

Demonstrates clean-room decoding of Leapfrog Geo 2021.1.3 (.aproj schema v2,
ResultKey2, pre-Parquet lfdata-1.0 'pickle_plus_arrays' codec, and
ExternalGocadGridBlock 3D geophysical inversion voxel grids).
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
    aproj_path = ROOT / "leapfrog_samples" / "_unpacked" / "sandstone_leapfrog" / "Sandstone_3D.aproj"
    out_png = ROOT / "examples" / "figures" / "sandstone_3d_pyvista.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    proj = openlf.AProj(aproj_path)
    mb = proj.to_pyvista()

    pv.global_theme.background = "#0f172a"
    pv.global_theme.font.color = "#f8fafc"
    pl = pv.Plotter(shape=(1, 2), window_size=(1800, 820), off_screen=True, border=False)

    # ---- Left panel: Crustal shear zones, greenstone belts, BIF, dykes & lower crust ----
    pl.subplot(0, 0)
    pl.add_text(
        "GSWA Sandstone 3D (Yilgarn Craton, WA)\nLeapfrog Geo 2021.1.3 (.aproj v2 / pickle_plus_arrays)\nCrustal Shear Zones, Greenstone Belt & Deep Crust",
        position="upper_left",
        font_size=11,
        color="#f8fafc",
    )

    # Palette for key geological volumes & crustal surfaces
    geology_layers = [
        ("MeshBlock: S19_Lower_crust 3D_geology - S19_Lower_crust (input_mesh)", "#475569", 0.55, "Lower Crust / Moho"),
        ("MeshBlock: S18_Yarraquin_Seismic_Province 3D_geology - S18_Yarraquin_Seismic_Province (input_mesh)", "#64748b", 0.45, "Yarraquin Seismic Prov."),
        ("MeshBlock: F1_Youanmi_Shear_Zone_surface - F1_Youanmi_Shear_Zone (input_mesh)", "#ef4444", 0.85, "F1 Youanmi Shear Zone"),
        ("MeshBlock: F2_Edale_Shear_Zone - F2_Edale_Shear_Zone (input_mesh)", "#f97316", 0.80, "F2 Edale Shear Zone"),
        ("MeshBlock: F3_Granite_fault - F3_Granite_fault (input_mesh)", "#fb923c", 0.70, None),
        ("MeshBlock: F4_Granite_fault - F4_Granite_fault (input_mesh)", "#fb923c", 0.70, None),
        ("MeshBlock: F5_Greenstone_fault - F5_Greenstone_fault (input_mesh)", "#facc15", 0.80, "Greenstone Faults"),
        ("MeshBlock: F6_Greenstone_fault - F6_Greenstone_fault (input_mesh)", "#facc15", 0.80, None),
        ("MeshBlock: F7_Greenstone_fault - F7_Greenstone_fault (input_mesh)", "#facc15", 0.80, None),
        ("MeshBlock: V07_Banded_iron_formation - V07_Banded_iron_formation (input_mesh)", "#e11d48", 1.0, "Banded Iron Formation"),
        ("MeshBlock: V06_Mafic_with_BIF - V06_Mafic_with_BIF (input_mesh)", "#22c55e", 0.85, "Mafic / Greenstones"),
        ("MeshBlock: V05_Ultramafic - V05_Ultramafic (input_mesh)", "#a855f7", 0.90, "Ultramafic"),
        ("MeshBlock: V08_Massive_mafic - V08_Massive_mafic (input_mesh)", "#16a34a", 0.75, None),
        ("MeshBlock: V09_Tremolite_schist - V09_Tremolite_schist (input_mesh)", "#14b8a6", 0.75, None),
        ("MeshBlock: V10_Basal_mafic - V10_Basal_mafic (input_mesh)", "#15803d", 0.75, None),
        ("MeshBlock: V11_Unaly_Hill_greenstone - V11_Unaly_Hill_greenstone (input_mesh)", "#4ade80", 0.80, None),
        ("MeshBlock: V12_Gum_Creek_greenstone - V12_Gum_Creek_greenstone (input_mesh)", "#4ade80", 0.80, None),
        ("MeshBlock: V13_Barrambie_Igneous_Complex - V13_Barrambie_Igneous_Complex (input_mesh)", "#38bdf8", 0.90, "Barrambie Igneous Cpx"),
        ("MeshBlock: V14_North_Cook_Well_greenstone - V14_North_Cook_Well_greenstone (input_mesh)", "#4ade80", 0.80, None),
        ("MeshBlock: V01_Proterozoic_dyke - V01_Proterozoic_dyke (input_mesh)", "#f43f5e", 0.95, "Proterozoic Dyke"),
        ("MeshBlock: V02_Bald_Rock_Supersuite - V02_Bald_Rock_Supersuite (input_mesh)", "#ec4899", 0.55, "Bald Rock Granite"),
    ]

    for key, color, opacity, label in geology_layers:
        if key in mb.keys():
            pl.add_mesh(
                mb[key],
                color=color,
                opacity=opacity,
                smooth_shading=True,
                label=label,
            )

    pl.add_legend(bcolor="#1e293b", border=True, size=(0.25, 0.25), loc="lower left")
    pl.show_bounds(
        grid="back",
        location="outer",
        color="#94a3b8",
        font_size=8,
        xtitle="Easting (m)",
        ytitle="Northing (m)",
        ztitle="Elev (m)",
    )
    pl.camera_position = [
        (585000.0, 6765000.0, 48000.0),
        (721000.0, 6907000.0, -16000.0),
        (0.0, 0.0, 1.0),
    ]

    # ---- Right panel: 3D VPmg Geophysical Inversion Voxel Grid + Shear Zones ----
    pl.subplot(0, 1)
    pl.add_text(
        "ExternalGocadGridBlock: '3D_geology' (52x88x52 = 237,952 voxels)\nVPmg Density Contrast (g/cc) Slices + High-Susceptibility Shell\nExportable to PyVista ImageData & GeoH5 BlockModel",
        position="upper_left",
        font_size=11,
        color="#f8fafc",
    )

    vg = mb["VoxelGrid: 3D_geology"]
    # Threshold out NaN air/padding cells and slice orthogonally in density contrast
    valid = vg.threshold(value=(-10.0, 10.0), scalars="VPmg_density")
    sl_x = valid.slice(normal="x", origin=(722000.0, 6907000.0, -15000.0))
    sl_y = valid.slice(normal="y", origin=(722000.0, 6907000.0, -15000.0))
    sl_z = valid.slice(normal="z", origin=(722000.0, 6907000.0, -5000.0))

    for idx_sl, sl in enumerate((sl_x, sl_y, sl_z)):
        pl.add_mesh(
            sl,
            scalars="VPmg_density",
            cmap="RdBu_r",
            clim=(-0.20, 0.16),
            opacity=0.88,
            show_scalar_bar=(idx_sl == 0),
            scalar_bar_args={
                "title": "VPmg Density Contrast (g/cc)\n",
                "color": "#f8fafc",
                "title_font_size": 12,
                "label_font_size": 10,
                "n_labels": 5,
                "position_x": 0.30,
                "position_y": 0.03,
                "width": 0.52,
                "height": 0.055,
            },
        )

    # High-susceptibility greenstone/BIF body (susc >= 0.03 SI)
    high_susc = vg.threshold(value=0.03, scalars="VPmg_susceptibility")
    if high_susc.n_cells > 0:
        pl.add_mesh(
            high_susc,
            color="#facc15",
            opacity=0.75,
            smooth_shading=True,
            label="VPmg Susc. >= 0.03 SI",
        )

    # Overlay major crustal shear zones as translucent surfaces
    for key, col in (
        ("MeshBlock: F1_Youanmi_Shear_Zone_surface - F1_Youanmi_Shear_Zone (input_mesh)", "#ef4444"),
        ("MeshBlock: F2_Edale_Shear_Zone - F2_Edale_Shear_Zone (input_mesh)", "#f97316"),
    ):
        if key in mb.keys():
            pl.add_mesh(mb[key], color=col, opacity=0.35, style="surface")

    pl.add_legend(bcolor="#1e293b", border=True, size=(0.24, 0.07), loc="lower left")
    pl.show_bounds(
        grid="back",
        location="outer",
        color="#94a3b8",
        font_size=8,
        xtitle="Easting (m)",
        ytitle="Northing (m)",
        ztitle="Elev (m)",
    )
    pl.camera_position = [
        (585000.0, 6765000.0, 48000.0),
        (721000.0, 6907000.0, -16000.0),
        (0.0, 0.0, 1.0),
    ]

    pl.screenshot(str(out_png))
    pl.close()
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
