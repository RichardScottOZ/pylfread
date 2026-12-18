#!/usr/bin/env python3
"""
examples/render_cloncurry_iocg.py — Off-screen PyVista 3D rendering of the 2016
Cloncurry E1 Group IOCG Deposit (NW Queensland, Australia), extracted clean-room
from Geological Society SP453.4 (LFView-11.0 / Leapfrog Geo 3.0.0, 238 meshes).

Run inside the `leapfrog-re` conda environment:
    conda activate leapfrog-re
    python examples/render_cloncurry_iocg.py
"""

import sys
from pathlib import Path

import pyvista as pv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import lf_probe
import lf_convert

FIG_DIR = REPO_ROOT / "examples" / "figures"
LFVIEW_PATH = REPO_ROOT / "leapfrog_samples/cloncurry_iocg_2016/SP453.4_si_004_Cloncurry_IOCG_LFView11.lfview"


def parse_lfview_colors(lfv: lf_probe.LFViewArchive) -> dict[str, tuple[tuple[float, float, float], float]]:
    """Extract original Leapfrog flat RGB colors and alpha per shape name."""
    styles = {}
    for sh in lfv.root.findall("scene/shape"):
        nm = "".join(sh.find("name").itertext()).strip() if sh.find("name") is not None else ""
        alpha = float(sh.findtext("alpha") or 1.0)
        m = sh.find("mesh")
        col_txt = m.findtext("flat/colour") if m is not None else None
        if col_txt:
            rgb = tuple(float(x) for x in col_txt.split()[:3])
        else:
            rgb = (0.7, 0.7, 0.7)
        styles[nm] = (rgb, alpha)
    return styles


def main() -> None:
    pv.OFF_SCREEN = True
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    lfv = lf_probe.LFViewArchive(LFVIEW_PATH)
    styles = parse_lfview_colors(lfv)
    mb = lf_convert.lfview_to_pyvista(LFVIEW_PATH)

    pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1850, 860))
    pl.set_background("#0b0f17")

    # --- Left Panel: E1 Group IOCG Lithology, Breccias & Fault System ---
    pl.subplot(0, 0)
    pl.set_background("#0b0f17")
    pl.add_text(
        "Cloncurry E1 Group IOCG (2016 LFView-11.0 / Leapfrog Geo 3.0)\n"
        "Hematite Breccia (Red), Marble Lenses (Blue), Diorite (Purple) & Faults",
        font_size=11, color="white", position="upper_edge",
    )

    key_lithos = {
        "E1_Group_GM_no-pit: HBREC": 0.88,
        "E1_Group_GM_no-pit: HBREC - vein1": 0.95,
        "E1_Group_GM_no-pit: N_HBREC_v2": 0.95,
        "E1_Group_GM_no-pit: UBREC": 0.65,
        "E1_Group_GM_no-pit: Marble - Main lens": 0.78,
        "E1_Group_GM_no-pit: E1 East main lens": 0.72,
        "E1_Group_GM_no-pit: Marble faulted": 0.80,
        "E1_Group_GM_no-pit: DIOR": 0.82,
        "E1_Group_GM_no-pit: E1N Shear Zone": 0.55,
        "E1_Group_GM_no-pit: VEIN": 0.90,
        "E1_Group_GM_no-pit: MDOL": 0.60,
    }
    fault_names = {
        "E1_Group_GM_no-pit: Mount Margaret Fault",
        "E1_Group_GM_no-pit: E1 Fault",
        "E1_Group_GM_no-pit: F2", "E1_Group_GM_no-pit: F3",
        "E1_Group_GM_no-pit: F4a", "E1_Group_GM_no-pit: F4b",
        "E1_Group_GM_no-pit: F5", "E1_Group_GM_no-pit: F6", "E1_Group_GM_no-pit: F7",
        "E1_Group_GM_no-pit: FA", "E1_Group_GM_no-pit: FB", "E1_Group_GM_no-pit: FC",
        "E1_Group_GM_no-pit: FD", "E1_Group_GM_no-pit: FE",
    }

    for name in mb.keys():
        mesh = mb[name]
        if mesh is None or mesh.n_points == 0:
            continue
        rgb, _ = styles.get(name, ((0.7, 0.7, 0.7), 1.0))
        if name in key_lithos:
            pl.add_mesh(mesh, color=rgb, opacity=key_lithos[name], smooth_shading=True)
        elif name in fault_names:
            op = 0.42 if "Mount Margaret" in name else 0.25
            pl.add_mesh(mesh, color=rgb, opacity=op, smooth_shading=True)

    pl.camera_position = "iso"
    pl.camera.azimuth = -130
    pl.camera.elevation = 22
    pl.camera.zoom(1.35)
    pl.add_axes(color="white")

    # --- Right Panel: Multi-Element IOCG Grade Shells (Cu, Au, Fe) ---
    pl.subplot(0, 1)
    pl.set_background("#0b0f17")
    pl.add_text(
        "E1 Group IOCG Grade Shells (E1 North, East & South)\n"
        "Cu 0.5% (Blue), Cu 1.0% (Violet), Au 0.23 ppm (Lime), Fe 35% (Gold)",
        font_size=10, color="white", position="upper_edge",
    )

    # Subtle translucent Marble & Mount Margaret Fault context
    if "E1_Group_GM_no-pit: Marble - Main lens" in mb:
        pl.add_mesh(mb["E1_Group_GM_no-pit: Marble - Main lens"], color="#38bdf8", opacity=0.10, smooth_shading=True)
    if "E1_Group_GM_no-pit: Mount Margaret Fault" in mb:
        pl.add_mesh(mb["E1_Group_GM_no-pit: Mount Margaret Fault"], color="#ef4444", opacity=0.10, smooth_shading=True)

    for name in mb.keys():
        mesh = mb[name]
        if mesh is None or mesh.n_points == 0:
            continue
        if name.startswith("Cu_pct") and name.endswith(": 0.5"):
            pl.add_mesh(mesh, color="#38bdf8", opacity=0.45, smooth_shading=True)
        elif name.startswith("Cu_pct") and name.endswith(": 1.0"):
            pl.add_mesh(mesh, color="#a855f7", opacity=0.92, smooth_shading=True)
        elif name.startswith("Au_ppm") and name.endswith(": 0.23"):
            pl.add_mesh(mesh, color="#84cc16", opacity=0.88, smooth_shading=True)
        elif name.startswith("Fe_pct") and name.endswith(": 35.0"):
            pl.add_mesh(mesh, color="#facc15", opacity=0.35, smooth_shading=True)

    pl.camera_position = "iso"
    pl.camera.azimuth = -130
    pl.camera.elevation = 22
    pl.camera.zoom(1.45)
    pl.add_axes(color="white")

    out = FIG_DIR / "cloncurry_iocg_2016_pyvista.png"
    pl.screenshot(str(out))
    pl.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
