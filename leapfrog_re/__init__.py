"""
leapfrog_re — Clean-room Python reader and open-format converter for Leapfrog binary formats.

Read-only for proprietary Leapfrog formats (.lfview, .aproj, .lfdata, .lfdb, .msh).
Export targets openly specified formats (VTK .vtp/.vtm, PyVista, GeoH5 .geoh5, CSV/OBJ/PLY).
"""

from leapfrog_re.readers import AProj, LFData, LFView, MSH
from leapfrog_re.unseen import scan_unseen

__all__ = ["LFView", "AProj", "LFData", "MSH", "scan_unseen"]
__version__ = "0.2.0"
