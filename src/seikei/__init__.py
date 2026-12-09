"""Seikei — local image-to-3D generation with verified export.

Seikei (成形, "molding / forming") turns a single image into a 3D model on
your own machine. Source images and generated models never leave the device.
Every export passes a mesh-health validation (with safe automatic repairs),
is shaped by a destination profile (Blender / Unity / Unreal / 3D print),
and carries a machine-readable provenance record inside the GLB itself.
"""

__version__ = "0.1.0"
__author__ = "Shizuku Tanaka"
