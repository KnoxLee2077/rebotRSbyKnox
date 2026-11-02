"""DOFBOT Pro RGB-D perception module.

Pipeline: synchronized RGB+Depth -> red target detection (u, v, region)
-> robust aligned-depth estimate Z -> camera-space point (X, Y, Z).

Units: all depths and 3D points are in **meters** (float32/float64).
Coordinate frame: camera optical frame (origin at the optical center,
+X to the right in the image, +Y downwards, +Z forward).
"""

__version__ = "0.1.0"
