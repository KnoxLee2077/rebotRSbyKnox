"""api — the late-binding seam shared by every bringup split module.

``scripts/rs_bringup.py`` stays the entry module: after re-exporting every
name the package defines it does ``api.G = globals()``. Split modules then
reach former module-level names through ``api.G["name"]`` — the same
call-time global lookup the single-file version had, so patching names on
the entry module (or on the spec-loaded copies the tests build) is honoured
exactly as before.
"""

G: dict = {}
