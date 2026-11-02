"""Camera backends. Vendor SDKs are imported lazily inside orbbec.py so that
the rest of the project works without pyorbbecsdk installed (offline tests)."""

from dofbot_rgbd.camera.base import CameraBackend, CameraOpenError

__all__ = ["CameraBackend", "CameraOpenError"]
