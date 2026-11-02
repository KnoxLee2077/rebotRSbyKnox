"""Camera backend abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod

from dofbot_rgbd.models import CameraIntrinsics, RgbdFrame


class CameraOpenError(Exception):
    """Fatal backend problem (no device, SDK missing, profile unsupported...)."""


class CameraBackend(ABC):
    """Common interface for live and replay backends.

    Implementations must be usable as context managers and must release the
    device (or close files) in close(). get_frame() returns None on timeout
    and raises CameraOpenError only for fatal problems.
    """

    name: str = "abstract"

    def __enter__(self) -> CameraBackend:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @abstractmethod
    def open(self) -> None:
        """Acquire the device / open the recording. Raises CameraOpenError."""

    @abstractmethod
    def close(self) -> None:
        """Release everything. Must be safe to call multiple times."""

    @abstractmethod
    def get_frame(self) -> RgbdFrame | None:
        """Next frame or None on timeout / end of recording."""

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsics | None:
        """Intrinsics of the aligned-to-color geometry (or None if unavailable)."""

    @abstractmethod
    def probe_info(self) -> dict:
        """Structured device / recording info for the `probe` command."""
