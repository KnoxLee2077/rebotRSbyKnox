"""Runtime wrist payload inertia injection (no URDF modification).

Injects the unmodeled wrist camera + bracket mass onto a pinocchio Model's
link inertia at startup so ``compute_generalized_gravity`` and RNEA
``compute_inverse_dynamics`` include it without touching the upstream-locked
URDF. Kinematics and IK remain unaffected.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import weakref

import numpy as np

PAYLOAD_KEYS = (
    "enabled",
    "mass_kg",
    "com_link6_m",
    "scale",
    "parent_joint",
    "box_m",
)

_DEFAULT_PARENT_JOINT = "joint6"
_DEFAULT_BOX_M = (0.06, 0.05, 0.05)

# Tracks object identity of models that already received a payload so double
# application fails loudly.
_APPLIED_IDS: set[int] = set()


@dataclass(frozen=True)
class PayloadSpec:
    mass_kg: float
    com: np.ndarray
    scale: float
    parent_joint: str
    box_m: tuple[float, float, float]


def _check_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"payload.{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"payload.{name} must be finite, got {val!r}")
    return f


def parse_payload(cfg: Optional[dict[str, Any]]) -> Optional[PayloadSpec]:
    """Validate and parse ``robot.payload``.

    Returns ``None`` when ``cfg`` is ``None`` or ``enabled`` is false/omitted.
    Raises ``ValueError`` if ``enabled`` is true and any required parameter is
    missing, null, wrong type, or out of bounds.
    """
    if not cfg:
        return None
    enabled = cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"payload.enabled must be a bool, got {enabled!r}")
    if not enabled:
        return None

    need = ("mass_kg", "com_link6_m", "scale")
    missing = [k for k in need if cfg.get(k) is None]
    if missing:
        raise ValueError(
            "payload.enabled is true but these values are null/missing: "
            + ", ".join(missing)
        )

    mass = _check_finite_number(cfg["mass_kg"], "mass_kg")
    if not (0.0 < mass <= 1.0):
        raise ValueError(f"payload.mass_kg must be in (0.0, 1.0], got {mass!r}")

    scale = _check_finite_number(cfg["scale"], "scale")
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"payload.scale must be in (0.0, 1.0], got {scale!r}")

    com_raw = cfg["com_link6_m"]
    if isinstance(com_raw, (str, bytes)):
        raise ValueError(f"payload.com_link6_m must be a 3-element sequence, got {com_raw!r}")
    try:
        com_seq = list(com_raw)
    except TypeError as exc:
        raise ValueError(f"payload.com_link6_m must be a 3-element sequence, got {com_raw!r}") from exc
    if len(com_seq) != 3:
        raise ValueError(f"payload.com_link6_m must have length 3, got {len(com_seq)}")
    com = np.empty(3, dtype=np.float64)
    for i, v in enumerate(com_seq):
        fv = _check_finite_number(v, f"com_link6_m[{i}]")
        if abs(fv) > 0.3:
            raise ValueError(
                f"payload.com_link6_m[{i}] must satisfy |x| <= 0.3 m, got {fv!r}"
            )
        com[i] = fv

    pj = cfg.get("parent_joint", _DEFAULT_PARENT_JOINT)
    if pj is None:
        pj = _DEFAULT_PARENT_JOINT
    if not isinstance(pj, str) or not pj.strip():
        raise ValueError(f"payload.parent_joint must be a non-empty string, got {pj!r}")

    box_raw = cfg.get("box_m", _DEFAULT_BOX_M)
    if box_raw is None:
        box_raw = _DEFAULT_BOX_M
    if isinstance(box_raw, (str, bytes)):
        raise ValueError(f"payload.box_m must be a 3-element sequence, got {box_raw!r}")
    try:
        box_seq = list(box_raw)
    except TypeError as exc:
        raise ValueError(f"payload.box_m must be a 3-element sequence, got {box_raw!r}") from exc
    if len(box_seq) != 3:
        raise ValueError(f"payload.box_m must have length 3, got {len(box_seq)}")
    box_vals: list[float] = []
    for i, v in enumerate(box_seq):
        fv = _check_finite_number(v, f"box_m[{i}]")
        if fv <= 0.0:
            raise ValueError(f"payload.box_m[{i}] must be > 0, got {fv!r}")
        box_vals.append(fv)

    return PayloadSpec(
        mass_kg=mass,
        com=com,
        scale=scale,
        parent_joint=pj,
        box_m=(box_vals[0], box_vals[1], box_vals[2]),
    )


def apply_payload(model: Any, spec: Optional[PayloadSpec]) -> dict[str, Any]:
    """Add ``spec`` inertia onto ``model.inertias[parent_joint]`` in place."""
    if spec is None:
        return {"applied": False}

    mid = id(model)
    if mid in _APPLIED_IDS:
        raise RuntimeError(
            f"Payload already applied to model id={mid}; refusing double injection"
        )

    import pinocchio as pin

    jid = int(model.getJointId(spec.parent_joint))
    if jid <= 0 or jid >= int(model.njoints):
        raise ValueError(
            f"Unknown payload.parent_joint {spec.parent_joint!r} (jid={jid}, njoints={model.njoints})"
        )

    m = float(spec.mass_kg * spec.scale)
    a, b, c = spec.box_m
    iner_mat = np.diag([
        (m / 12.0) * (b * b + c * c),
        (m / 12.0) * (a * a + c * c),
        (m / 12.0) * (a * a + b * b),
    ])
    extra = pin.Inertia(m, np.asarray(spec.com, dtype=np.float64), iner_mat)
    model.inertias[jid] = model.inertias[jid] + extra
    _APPLIED_IDS.add(mid)
    try:
        weakref.finalize(model, _APPLIED_IDS.discard, mid)
    except TypeError:
        pass

    return {
        "applied": True,
        "mass_kg": m,
        "com_link6_m": [float(v) for v in spec.com],
        "scale": float(spec.scale),
        "parent_joint": spec.parent_joint,
    }


def payload_gravity_delta_regressor(
    model: Any, data: Any, q_pad: np.ndarray, joint_id: int
) -> np.ndarray:
    """Return ``(model.nv, 4)`` matrix A so ``delta_g = A @ [m, m*px, m*py, m*pz]``."""
    import pinocchio as pin

    pin.computeJointJacobians(model, data, q_pad)
    pin.forwardKinematics(model, data, q_pad)
    J = pin.getJointJacobian(model, data, int(joint_id), pin.LOCAL_WORLD_ALIGNED)
    R = data.oMi[int(joint_id)].rotation
    nv = int(model.nv)
    A = np.zeros((nv, 4), dtype=np.float64)
    A[:, 0] = 9.81 * J[2, :]
    for k in range(3):
        r = R[:, k]
        A[:, 1 + k] = 9.81 * (J[3, :] * r[1] - J[4, :] * r[0])
    return A
