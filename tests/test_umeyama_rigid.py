"""Pins the `_umeyama_rigid` convention `humanoid_annotations`'s
`homography.video_refiner.d4rt_query.cameras` relies on to derive per-frame camera poses from
D4RT's `xyz_3d` predictions. Stays in Open-d4rt (rather than living alongside the rest of the
plane-synthesis tests in humanoid_annotations) because `_umeyama_rigid` itself is a D4RT-internal
helper (`src/eval/tasks.py`), not part of the portable optimization math.
"""

from __future__ import annotations

import numpy as np

from src.eval.tasks import _umeyama_rigid


def _rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-12:
        return np.eye(3)
    k = axis_angle / theta
    k_cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * k_cross + (1.0 - np.cos(theta)) * (k_cross @ k_cross)


def test_umeyama_rigid_recovers_known_rotation_and_translation():
    """Pins the convention `rink/cameras.py` relies on: `_umeyama_rigid(src, dst)` returns
    `(R, T)` such that `dst ~= R @ src + T` -- if this direction were ever flipped, every
    synthesized camera pose downstream would be silently wrong."""
    rng = np.random.default_rng(4)
    src = rng.normal(size=(50, 3))
    r_true = _rodrigues(np.array([0.4, -0.2, 0.1]))
    t_true = np.array([1.5, -0.7, 2.0])
    dst = (r_true @ src.T).T + t_true

    rigid = _umeyama_rigid(src, dst)
    assert rigid is not None
    r_est, t_est = rigid
    assert np.allclose(r_est, r_true, atol=1e-6)
    assert np.allclose(t_est, t_true, atol=1e-6)
