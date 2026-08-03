"""Synthetic-ground-truth tests for `rink/plane_synth.py` and the `_umeyama_rigid` convention
`rink/cameras.py` relies on.

Mirrors `tests/test_refine_rink_homography.py`'s idiom: a smooth, known-valid `(K_t, R_t, T_t)`
trajectory plus a known `(v, B)` are built directly, `H_t` is synthesized *exactly* from them via
the pipeline's own forward model (`rink/plane_synth.py`'s `K_t(R_t - T_t v^T)B`), and results are
always compared by projecting a probe grid through both homographies -- never by comparing matrix
entries, since `B`'s overall scale has a benign gauge freedom (see
`test_exact_recovery_with_unperturbed_input`'s docstring) that raw-entry comparison would
incorrectly flag as a mismatch.
"""

from __future__ import annotations

import numpy as np

from rink.cameras import FrameCameras
from rink.plane_synth import DEFAULT_TEMPLATE_SIZE, synthesize_homographies
from rink.refine import build_homography_from_deltas, normalization_matrix
from src.eval.tasks import _umeyama_rigid

NATIVE_SIZE = (640, 360)


def _rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-12:
        return np.eye(3)
    k = axis_angle / theta
    k_cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * k_cross + (1.0 - np.cos(theta)) * (k_cross @ k_cross)


def _synthetic_cameras(num_frames: int, *, zero_translation: bool = False) -> FrameCameras:
    """Smooth `(K_t, R_t, T_t)` trajectory, identity at `t=0` (matches `FrameCameras`'s
    reference-frame contract), all frames valid."""
    t = np.linspace(0.0, 2 * np.pi, num_frames)
    k = np.tile(np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 180.0], [0.0, 0.0, 1.0]]), (num_frames, 1, 1))
    k[:, 0, 0] += 40.0 * np.sin(t)
    k[:, 1, 1] = k[:, 0, 0]

    r_ref_to_cam = np.empty((num_frames, 3, 3), dtype=np.float64)
    t_ref_to_cam = np.zeros((num_frames, 3), dtype=np.float64)
    for i in range(num_frames):
        axis_angle = 0.12 * np.array([np.sin(t[i]), np.cos(t[i]) - 1.0, 0.5 * np.sin(2 * t[i])])
        r_ref_to_cam[i] = _rodrigues(axis_angle)
        if not zero_translation:
            t_ref_to_cam[i] = 0.4 * np.array([np.sin(t[i]), 0.3 * np.cos(t[i]) - 0.3, 0.2 * np.sin(2 * t[i])])

    return FrameCameras(k=k, r_ref_to_cam=r_ref_to_cam, t_ref_to_cam=t_ref_to_cam, valid=np.ones(num_frames, dtype=bool))


def _synthetic_transform_b(template_size: tuple[int, int] = DEFAULT_TEMPLATE_SIZE) -> np.ndarray:
    """A well-conditioned template-px -> ref-camera-ray affine (see `rink/plane_synth.py`'s
    module docstring for the `K_0^{-1} A` collapse this stands in for)."""
    w, h = template_size
    return np.array([[1.0 / w, 0.0, -0.5], [0.0, 1.0 / h, -0.5], [0.0, 0.0, 1.0]])


def _synthesize_ground_truth_homography(cameras: FrameCameras, v_true: np.ndarray, b_true: np.ndarray) -> np.ndarray:
    """`H_t` (native frame px -> template px) implied by `(v_true, b_true)` and `cameras`,
    computed through the exact forward model `rink/plane_synth.py` fits against."""
    num_frames = cameras.k.shape[0]
    h = np.empty((num_frames, 3, 3), dtype=np.float64)
    for t in range(num_frames):
        h_tmpl_to_frame = cameras.k[t] @ (cameras.r_ref_to_cam[t] - np.outer(cameras.t_ref_to_cam[t], v_true)) @ b_true
        h[t] = np.linalg.inv(h_tmpl_to_frame)
    return h


def _query_grid(native_size: tuple[int, int], cols: int = 7, rows: int = 7) -> np.ndarray:
    w, h = native_size
    xs = np.linspace(20, w - 20, cols)
    ys = np.linspace(20, h - 20, rows)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)


def _project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1))
    points_h = np.concatenate([points, ones], axis=1)
    projected_h = (homography @ points_h.T).T
    return projected_h[:, :2] / projected_h[:, 2:3]


def test_synthetic_ground_truth_is_well_conditioned():
    """Sanity check on the test helper itself: the constructed `H_t` trajectory must be finite
    and non-degenerate before it's useful as ground truth for anything below."""
    cameras = _synthetic_cameras(num_frames=15)
    v_true = np.array([0.3, -0.2, 0.15])
    b_true = _synthetic_transform_b()
    h_true = _synthesize_ground_truth_homography(cameras, v_true, b_true)
    assert np.isfinite(h_true).all()
    dets = np.abs(np.linalg.det(h_true))
    assert (dets > 1e-8).all()


def test_exact_recovery_with_unperturbed_input():
    """The core recovery test: with noise-free `homography_input` synthesized exactly from a
    known `(v_true, B_true)`, the fit should reproduce it (as measured by projecting a probe
    grid through both -- not by comparing `(v, B)` directly, since `B`'s overall scale is a
    benign gauge freedom: `rink/plane_synth.py`'s SL(3)-delta parameterization can only reach
    matrices with `det(B) == det(b0)` for its own closed-form-initialized seed `b0`, so the fit
    may land on `c * B_true` for some scalar `c` -- but `K_t(R_t - T_t v^T)(cB)` for a shared `c`
    across all frames is exactly `c` times the true homography, and that global scale cancels
    out in the final homogeneous-divide, so the *resulting* per-frame homography is unaffected).
    """
    num_frames = 20
    cameras = _synthetic_cameras(num_frames)
    v_true = np.array([0.3, -0.2, 0.15])
    b_true = _synthetic_transform_b()
    h_true = _synthesize_ground_truth_homography(cameras, v_true, b_true)

    result = synthesize_homographies(
        homography_input=h_true, cameras=cameras, native_size=NATIVE_SIZE, tau_template_px=1.0, huber_delta_px=1.0,
        n_ransac_iter=30, minimal_subset_size=4, bootstrap_frames=8, max_refit_iters=3, rng=np.random.default_rng(0),
    )
    assert not result.camera_invalid.any()
    assert result.inlier.all(), "an exact, noise-free fit should count every frame as an inlier"

    probe = _query_grid(NATIVE_SIZE)
    for frame in range(num_frames):
        true_tmpl = _project_points(h_true[frame], probe)
        final_tmpl = _project_points(result.homography_final[frame], probe)
        error = float(np.linalg.norm(final_tmpl - true_tmpl, axis=1).max())
        assert error < 0.5, f"frame {frame}: recovered homography off by {error:.3f} template px"


def test_outlier_frames_are_detected_and_replaced():
    """Perturbing two frames' stored homography should (a) make the RANSAC/re-bootstrap gate
    flag exactly those frames as non-inliers, and (b) since this pipeline replaces *every*
    valid-camera frame's homography with the synthesized one regardless of inlier status (the
    'replace all' design -- see `rink/plane_synth.py`'s `PlaneSynthResult.homography_final`
    docstring), the perturbed frames end up close to ground truth in the output even though they
    were never trusted by the fit."""
    num_frames = 24
    cameras = _synthetic_cameras(num_frames)
    v_true = np.array([0.3, -0.2, 0.15])
    b_true = _synthetic_transform_b()
    h_true = _synthesize_ground_truth_homography(cameras, v_true, b_true)

    normalization = normalization_matrix(NATIVE_SIZE)
    normalization_inv = np.linalg.inv(normalization)
    big_delta = np.array([[0.3, -0.2, 0.1, 0.15, 0.1, -0.1, 0.02, -0.02]])
    homography_input = h_true.copy()
    bad_frames = [6, 15]
    for frame in bad_frames:
        homography_input[frame] = build_homography_from_deltas(big_delta, h_true[frame : frame + 1], normalization, normalization_inv)[0]

    result = synthesize_homographies(
        homography_input=homography_input, cameras=cameras, native_size=NATIVE_SIZE, tau_template_px=3.0, huber_delta_px=2.0,
        n_ransac_iter=60, minimal_subset_size=4, bootstrap_frames=8, max_refit_iters=4, rng=np.random.default_rng(1),
    )

    assert not result.inlier[bad_frames].any(), "the perturbed frames should be rejected by the outlier gate"
    good_frames = [f for f in range(num_frames) if f not in bad_frames]
    assert result.inlier[good_frames].all(), "every unperturbed frame should still be trusted"

    probe = _query_grid(NATIVE_SIZE)
    for frame in range(num_frames):
        true_tmpl = _project_points(h_true[frame], probe)
        final_tmpl = _project_points(result.homography_final[frame], probe)
        input_tmpl = _project_points(homography_input[frame], probe)
        final_error = float(np.linalg.norm(final_tmpl - true_tmpl, axis=1).max())
        assert final_error < 2.0, f"frame {frame}: output not close to ground truth ({final_error:.2f} template px)"
        if frame in bad_frames:
            input_error = float(np.linalg.norm(input_tmpl - true_tmpl, axis=1).max())
            assert input_error > 20.0, "perturbation should have actually been large -- test is checking the wrong thing otherwise"


def test_pure_rotation_degeneracy_still_recovers_exactly():
    """With every `T_t = 0`, the plane term `T_t v^T` vanishes identically regardless of `v` --
    the plane is structurally unobservable. The fit must still recover every `H_t` exactly
    (via `B` alone), both with and without `--fix-plane-normal` pinning `v = 0` explicitly."""
    num_frames = 16
    cameras = _synthetic_cameras(num_frames, zero_translation=True)
    assert not cameras.t_ref_to_cam.any()
    v_true = np.array([10.0, -5.0, 3.0])  # arbitrary and irrelevant since T_t == 0 everywhere
    b_true = _synthetic_transform_b()
    h_true = _synthesize_ground_truth_homography(cameras, v_true, b_true)

    probe = _query_grid(NATIVE_SIZE)
    for fix_plane_normal in (False, True):
        result = synthesize_homographies(
            homography_input=h_true, cameras=cameras, native_size=NATIVE_SIZE, tau_template_px=1.0, huber_delta_px=1.0,
            n_ransac_iter=30, minimal_subset_size=4, bootstrap_frames=8, max_refit_iters=3,
            fix_plane_normal=fix_plane_normal, rng=np.random.default_rng(2),
        )
        for frame in range(num_frames):
            true_tmpl = _project_points(h_true[frame], probe)
            final_tmpl = _project_points(result.homography_final[frame], probe)
            error = float(np.linalg.norm(final_tmpl - true_tmpl, axis=1).max())
            assert error < 0.5, f"fix_plane_normal={fix_plane_normal} frame {frame}: off by {error:.3f} template px"


def test_camera_invalid_frames_pass_through_unchanged():
    """A frame with no D4RT camera geometry has no synthesized homography available at all --
    it must be carried through as `homography_input`, not silently dropped or zeroed."""
    num_frames = 12
    cameras = _synthetic_cameras(num_frames)
    cameras.valid[3] = False
    v_true = np.array([0.3, -0.2, 0.15])
    b_true = _synthetic_transform_b()
    h_true = _synthesize_ground_truth_homography(cameras, v_true, b_true)

    result = synthesize_homographies(
        homography_input=h_true, cameras=cameras, native_size=NATIVE_SIZE, n_ransac_iter=20,
        minimal_subset_size=4, bootstrap_frames=6, rng=np.random.default_rng(3),
    )
    assert result.camera_invalid[3]
    assert np.allclose(result.homography_final[3], h_true[3])
    assert np.isnan(result.residual_px[3])
    assert not result.inlier[3]


def test_degenerate_too_few_valid_cameras_returns_full_passthrough():
    """Fewer valid cameras than the minimal RANSAC subset needs is a hard stop, not a fit on
    insufficient evidence -- every frame should pass through unchanged."""
    num_frames = 10
    cameras = _synthetic_cameras(num_frames)
    cameras.valid[:] = False
    cameras.valid[:2] = True
    homography_input = _synthesize_ground_truth_homography(cameras, np.array([0.1, 0.1, 0.1]), _synthetic_transform_b())

    result = synthesize_homographies(homography_input=homography_input, cameras=cameras, native_size=NATIVE_SIZE, minimal_subset_size=3)
    assert np.array_equal(result.camera_invalid, ~cameras.valid)
    assert not result.inlier.any()
    assert np.allclose(result.homography_final, homography_input)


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
