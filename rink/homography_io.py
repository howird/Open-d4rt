"""Read `h_output_*.npz` (Wang et al.'s per-frame homography estimator output, saved by
`humanoid_annotations.homography.dataset.HomographyDataset`) and write this pipeline's
refined-output npz.

Duplicates the small pieces of that package's schema needed here -- see `rink/__init__.py`
for why this doesn't just import `humanoid_annotations`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HOMOGRAPH_ESTIMATION_WIDTH = 640.0
"""Width (px) of the estimation-space canvas every stored `homography` maps out of -- frames
are isotropically resized to this width before the estimator runs. Duplicated from
`humanoid_annotations.homography.core.HOMOGRAPH_ESTIMATION_WIDTH` (see `rink/__init__.py`)."""


def native_to_estimation_space(homography_native: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Inverse of the `dataset.py:65-67` rescale: native-resolution `homography` back to the
    raw `HOMOGRAPH_ESTIMATION_WIDTH`-wide canvas `seg_pred`/`seg_warped` are stored on."""
    scale = HOMOGRAPH_ESTIMATION_WIDTH / image_size[0]
    to_estimation_space = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    return homography_native @ to_estimation_space


@dataclass
class HomographyInput:
    """One game's per-frame homography-estimator output, rescaled into native-resolution
    frame-pixel space (unlike the source file's raw 640px-wide field) since D4RT's
    query/answer pixels are native-resolution and every consumer in this pipeline needs to
    match that."""

    game: str
    image_size: tuple[int, int]
    """(width, height) native resolution, shared by every frame."""
    frame_nums: np.ndarray
    """[T] int64, ascending, not necessarily contiguous."""
    homography: np.ndarray
    """[T, 3, 3] float64, native-resolution frame pixel -> rink-template pixel."""
    seg_pred_path: Path
    """Source npz path, reopened lazily by `load_seg_pred`/`load_seg_warped` -- these arrays
    are ~2.5MB/frame and most of this pipeline never touches them, so they are not eagerly
    loaded into `HomographyInput`."""

    def index_of(self, frame_num: int) -> int:
        idx = int(np.searchsorted(self.frame_nums, frame_num))
        assert idx < len(self.frame_nums) and self.frame_nums[idx] == frame_num, (
            f"No homography entry for frame {frame_num}"
        )
        return idx

    def load_seg_pred(self) -> np.ndarray:
        """[T, h, w, 12] uint8 one-hot segmentation the estimator predicted per frame, on the
        640-wide (not native) canvas -- see `rink/query_points.py` for the class list."""
        with np.load(self.seg_pred_path) as data:
            return data["seg_pred"]

    def load_seg_warped(self) -> np.ndarray:
        """[T, h, w, 12] uint8 one-hot rink template warped into each frame's pixel space by
        the estimator's own (unrefined-pipeline) H -- all-zero, not background, at pixels the
        template didn't cover. Same canvas as `load_seg_pred`, used only for the seg-IoU
        validation metric (`rink/metrics.py`), never as an optimization input."""
        with np.load(self.seg_pred_path) as data:
            return data["seg_warped"]


def load_homography_input(path: Path) -> HomographyInput:
    """Read a `HomographyDataset` npz and rescale `homography` into native pixel space.

    `game` is derived from the filename (`h_output_{game}.npz`) rather than passed in,
    matching how `estimate_homography.py` names these files.
    """
    path = Path(path)
    game = path.stem
    if game.startswith("h_output_"):
        game = game[len("h_output_") :]
    with np.load(path) as data:
        image_size = (int(data["image_size"][0]), int(data["image_size"][1]))
        frame_nums = data["frame_nums"]
        homography_640 = data["homography"].astype(np.float64)

    scale = HOMOGRAPH_ESTIMATION_WIDTH / image_size[0]
    to_estimation_space = np.diag([scale, scale, 1.0])
    homography_native = homography_640 @ to_estimation_space

    return HomographyInput(
        game=game,
        image_size=image_size,
        frame_nums=frame_nums,
        homography=homography_native,
        seg_pred_path=path,
    )


@dataclass
class RefinedHomography:
    """This pipeline's own output: per-frame refined homographies plus the diagnostics that
    justify trusting (or not trusting) each one. Deliberately does not carry the seg arrays
    through by default -- those are ~550MB for a 100-frame game and this file is meant to be
    the cheap, shippable artifact; see `write_homography_dataset_npz` for the drop-in-schema
    variant that does copy them, for downstream code that calls `HomographyDataset.load`."""

    game: str
    image_size: tuple[int, int]
    frame_nums: np.ndarray
    """[T] int64."""
    homography_refined: np.ndarray
    """[T, 3, 3] float64, native-resolution frame pixel -> rink-template pixel."""
    homography_input: np.ndarray
    """[T, 3, 3] float64, the Wang-et-al. estimate this was refined from (native px), kept
    alongside the refined output so callers can measure how far refinement moved things."""
    mean_residual_px: np.ndarray
    """[T] float64, this frame's median-of-medians D4RT residual (frame px) -- see
    `rink/residuals.py:aggregate_frame_residuals`. NaN for frames with no surviving pairs."""
    rejected: np.ndarray
    """[T] bool, this frame failed the Step-4 outlier gate (lambda_t = 0 in refinement)."""
    unrecoverable: np.ndarray
    """[T] bool, this frame was rejected AND unreachable from any accepted frame in the pair
    graph -- `homography_refined` for these frames equals `homography_input`, unchanged."""
    n_correspondences: np.ndarray
    """[T] int64, number of surviving (visible, confident) correspondences involving this
    frame as either source or target, summed over all pairs."""
    per_frame_confidence: np.ndarray
    """[T] float64 in [0, 1], derived from `n_correspondences` and graph-distance to the
    nearest accepted anchor -- see `rink/refine.py`. Low for sparsely-connected or
    far-from-anchor frames even if not outright rejected."""

    def save(self, path: Path) -> None:
        np.savez(
            path,
            game=self.game,
            image_size=np.array(self.image_size),
            frame_nums=self.frame_nums,
            homography_refined=self.homography_refined,
            homography_input=self.homography_input,
            mean_residual_px=self.mean_residual_px,
            rejected=self.rejected,
            unrecoverable=self.unrecoverable,
            n_correspondences=self.n_correspondences,
            per_frame_confidence=self.per_frame_confidence,
        )

    @classmethod
    def load(cls, path: Path) -> "RefinedHomography":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                game=str(data["game"]),
                image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
                frame_nums=data["frame_nums"],
                homography_refined=data["homography_refined"],
                homography_input=data["homography_input"],
                mean_residual_px=data["mean_residual_px"],
                rejected=data["rejected"],
                unrecoverable=data["unrecoverable"],
                n_correspondences=data["n_correspondences"],
                per_frame_confidence=data["per_frame_confidence"],
            )


def write_homography_dataset_npz(
    *, homography_native: np.ndarray, image_size: tuple[int, int], frame_nums: np.ndarray, source_npz_path: Path, output_path: Path
) -> None:
    """Write a drop-in `HomographyDataset`-schema npz (`homography_native` rescaled back to the
    640px estimation space to match that schema's convention) for downstream code that calls
    `HomographyDataset.load`. Copies `seg_pred`/`seg_warped` through unchanged from
    `source_npz_path` -- this is the expensive, ~550MB variant; most callers want
    `RefinedHomography.save`/`SynthesizedHomography.save` instead. Shared by both this
    pipeline's outputs (`refine_rink_homography.py`, `synth_rink_homography.py`) since both
    ultimately produce one `[T,3,3]` native-px homography array plus the frame bookkeeping.
    """
    homography_640 = native_to_estimation_space(homography_native, image_size)

    with np.load(source_npz_path) as data:
        seg_pred = data["seg_pred"]
        seg_warped = data["seg_warped"]
        homography_unrefined = data["homography_unrefined"]

    np.savez(
        output_path,
        image_size=np.array(image_size),
        frame_nums=frame_nums,
        homography=homography_640.astype(np.float32),
        homography_unrefined=homography_unrefined,
        seg_pred=seg_pred,
        seg_warped=seg_warped,
    )


@dataclass
class SynthesizedHomography:
    """`rink/plane_synth.py`'s output: a global rink-plane model fit from D4RT camera geometry,
    used to synthesize every frame's homography directly (rather than nudging Wang et al.'s
    estimate, as `RefinedHomography` does) -- see `rink/plane_synth.py`'s module docstring for
    why this is a separate pipeline."""

    game: str
    image_size: tuple[int, int]
    frame_nums: np.ndarray
    """[T] int64."""
    homography_final: np.ndarray
    """[T, 3, 3] float64, native px frame -> template px -- what downstream consumers use."""
    homography_synth: np.ndarray
    """[T, 3, 3] float64, the synthesized value even where `camera_invalid` (placeholder there
    -- see `PlaneSynthResult.homography_synth`)."""
    homography_input: np.ndarray
    """[T, 3, 3] float64, the Wang-et-al. estimate this was synthesized from (native px)."""
    residual_px: np.ndarray
    """[T] float64, template px, `r_t` against the final plane fit. NaN for `camera_invalid`."""
    inlier: np.ndarray
    """[T] bool, final RANSAC/re-bootstrap inlier label -- does not gate `homography_final`."""
    camera_invalid: np.ndarray
    """[T] bool, no D4RT camera geometry (or a degenerate synthesis) was available for this
    frame; `homography_final` equals `homography_input` for these."""
    plane_v: np.ndarray
    """[3] float64, `s*n/d` -- see `rink/plane_synth.py`."""
    transform_b: np.ndarray
    """[3, 3] float64, the fitted template-plane-to-reference-camera-plane transform."""
    k: np.ndarray
    """[T, 3, 3] float64, native px, D4RT-derived intrinsics (`rink/cameras.py`)."""
    r_ref_to_cam: np.ndarray
    """[T, 3, 3] float64, D4RT-derived extrinsics rotation."""
    t_ref_to_cam: np.ndarray
    """[T, 3] float64, D4RT-derived extrinsics translation, arbitrary shared scale."""

    def save(self, path: Path) -> None:
        np.savez(
            path,
            game=self.game,
            image_size=np.array(self.image_size),
            frame_nums=self.frame_nums,
            homography_final=self.homography_final,
            homography_synth=self.homography_synth,
            homography_input=self.homography_input,
            residual_px=self.residual_px,
            inlier=self.inlier,
            camera_invalid=self.camera_invalid,
            plane_v=self.plane_v,
            transform_b=self.transform_b,
            k=self.k,
            r_ref_to_cam=self.r_ref_to_cam,
            t_ref_to_cam=self.t_ref_to_cam,
        )

    @classmethod
    def load(cls, path: Path) -> "SynthesizedHomography":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                game=str(data["game"]),
                image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
                frame_nums=data["frame_nums"],
                homography_final=data["homography_final"],
                homography_synth=data["homography_synth"],
                homography_input=data["homography_input"],
                residual_px=data["residual_px"],
                inlier=data["inlier"],
                camera_invalid=data["camera_invalid"],
                plane_v=data["plane_v"],
                transform_b=data["transform_b"],
                k=data["k"],
                r_ref_to_cam=data["r_ref_to_cam"],
                t_ref_to_cam=data["t_ref_to_cam"],
            )
