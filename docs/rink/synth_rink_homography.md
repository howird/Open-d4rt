# `synth_rink_homography.py` — Plane-Fit Homography Synthesis from D4RT Camera Geometry

## Overview

Where `refine_rink_homography.py` (see the companion doc) nudges Wang et al.'s per-frame
homography estimate using D4RT's inter-frame point correspondences, this pipeline instead
**explains the whole clip with one global model**: a rink-plane parameter `v` and a
template-alignment transform `B` (11 parameters total, `plane_synth.py`), combined with D4RT's
own per-frame camera pose `(K_t, R_t, T_t)`, to synthesize each frame's homography directly.

The correspondence refiner can only ever enforce *mutual* consistency between frames — replacing
every `H_t` by `H_t · M` for one fixed matrix `M` leaves every one of its pairwise residuals
exactly unchanged. That is an unfixable 8-DOF-per-clip gauge freedom, so a block of frames that
is smoothly wrong in the same way (e.g. a systematic bias) passes through it looking perfectly
self-consistent. This pipeline's global plane model has no freedom to bend to match a systematic
error the way per-frame homographies do, so it *can* catch that failure mode — at the cost of
being only as good as D4RT's own camera-geometry estimate, whereas the correspondence refiner
never needs cameras at all. The two pipelines are deliberately independent, not a
replace-one-with-the-other choice.

Two run modes, mirroring the refiner:
- `--diagnostic-only`: estimates D4RT camera geometry, prints the baseline/focal-length/residual
  report, and exits without fitting the plane — run first to confirm D4RT's camera geometry is
  usable on this footage (steady focal length, non-degenerate parallax) and to pick
  `--tau-template-px`.
- Full run: also runs bootstrap → RANSAC → refit → re-bootstrap → replacement, and prints the
  before/after validation report.

---

## Stage 1 — Load inputs

**Function:** `load_homography_input` (`rink/homography_io.py`), `_load_aligned_video`
(`synth_rink_homography.py` — deliberately duplicated from, not imported from, the refiner
script, since the two entrypoints are meant to be fully independent)

Identical contract to the refiner's Stage 1: reads `h_output_<game>.npz` and rescales its
stored 640px-canvas homography into native-pixel space.

**Outputs:**
| Name | Shape / dtype |
|---|---|
| `game` | `str` |
| `image_size` | `(W, H)` |
| `frame_nums` | `[T]` int64 |
| `homography` (`homography_input`) | `[T, 3, 3]` float64, native px, frame → template |
| `video_native_rgb` | `[T, H, W, 3]` uint8 |

---

## Stage 2 — Model / config load

Same as the refiner: D4RT model + checkpoint loaded once. Unlike the refiner, this pipeline
reads the model's `xyz_3d` prediction head (not `uv_2d`/`visibility`/`confidence`), since camera
geometry is decoded from 3D point positions rather than 2D tracks.

**Inputs:** `--config`, `--ckpt-path`.
**Output:** `model`, `image_hw_model`.

---

## Stage 3 — Camera geometry estimation

**Function:** `estimate_frame_cameras` (`rink/cameras.py`)

D4RT has no dedicated camera head — every camera parameter here is *decoded* from `xyz_3d`
predictions at two different `t_cam` values for the *same* query points. Queries are built with
`t_src = t_tgt = t` (each target frame's own pixels), not a fixed anchor frame's pixels: sourcing
from the frame's own content means the model only ever has to associate a point *within* the
frame it's visible in, out to the reference camera — this stays reliable across long pans, where
anchoring every query to one fixed frame's pixels would degrade as that content leaves the view.

**Query grid:** a normalized `uv_grid_norm` of `M = --camera-grid-size ** 2` points (default
32×32=1024), shared by every frame.

**Equation — pose decoding.** For frame `t`, the same `M` query points are read out twice: once
in the reference camera's coordinate frame (`p_ref`, `t_cam = ref_frame`) and once in frame `t`'s
own camera frame (`p_own`, `t_cam = t`). Since these are two views of the *same* physical points,
a rigid (rotation + translation, no scale) alignment between them **is** the relative camera
pose:

$$
\text{Umeyama}_{\text{rigid}}(p_{\text{ref}},\, p_{\text{own}}) \;\rightarrow\; (R_t, T_t) \quad \text{such that} \quad p_{\text{own}} \approx R_t\, p_{\text{ref}} + T_t
$$

requires at least `MIN_POSE_POINTS = 16` finite-valued point pairs to be trusted.

**Equation — intrinsics.** From `p_own` and the corresponding normalized query grid,
`_estimate_intrinsics_params_from_predictions` derives focal length and principal point, with a
shared-focal constraint enforced:

$$
K_t = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad f_x = f_y, \qquad (c_x, c_y) = \text{image center}
$$

requires at least `MIN_INTRINSICS_POINTS = 16` well-conditioned points (finite, non-degenerate
`x`/`y` in camera space).

**Two estimation modes** (`--slide-window` / `--no-slide-window`):
- **Sliding-window + Sim(3) stitching** (default): the clip is split into overlapping
  `clip_frames`-length windows; within each window, poses/points are computed relative to the
  window's own local frame 0. Consecutive windows are chained into one global coordinate frame
  by fitting a **similarity transform** (scale + rotation + translation) between the two
  windows' point geometry over their shared overlap frames (`_estimate_overlap_sim3`). Unlike
  similar stitching elsewhere in this codebase, a failed overlap fit does **not** silently fall
  back to an identity transform — the entire window is marked invalid, since a silently
  misplaced camera pose would corrupt every downstream synthesized homography without any
  signal that it happened. Cheap: ~`clip_frames / 2` `encode_video` calls for the whole clip.
- **Anchor-clip** (`--no-slide-window`): every frame's pose is queried directly against
  `--ref-frame-idx` by pinning both into one (possibly non-contiguous) clip via
  `_make_anchor_clip_indices`, regardless of how far apart they are in the sequence. No
  stitching, no scale ambiguity at all — but one `encode_video` call per distinct clip
  (grouped when multiple targets share the same clip selection), more expensive on long clips.

After estimation, translations are converted from the internal camera→reference convention to
the reference→camera convention this pipeline stores everywhere: `cam_from_ref = inv(t_c2ref)`.

**Inputs:** `video_native_rgb: [T,H,W,3]` uint8, `image_hw_model`, `--camera-grid-size`,
`--query-chunk-size`, `--slide-window`/`--no-slide-window`, `--ref-frame-idx`.

**Output:** `FrameCameras`:
| Field | Shape / dtype | Meaning |
|---|---|---|
| `k` | `[T, 3, 3]` float64 | native px intrinsics, `fx=fy`, `cx,cy`=image center |
| `r_ref_to_cam` | `[T, 3, 3]` float64 | identity for `t == ref_frame_idx` |
| `t_ref_to_cam` | `[T, 3]` float64 | arbitrary shared scale; zero for `t == ref_frame_idx` |
| `valid` | `[T]` bool | pose + intrinsics recoverable (and, in sliding-window mode, this frame's window stitched successfully); invalid frames hold identity/zero, not NaN |

`--camera-cache` optionally persists/loads this result to skip re-estimation on repeated runs.

---

## Stage 4 — Diagnostic-only branch (optional)

If `--diagnostic-only` is set, the pipeline prints two reports and exits:
- **Camera report** (`_print_camera_report`): fraction of valid frames; baseline norm
  `‖T_t‖` distribution (median/p10/p90) and the fraction with negligible parallax
  (`< 1e-3`, a signal to consider `--fix-plane-normal`); focal length median/std (should vary
  smoothly with broadcast zoom — a jumpy sequence flags the whole method); a per-frame table.
- **Bootstrap residual histogram** (`_print_bootstrap_residual_histogram`): fits a quick
  bootstrap-only plane (Stage 5's "M4" step, with RANSAC/refit disabled) just to preview the
  residual distribution, used to pick `--tau-template-px` before committing to a full run.

---

## Stage 5 — Plane-fit homography synthesis

**Function:** `synthesize_homographies` (`rink/plane_synth.py`)

The core method. If fewer than `max(minimal_subset_size, MIN_VALID_FRAMES=4)` frames have valid
camera geometry, the function short-circuits to a fully-degenerate, all-passthrough result
rather than fitting garbage.

**Equation — notation (M1–M3, collapsed).** The classical homography-from-plane decomposition
$H = K(R - T n^\top / d)$ is parameterized so that only the *identifiable* combinations of its
redundant terms are fit:

$$
H_t^{\text{synth}} = K_t\,(R_t - T_t v^\top)\,B \qquad \text{(template px} \rightarrow \text{frame-}t\text{ px)}
$$
$$
H_t^{\text{synth}} = \big[K_t\,(R_t - T_t v^\top)\,B\big]^{-1} \qquad \text{(frame-}t\text{ px} \rightarrow \text{template px — direction this repo stores)}
$$

- $v = s\,n/d \in \mathbb{R}^3$: the plane's unit normal $n$, scaled by an unknown sign/magnitude
  $s$ and divided by the plane's distance from the origin $d$. The three quantities $n$, $d$,
  $s$ never appear separately in the equation above — only the combination $s\,n/d$ does — so
  they collapse into one 3-DOF vector $v$ without loss of generality.
- $B \in SL(3)$: collapses a reference-camera intrinsics inverse $K_0^{-1}$ composed with a
  template/world-alignment matrix $A$ into one fitted 3×3 "template-alignment transform" (8 DOF,
  represented the same multiplicative-$SL(3)$-delta way `rink/refine.py` represents its own
  per-frame delta) — again because only the product $K_0^{-1} A$ ever appears, never the two
  factors separately.
- `K_t`, `R_t` (`cameras.r_ref_to_cam[t]`), `T_t` (`cameras.t_ref_to_cam[t]`) come directly from
  Stage 3's `FrameCameras`.

Together, `v` (3 DOF) + `B` (8 DOF) = the **11 global parameters** for the whole clip.

**Closed-form `B` initialization** (the `v = 0` special case): pick the valid frame `t0` with the
largest camera-translation norm `‖T_t‖` (best-conditioned), then solve directly

$$
B_{\text{init}} = (K_{t_0} R_{t_0})^{-1}\, \hat{H}_{t_0}^{-1} \qquad \text{where } \hat{H}_{t_0} = \text{homography\_input}[t_0] \;\; (\text{template} \rightarrow \text{frame } t_0)
$$

i.e. setting `v = 0` in the model equation and inverting for `B` using that one frame's already-
estimated homography.

**Grid** (`--grid-cols`/`--grid-rows`, default 9×9 = 81 points): `_prior_grid_points` builds a
fixed set of native-pixel grid points spanning the **full frame extent, corners included**, so
the perspective terms (`h31`, `h32`) — whose effect is largest far from the image center — are
actually exercised. This same 81-point grid is reused for *every* residual computation below
(RANSAC scoring, the least-squares solves): project it through the candidate synthesized
homography and through the stored `homography_input`, and measure the per-point 2D
template-px displacement — this is `r_t`, the per-frame residual referenced throughout.

**Bootstrap (M4).** `_select_bootstrap_frames` greedily picks up to `--bootstrap-frames`
(default 8) valid frames maximizing baseline `‖T_t‖` (best-conditioned for observing `v`, since
`v` is only observable through `T_t`'s component along it), subject to a minimum temporal gap so
the trust set isn't a cluster of near-duplicate frames (falling back to ignoring the gap if
unclustered candidates run out). The first `_fit_plane` solve runs on this bootstrap set, seeded
from `(v=0, B_init)`.

**RANSAC (steps 5.1–5.5).** `--n-ransac-iter` (default 200) iterations, each:
1. Draw a random minimal sample of `--minimal-subset-size` (default 3) valid frames.
2. Fit `(v_cand, B_cand)` on just that sample, seeded from the *current best* model (not the
   original bootstrap fit), via one `scipy.optimize.least_squares(method="trf", loss="linear")`
   solve of the grid-residual objective (same pseudo-Huber sqrt-transform trick as
   `rink/refine.py`, using `--huber-delta-px`, default 6.0, template px).
3. Score every valid frame's residual `r_t` against `(v_cand, B_cand)`; inlier test
   `r_t < --tau-template-px` (default 12.0, template px).
4. Keep the candidate if it has more inliers than the current best, or an equal count with a
   lower summed Huber-rho score; if kept, it also becomes the new seed for subsequent iterations'
   minimal-sample fits (a deliberate deviation from textbook RANSAC).

**Refit / re-bootstrap (M6 / step 6).** After RANSAC, alternate up to `--max-refit-iters`
(default 5) times: refit `(v, B)` on *all* current inliers, then relabel the inlier set against
the new fit (`r_t < tau_template_px` again) — stopping early if the inlier set stops changing,
if a fit fails, or if too few inliers remain.

**Replacement (steps 7/8, "replace all").** After the refit loop converges,
`homography_final` is set to the freshly synthesized `H_t^synth` (from the final `(v, B)` and
that frame's own `K_t, R_t, T_t`) for **every frame with valid camera geometry**, whether or not
it was labeled an inlier — outlier frames are replaced too, not just corrected. Frames with no
valid camera geometry (or where synthesis itself produced a singular matrix) fall back to
`homography_input` unchanged (`camera_invalid`).

**`--fix-plane-normal`:** pins `v = 0` throughout (an 8-DOF, `B`-only fit), for near-fixed-position
broadcast rigs where D4RT's baseline is too small to observe the plane at all (flagged by Stage
4's negligible-parallax fraction).

**Inputs:**
| Name | Shape / dtype |
|---|---|
| `homography_input` | `[T, 3, 3]` float64 |
| `cameras` (`FrameCameras`) | Stage 3 output |
| `native_size` | `(W, H)` |
| `template_size` | `(600, 260)` (`DEFAULT_TEMPLATE_SIZE`) |
| `--tau-template-px`, `--huber-delta-px`, `--n-ransac-iter`, `--minimal-subset-size`, `--bootstrap-frames`, `--max-refit-iters`, `--fix-plane-normal`, `--grid-cols`/`--grid-rows`, `--max-nfev` | scalars |

**Output:** `PlaneSynthResult`:
| Field | Shape / dtype | Meaning |
|---|---|---|
| `homography_final` | `[T, 3, 3]` float64 | what downstream consumers use — `homography_synth` for every camera-valid frame, `homography_input` for `camera_invalid` frames |
| `homography_synth` | `[T, 3, 3]` float64 | synthesized value even where unused (equals `homography_input` as a placeholder for `camera_invalid` frames — check `camera_invalid`, not this array) |
| `inlier` | `[T]` bool | final RANSAC/re-bootstrap inlier label; does **not** gate `homography_final` — only controls which frames the fit trusts |
| `camera_invalid` | `[T]` bool | `~cameras.valid`, plus any frame where synthesis produced a singular matrix |
| `residual_px` | `[T]` float64 | `r_t` against the final `(v, B)`, template px; NaN for `camera_invalid` frames |
| `plane_v` | `[3]` float64 | the fitted `v = s·n/d` |
| `transform_b` | `[3, 3]` float64 | the fitted `B` |

---

## Stage 6 — Save outputs

`SynthesizedHomography.save` (`rink/homography_io.py`) writes an npz with 14 fields: `game`,
`image_size`, `frame_nums: [T]`, `homography_final: [T,3,3]`, `homography_synth: [T,3,3]`,
`homography_input: [T,3,3]`, `residual_px: [T]`, `inlier: [T]`, `camera_invalid: [T]`,
`plane_v: [3]`, `transform_b: [3,3]`, plus the D4RT-derived camera geometry itself —
`k: [T,3,3]`, `r_ref_to_cam: [T,3,3]`, `t_ref_to_cam: [T,3]` — for downstream reuse.

If `--emit-homography-dataset` is set, `write_homography_dataset_npz` (shared with the refiner
script) additionally writes the drop-in `HomographyDataset`-schema npz (640px estimation space,
`float32`, `seg_pred`/`seg_warped` copied through, ~550 MB).

---

## Stage 7 — Validation report (never seen by the optimizer)

Same primary metrics as the refiner (`rink/metrics.py`): thin-class seg IoU
(`rewarp_seg_to_homography` + `thin_class_iou`, pooled over `THIN_CLASSES`) and corner jitter
(2nd-difference of projected native-frame corners), each reported before (`homography_input`)
vs. after (`homography_final`), plus inlier and camera-invalid frame counts.

If `--correspondence-cache` points to an existing `rink/correspondences.py` `CorrespondenceSet`
cache, an additional independent cross-check is printed: `aggregate_frame_residuals`
(`rink/residuals.py` — the *refiner's* residual chain, `rink/refine_rink_homography.py`'s own
consistency measure) computed against `homography_input` and against `homography_final`. This is
never part of this pipeline's own objective — it exists purely as a method-vs-method sanity
signal, since if the plane-fit synthesis and the correspondence-consistency check agree that the
result improved, that's stronger evidence than either metric alone.
