# `refine_rink_homography.py` — Correspondence-Based Joint Homography Refinement

## Overview

Wang et al.'s rink-homography estimator (`h_output_<game>.npz`) produces a per-frame
image→rink-template homography with **zero temporal coupling** — every frame is estimated
independently, so a noisy frame has no neighbor to correct it. This pipeline instead uses
D4RT's inter-frame point tracking as an *independent consistency check*: two frames'
homographies should agree about where a shared rink point lands, and where they disagree, one
or both are probably noisy (`rink/__init__.py`).

Concretely, the pipeline (1) builds D4RT point correspondences between many pairs of frames,
(2) turns per-frame disagreement into a residual and an outlier gate, (3) seeds any rejected
frame from a trusted neighbor via a direct RANSAC solve, and (4) jointly refines every frame's
homography by a small multiplicative perturbation against a combined data + prior objective.

This method has one structural blind spot, called out explicitly in the code: it only ever
enforces *mutual* consistency between frames. Replacing every `H_t` by `H_t · M` for one fixed
matrix `M` leaves every pairwise residual in this pipeline exactly unchanged — an unfixable
8-DOF-per-clip gauge freedom. A block of frames that is smoothly wrong in the same way (e.g. a
systematic camera-geometry bias) can pass through this pipeline unrefined. `synth_rink_homography.py`
(see the companion doc) is a separate pipeline built to catch exactly that failure mode, at the
cost of depending on D4RT's own camera-geometry estimate.

Two run modes:
- `--diagnostic-only`: builds correspondences against the *input* homographies and prints the
  Phase-0 report (residual-vs-temporal-distance curve, residual histogram, per-frame table)
  without refining anything — used to pick `--max-temporal-distance` and sanity-check that
  D4RT's residual tracks the input's known-bad frames.
- Full run: also runs the outlier gate, seeding, joint refinement, and the before/after
  validation report.

---

## Stage 1 — Load inputs

**Function:** `load_homography_input` (`rink/homography_io.py`), `_load_aligned_video`
(`refine_rink_homography.py`)

**Inputs:**
| Name | Shape / dtype | Source |
|---|---|---|
| `--homography-npz` | `h_output_<game>.npz` file | CLI arg |
| `--frames-dir` | directory of native-resolution frame images | CLI arg |

**Outputs:**
| Name | Shape / dtype | Description |
|---|---|---|
| `game` | `str` | parsed from the `h_output_{game}.npz` filename |
| `image_size` | `(W, H)` tuple of int | native frame resolution, shared by every frame |
| `frame_nums` | `[T]` int64 | ascending, not necessarily contiguous |
| `homography` | `[T, 3, 3]` float64 | native-px **frame → template-px**, rescaled from the npz's stored 640px-wide "estimation space" |
| `video_native_rgb` | `[T, H, W, 3]` uint8 | loaded from `--frames-dir`, asserted 1:1 aligned (by frame number and resolution) to `frame_nums`/`image_size` |

Wang et al.'s estimator runs on frames isotropically resized to a fixed
`HOMOGRAPH_ESTIMATION_WIDTH = 640` px canvas ("estimation space"). Everything in this pipeline
instead operates in **native** pixel resolution, since D4RT's own query/answer coordinates are
native-resolution; `load_homography_input` performs the one-time rescale
(`homography_native = homography_640 @ diag(scale, scale, 1)`, `scale = 640 / image_size[0]`),
and `native_to_estimation_space` is the exact inverse, used later only for the validation report
(Stage 11), which must compare against the estimator's own 640px-canvas `seg_pred`/`seg_warped`.

`HomographyInput` also carries `seg_pred_path` (lazy — `load_seg_pred()`/`load_seg_warped()`
each return `[T, h, w, 12]` uint8 one-hot arrays, ~2.5 MB/frame, only loaded when the
validation report needs them).

---

## Stage 2 — Model / config load

D4RT (config + checkpoint) is loaded once and reused for every model query in the rest of the
pipeline. No equation here — this is the shared 3D-tracking backbone whose prediction heads
(`xyz_3d, uv_2d, visibility, displacement, normal, confidence`) later stages read from. Only
`uv_2d`, `visibility`, and `confidence` are consumed by this pipeline (contrast with
`synth_rink_homography.py`, which reads `xyz_3d`).

**Inputs:** `--config` (D4RT model YAML), `--ckpt-path`.
**Output:** `model` (eval mode, on `--device`), `image_hw_model` (from `model.input.image_size`).

---

## Stage 3 — Query-point selection

**Function:** `select_query_points` (`rink/query_points.py`), mode set by `--query-selection`

Chooses, per frame, the pixel locations D4RT will be asked to track into other frames.

**Inputs (mode-dependent):**
| Mode | Extra inputs | Shape |
|---|---|---|
| `seg-thin` (default) | `seg_pred` | `[T, h, w, 12]` uint8 one-hot, 640px canvas |
| `seg-uniform` | `seg_pred` | `[T, h, w, 12]` uint8 one-hot |
| `plane-ransac` | `model`, `video_model_rgb` | `video_model_rgb: [T, Hm, Wm, 3]` uint8, model-resolution |

**Output (all modes):** `points_by_frame: {frame_idx: [N, 2] float64}` native-px `(u, v)`, `N`
variable per frame (can be fewer than `--points-per-frame`, or zero).

**Mode details:**
- `seg-thin`: restricts points to non-background rink classes, weighted `_THIN_FRACTION = 0.75`
  toward the "thin marking" classes `THIN_CLASSES = (4, 5, 6, 8, 9, 10, 11)` (blue lines,
  face-off circles/spots, neutral-zone spots, goal creases, center line, center face-off
  circle) and 0.25 toward other non-background ("region") classes. Rationale: plain ice is
  textureless, so points sampled there let D4RT slide along the plane and return
  confident-but-wrong matches; thin markings are where correspondence is actually geometrically
  constrained.
- `seg-uniform`: identical seg-based restriction to non-background classes, but with no
  preference among them (`thin_fraction = 0`).
- `plane-ransac`: segmentation-free fallback/cross-check. Builds a dense uniform native-px grid
  (`_build_uv_grid`, ≤2048 points), queries D4RT's 3D point cloud for the whole clip
  (`_infer_point_cloud_ref0`), fits one dominant 3D plane across all frames' valid points via a
  hand-rolled minimal-sample RANSAC (`_ransac_plane`: 3-point sample → plane normal via cross
  product → plane equation $n \cdot x + d = 0$ → inlier count by point-to-plane distance,
  refined by SVD on the final inlier set), then keeps each frame's own inliers (capped at
  `--points-per-frame`).

---

## Stage 4 — Correspondence building

**Function:** `build_correspondences` (`rink/correspondences.py`)

Queries D4RT for where each selected point moves to in other frames, producing one flat
`CorrespondenceSet` from two edge types:

- **Short-range** (dense): every `(src, tgt)` pair with `0 < |i-j| <= k` inside a contiguous,
  overlapping sliding clip-window (`k` = `--max-temporal-distance`), assigned to whichever
  overlapping window's center is nearest the pair's own midpoint
  (`assign_pairs_to_windows`) so both frames sit as far as possible from a window edge. One
  `encode_video` call per window, shared across all its pairs.
- **Long-range / anchor** (sparse loop-closure): `(anchor_frame, frame)` pairs, both directions,
  every `--anchor-stride` frames (`plan_anchor_pairs`), each pinned into its own
  non-contiguous clip via `_make_anchor_clip_indices` (one `encode_video` call per pair — more
  expensive, hence sparse). This exists because an earlier version of this pipeline used only
  short-range windows, on the reasoning that "every `H_t` is an independent absolute estimate,
  so there's nothing to accumulate" — that turned out to be **wrong empirically**: the joint
  *optimization* can still let a slow bias drift and accumulate across the whole clip if only
  local consistency is enforced, since nothing then anchors the sequence as a whole. A bias
  that changes too slowly to disagree with any nearby frame can still disagree enormously with
  a frame far away in time; only the long-range edges can see that.

Per query, D4RT returns `uv_2d` (predicted position in the target frame, normalized),
`visibility` (logit), `confidence` (logit) for each queried point.

**Inputs:**
| Name | Shape / dtype |
|---|---|
| `video_native_rgb` | `[T, H, W, 3]` uint8 |
| `points_by_frame` | `{frame_idx: [N, 2] float64}` (Stage 3 output) |
| `--max-temporal-distance` (k), `--anchor-stride`, `--anchor-frame-idx` | scalars |

**Output:** `CorrespondenceSet`, one row per `(src_frame, tgt_frame, query_point)`:
| Field | Shape / dtype | Meaning |
|---|---|---|
| `src_frame_idx`, `tgt_frame_idx` | `[R]` int64 | positional frame indices |
| `src_uv` | `[R, 2]` float64 | native px, query point in its source frame |
| `tgt_uv_d4rt` | `[R, 2]` float64 | native px, D4RT's predicted position in the target frame |
| `visibility` | `[R]` bool | `sigmoid(visibility_logit) > 0.5` |
| `confidence` | `[R]` float64 | `sigmoid(confidence_logit)`, in `[0, 1]` |

`R` = total correspondence rows across every window and anchor pair.

---

## Stage 5 — Filtering

`CorrespondenceSet.filtered(min_confidence)` keeps only rows where
`visibility & (confidence >= --min-confidence)`. `confidence` is a relative ranking signal, not
a calibrated probability — there is no fixed threshold for it anywhere in the base repo, so
`--min-confidence` (default 0.5) is this pipeline's own choice.

**Input → Output:** `CorrespondenceSet` (`[R]` rows) → `CorrespondenceSet` (`[R'] <= [R]` rows).

---

## Stage 6 — Residual aggregation and outlier gate

**Functions:** `compute_residual_vectors`, `aggregate_frame_residuals`, `outlier_gate`
(`rink/residuals.py`)

**Equation — residual chain.** For a query point `(u, v)` selected in source frame `i`, map it
to the rink template via `H_i` (frame-px → template-px), then map that template point back into
target frame `j` via `H_j^{-1}` (template-px → frame-px):

$$
r_{ij}(u, v) \;=\; H_j^{-1}\big(H_i(u, v)\big) \;-\; (u, v)_{D4RT,\,j} \qquad \text{[native px, in the TARGET frame]}
$$

Note the inversion direction: `H_j^{-1} H_i`, **not** `H_j H_i^{-1}` — `H` is defined
frame-pixel → template-pixel, so going template → frame-`j` needs the inverse of `H_j` (the
*target*), not the source. If `H_i` and `H_j` were both perfect this lands exactly on D4RT's own
tracked position of that point in frame `j`; the gap between them is the consistency signal.
`compute_residual_vectors` returns this as a signed `[R, 2]` array (needed by the LM cost
function in Stage 9); `compute_residuals` is its Euclidean norm, `[R]`.

**Equation — per-frame aggregation.** `aggregate_frame_residuals` pools rows where frame `i` is
either the source or the target (both directions carry the same evidence about whether `H_i`
agrees with its neighbors):

$$
\bar{r}_i \;=\; \operatorname{median}_j\Big(\operatorname{median}_{(u,v)}\; r_{ij}(u, v)\Big)
$$

i.e. a **median of per-neighbor medians**, not a mean (despite the field name
`mean_residual_px`) — this bounds the influence any single neighbor frame's point count can
have on frame `i`'s score. NaN where frame `i` has no surviving correspondences at all.

**Inputs:** `homography` (`[T,3,3]`, the *input* homography for this stage), `CorrespondenceSet`
(Stage 5 output), `num_frames`.
**Outputs:** `mean_residual_px: [T]` float64 (NaN-able), `n_correspondences: [T]` int64.

**Equation — outlier gate.** `outlier_gate` marks a frame rejected if it has too few surviving
correspondences to trust `r_bar_i`, or if its residual exceeds a MAD-based threshold floored at
a flat minimum:

$$
\text{rejected}_i =
\begin{cases}
\text{True} & \text{if } n_i < \text{min\_correspondences} \text{ (or } \bar{r}_i \text{ is NaN)} \\[4pt]
\bar{r}_i > \max\big(\text{median} + \text{mad\_scale}\cdot 1.4826\cdot \text{MAD},\;\; \text{median} + \text{min\_residual\_floor\_px}\big) & \text{otherwise}
\end{cases}
$$

where `median`/`MAD` are computed over frames that pass the correspondence-count check
(`1.4826` makes MAD a consistent estimator of `sigma` under normality). The `max(...)` floor
(`--min-residual-floor-px`, default 3.0) keeps a clip with tightly clustered residuals from
being forced to reject frames on noise alone.

**Inputs:** `mean_residual_px`, `n_correspondences`, `--outlier-mad-scale` (default 3.0),
`--min-correspondences` (default 20), `--min-residual-floor-px` (default 3.0).
**Output:** `rejected: [T]` bool — `True` = rejected (gets `lambda_t = 0` in Stage 9, i.e.
stripped of its prior anchor, but not otherwise treated specially until Stage 8).

---

## Stage 7 — Diagnostic-only branch (optional)

If `--diagnostic-only` is set, the pipeline stops here and prints:
- `residual_vs_temporal_distance`: `{|i-j|: median residual px}` — the degradation curve used
  to pick `--max-temporal-distance`.
- `residual_histogram`: `(counts, bin_edges)` of the per-correspondence residual distribution —
  bimodal implies a clean outlier gate exists; unimodal suggests Stage 8's hard gate should be
  de-emphasized in favor of the robust loss alone.
- Per-frame table of `r_bar_i`, `n_correspondences_i`, `rejected_i`, and corner jitter.

No refinement is run in this mode.

---

## Stage 8 — Seeding rejected frames

**Function:** `seed_rejected_frames` (`rink/refine.py`)

Gives every rejected-but-reachable frame a usable starting homography before the joint
optimization runs, without any camera-pose decomposition — D4RT gives point correspondences
directly to an accepted anchor, so this solves frame-pixel → template-pixel outright.

1. **Pair graph** (`build_pair_graph`): `adjacency[a][b] = n_correspondences` (pooled over both
   query directions) for every frame pair with at least `--min-edge-correspondences` (default
   10) surviving rows between them.
2. **Multi-source BFS** (`bfs_seed_order`) from every accepted (non-rejected) frame
   simultaneously over that graph, producing a seed order (nearest-anchor-first), a `parent`
   pointer per rejected frame, and a list of frames unreachable from any accepted frame.
3. **Direct solve** (`direct_solve_seed`), for each rejected-but-reachable frame in BFS order:
   map every shared point to template space via the (already-resolved) parent's homography
   `h_anchor`, pool correspondence rows from both query directions, then solve
   `cv2.findHomography(frame_px, template_xy, cv2.RANSAC, ransac_seed_thresh_px)` — this is the
   RANSAC step in `refine.py` (distinct from, and unrelated to, the RANSAC in
   `synth_rink_homography.py`'s plane fit). `--ransac-seed-thresh-px` (default 8.0) is OpenCV's
   RANSAC reprojection threshold in pixels. Returns `None` on too few points or a degenerate
   solve.

**Definitions:**
- **rejected** = Stage 6's `outlier_gate` output (unchanged).
- **unrecoverable** = rejected **and** (unreachable via BFS from any accepted frame, **or**
  reachable but `direct_solve_seed` itself failed). Unrecoverable frames keep their original
  input homography unchanged, are excluded from Stage 9's data term entirely, get zero prior
  weight, and zero final confidence — their own correspondences aren't trustworthy evidence
  about their neighbors either.

**Inputs:** `homography_input: [T,3,3]`, `CorrespondenceSet`, `rejected: [T]` bool,
`--min-edge-correspondences`, `--ransac-seed-thresh-px`.
**Output:** `homography_seeded: [T,3,3]` float64 (accepted frames pass through unchanged;
rejected-but-recoverable frames get the direct-solve result; unrecoverable frames pass through
unchanged too), `unrecoverable: [T]` bool.

---

## Stage 9 — Joint refinement

**Function:** `refine_homographies` (`rink/refine.py`)

The core optimization: every non-unrecoverable frame's homography is perturbed jointly against
a combined data + prior objective.

**Equation — parameterization.** Each optimizable frame `t` gets an 8-dimensional delta vector
`delta_t`, applied multiplicatively on `SL(3)` (image-domain-normalized):

$$
H_t(\delta) \;=\; H_{\text{seed},t}\; N^{-1} \exp\!\Big(\textstyle\sum_k \delta_k G_k\Big)\, N
$$

`G_k` are the 8 standard `sl(3)` generators used for homography tracking (2 translation, 2
shear, 2 scale/aspect, 2 perspective — e.g. Benhimane & Malis, ESM tracking, 2004). `delta = 0`
reproduces `H_seed_t` exactly (no `h33 = 1` degeneracy to fight). `N` is a fixed native-px →
`[-1, 1]` normalization (not classical Hartley normalization, since there's no single point set
here — the whole image extent is what's being normalized), which keeps all 8 generators'
effect on comparable scales: a plain Frobenius penalty on raw matrix entries would be dominated
by the translation entries (`h13`/`h23` ~1e2–1e3 on this data) and effectively ignore the
perspective entries (`h31`/`h32` ~1e-4), which are what actually control far-field rink error.

**Equation — data term.** The residual chain from Stage 6, evaluated at the candidate
`H_t(delta)` and Huber-robustified per component (dx, dy separately) via a pseudo-Huber
sqrt-transform:

$$
r' =
\begin{cases}
r & |r| \le \delta_{\text{huber}} \\
\operatorname{sign}(r)\sqrt{2\,\delta_{\text{huber}}\,|r| - \delta_{\text{huber}}^2} & |r| > \delta_{\text{huber}}
\end{cases}
$$

chosen so that ordinary least squares on $r'$ reproduces a Huber-robustified fit on $r$ — needed because this pipeline's
full residual vector mixes data-term rows (should be robustified) and prior rows (should stay a
plain quadratic penalty), which scipy's single `loss=` parameter can't express directly.
`--huber-delta-px` (default 3.0) should be set from the measured D4RT correspondence noise
(Stage 7's histogram).

**Equation — prior term.** Over a fixed grid of `prior_grid` (default 3×3=9) native-px points
`p_k` spanning the full frame extent (corners included, so the perspective terms are actually
exercised):

$$
\text{prior}_{t,k} \;=\; \sqrt{\lambda_t}\,\Big(H_t(\delta_t)\,p_k \;-\; \hat{H}_t\,p_k\Big) \qquad \text{[template px]}
$$

for every frame `t` with `lambda_t > 0`, where `H_hat_t` is `homography_input` (the *original*
Wang-et-al. estimate, not the seeded value) — so the prior pulls each frame's projection of
fixed grid points back toward where the un-refined estimate projected those same points.
`lambda_t = --lam` for accepted, non-unrecoverable frames, else `0` (rejected-but-seeded frames
are optimized in the data term but get no prior pull). There is no ground truth from which to
pick `--lam` (default 0.1) automatically — it must be swept.

**Objective and solver:**

$$
\min_{\{\delta_t\}} \;\; \sum_{\text{data rows}} \rho_{\text{Huber}}(r) \;+\; \sum_t \sum_k \lambda_t \,\big\lVert \text{prior}_{t,k} \big\rVert^2
$$

via `scipy.optimize.least_squares(method="trf", loss="linear", tr_solver="lsmr", jac_sparsity=...)`
— `loss="linear"` because the Huber robustification is already baked into the pre-transformed
residual (see above); `jac_sparsity` (each data row depends only on its 2 endpoint frames' 8
columns each; each prior row depends only on its own frame's 8 columns) makes the numerical
Jacobian estimation practical for hundreds of thousands of correspondence rows.
`--max-points-per-pair` (default 40) subsamples correspondence rows per `(src, tgt)` pair before
fitting only — `mean_residual_px`/`n_correspondences` in the final result are still computed
against the *full* correspondence set. `--max-nfev` (default 200) caps solver iterations.
Decision vector size: `8 * num_optimizable_frames`.

**Inputs:**
| Name | Shape / dtype |
|---|---|
| `homography_input` | `[T, 3, 3]` float64 |
| `CorrespondenceSet` (filtered) | Stage 5 output |
| `rejected` | `[T]` bool (Stage 6) |
| `--huber-delta-px`, `--lam`, `--min-edge-correspondences`, `--ransac-seed-thresh-px`, `--max-nfev`, `--max-points-per-pair` | scalars |

**Output:** `RefinementResult`:
| Field | Shape / dtype | Meaning |
|---|---|---|
| `homography_refined` | `[T, 3, 3]` float64 | final per-frame homography |
| `rejected` | `[T]` bool | Stage 6 output, unchanged |
| `unrecoverable` | `[T]` bool | rejected and unreachable/unseedable; `homography_refined == homography_input` for these |
| `per_frame_confidence` | `[T]` float64, `[0,1]` | correspondence-count term × hop-distance-to-anchor decay term, zeroed for unrecoverable frames |
| `mean_residual_px` | `[T]` float64 | recomputed against `homography_refined` |
| `n_correspondences` | `[T]` int64 | |

---

## Stage 10 — Save outputs

`RefinedHomography.save` (`rink/homography_io.py`) writes an npz with 9 fields:
`game`, `image_size`, `frame_nums: [T]`, `homography_refined: [T,3,3]`,
`homography_input: [T,3,3]`, `mean_residual_px: [T]`, `rejected: [T]`, `unrecoverable: [T]`,
`n_correspondences: [T]`, `per_frame_confidence: [T]`. This is the cheap, shippable artifact —
it deliberately does not carry the ~550 MB `seg_pred`/`seg_warped` arrays.

If `--emit-homography-dataset` is set, `write_homography_dataset_npz` additionally writes a
drop-in `HomographyDataset`-schema npz: `homography_refined` rescaled back to the 640px
estimation space (`float32`, matching that schema's convention), with `seg_pred`/`seg_warped`
copied through unchanged from the source npz — for downstream code that calls
`HomographyDataset.load` directly.

---

## Stage 11 — Validation report (never seen by the optimizer)

**Functions:** `rewarp_seg_to_homography`, `thin_class_iou`, `corner_jitter`
(`rink/metrics.py`)

These metrics exist so "the refined homographies are better" is checked against something the
Stage 9 objective never saw, not just against its own residual going down.

- **Thin-class seg IoU** (primary metric): `seg_warped` (the rink template's one-hot mask,
  already warped into each frame's pixel space by the estimator's own homography) is re-warped
  to reflect a different homography by composing `M = inv(H_original_640) @ H_new_640` and
  resampling with `cv2.warpPerspective` (nearest-neighbor, since the input is one-hot), without
  ever needing the raw template image. IoU is computed against `seg_pred` (the estimator's own,
  homography-independent segmentation), pooled ("any-of") across `THIN_CLASSES`. Reported
  before (against `homography_input`) vs. after (against `homography_refined`), median and min
  across frames.
- **Corner jitter**: the 4 native-frame corners projected into template space via each
  homography, then the discrete 2nd difference (acceleration) over time, averaged over the 4
  corners — `[T-2]` values, lower is smoother. Reported before vs. after. This is a secondary
  check only: over-smoothing trivially wins this metric while destroying real camera motion, so
  it must never be optimized directly.

Both are printed as median/percentile summaries alongside inlier/unrecoverable counts.
