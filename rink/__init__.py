"""D4RT-based refinement of noisy per-frame rink homographies.

Wang et al.'s estimator (see the sibling `humanoid_gym` repo's
`humanoid_annotations.homography.estimator`) produces per-frame image->rink-template
homographies with zero temporal coupling -- each frame is estimated independently. This
package treats D4RT's inter-frame point correspondences as an independent consistency check:
two frames' homographies should agree about where a shared rink point lands, and where they
don't, one or both are likely noisy.

This package intentionally does not depend on `humanoid_annotations` -- that package requires
Python >=3.12 while this repo is pinned to ==3.10, so the on-disk npz schema
(`rink/homography_io.py`) is read/written with numpy only, duplicating the small pieces of
that package's schema/constants needed here rather than importing them.
"""
