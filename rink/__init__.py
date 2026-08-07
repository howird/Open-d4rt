"""D4RT-based cache generation for rink-homography refinement.

Wang et al.'s estimator (see the sibling `humanoid_gym` repo's
`humanoid_annotations.homography.estimator`) produces per-frame image->rink-template
homographies with zero temporal coupling -- each frame is estimated independently. D4RT's
inter-frame point correspondences (`correspondences.py`) and per-frame camera geometry
(`cameras.py`) serve as an independent consistency check on that: two frames' homographies
should agree about where a shared rink point lands, and where they don't, one or both are
likely noisy.

This package holds only the D4RT-model-querying half of that pipeline -- building a
`CorrespondenceSet`/`FrameCameras` cache (`build_correspondence_cache.py`/
`build_camera_cache.py` at the repo root) and the query-point selection that feeds it
(`query_points.py`). The pure numpy/scipy optimization math that turns those caches into
refined/synthesized homographies (joint SL(3) refinement, global-plane synthesis, validation
metrics, and the CLI orchestration around them) has no D4RT/torch dependency at all and lives
in the sibling `humanoid_gym` repo's `humanoid_annotations.homography.video_refiner` instead --
this package depends on `humanoid-annotations` (a uv path source, see `pyproject.toml`) for the
`CorrespondenceSet`/`FrameCameras` dataclasses so there is one definition of each rather than
two.
"""
