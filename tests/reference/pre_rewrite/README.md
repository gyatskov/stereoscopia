# Pre-rewrite golden reference

These files are the golden fixtures and input frames from the parent of the
backend-contract rewrite commit (`fa4bd20^`). They are retained unchanged as
the comparison baseline for G24 in `rewrite-gap.md`.

`tests/test_groundtruth_review.py` proves that the current fixtures differ only
in the reviewed ways:

- `data/left.png` and `data/right.png` were regenerated from
  `tests.synthetic.synthetic_pair()`. 1704 left and 1686 right pixels differ by
  one intensity level. Every non-ROI fixture difference is downstream of this
  regenerated input: running the current pipeline on these reference frames
  reproduces the reference `baseline`, `downsample_upsample` and
  `rectify_distorted` fixtures exactly (point coordinates within float
  rounding).
- `effects/disparity.npy` and `effects/points.npy` changed shape from 240x320
  to 224x304 and file sizes from 307328/921728 to 272512/817280 bytes because
  the ordered `roi` stage now crops the disparity and aligned-color signal
  itself. The current pipeline on these reference frames reproduces the
  reference outputs cropped by the configured 8-pixel border, and the current
  files keep that extent; `effects/left_rect.npy` remains the full rectified
  view.
- `effects/left_rect.npy` and the other unchanged-shape fixtures differ only by
  the regenerated input frames, as with the baseline scenarios.

Review these files before deleting or updating this directory. `make
test-update` writes `tests/groundtruth` and `tests/data` only and never touches
this reference tree.
