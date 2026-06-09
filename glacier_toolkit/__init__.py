"""glacier_toolkit — satellite glacier-area acquisition and analysis pipeline.

Modules
-------
acquire    Download Landsat (GEE), GLIMS outlines, Hugonnet 2021 tiles,
           ERA5-Land SEB variables, and RGI per-glacier statistics.
analyze    NDSI classification, glacier area time series, multivariate
           controls, partial Spearman, AR1 / critical-slowing-down
           diagnostics, surrogate testing, z-fold cross-validation.
validate   Cross-validation against Hugonnet 2021 mass-balance and GLIMS
           area reconstructions.
visualize  Manuscript figure helpers (paper_figures, scale_figures).
pipelines  Composable CLI entry points used to regenerate the analysis
           outputs (per-region CSVs) and figures end to end.
"""

__version__ = "0.1.0"
