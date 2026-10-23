"""HRRR preprocessing and dataloading.

    grib         find files, header inventory, open one variable
    regions      named lat/lon boxes -> grid index windows
    levels       level discovery and the per-hybrid-level physical summary
    spectral     radial power spectrum
    derived      wind speed, vorticity, divergence from grid-relative u/v
    preprocess   GRIB -> cached .npy arrays + normalisation stats
    tasks        level-prediction targets and their naive baseline
    dataset      patch datasets over the cache (imports torch)

Kept import-free so notebooks can use the GRIB helpers without loading torch.
"""
