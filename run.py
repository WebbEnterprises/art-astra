"""Set CPU thread defaults before the numerical libraries are imported."""
import os

os.environ.update(
    OMP_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="4",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
import bench
