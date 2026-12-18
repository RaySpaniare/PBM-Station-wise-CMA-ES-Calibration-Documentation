"""在数值库导入前限制每个率定进程的数值线程数。"""

import os


def configure_numeric_threads() -> None:
    cap = int(os.environ.get("PBM_NUMERIC_THREAD_CAP", "1"))
    if cap < 1:
        raise ValueError("PBM_NUMERIC_THREAD_CAP must be positive.")
    for variable in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(cap)
