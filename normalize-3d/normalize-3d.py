import numpy as np

def euclidean_norm(v: np.ndarray):
    return np.sqrt(np.sum(v**2, axis=-1, keepdims=True))

def normalize_3d(v: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as v.
    """
    # Write code here
    v_arr = np.asarray(v, dtype=float)
    norms = euclidean_norm(v_arr)

    return np.divide(v_arr, norms, out=np.zeros_like(v_arr), where=norms != 0)
    