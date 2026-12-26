from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    x_numpy = np.array(x)

    vals, counts = np.unique(x_numpy, return_counts=True)
    
    result = {
        "mean": np.mean(x_numpy),
        "median": np.median(x_numpy),
        "mode": vals[np.argmax(counts)]
    }
    return result