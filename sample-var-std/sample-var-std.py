import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    data = np.array(x)
    data_mean = np.mean(data)
    size = np.size(data)

    variance = (1/(size - 1)) * np.sum((data - data_mean)**2)
    std = np.sqrt(variance)

    return {
        "variance": variance,
        "standard_deviation": std
    }