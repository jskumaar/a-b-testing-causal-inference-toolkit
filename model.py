"""
A/B Testing & Causal Inference Toolkit

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standard_normal_cdf
import math
import numpy as np

_erfc = np.vectorize(math.erfc, otypes=[float])

def standard_normal_cdf(z):
    """Return P(Z <= z) for a standard normal Z. Accepts a float or array-like."""
    z_arr = np.asarray(z, dtype=float)
    result = 0.5 * _erfc(-z_arr / math.sqrt(2.0))
    return float(result) if result.ndim == 0 else result

