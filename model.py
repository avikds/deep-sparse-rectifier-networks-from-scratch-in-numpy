"""
Deep Sparse Rectifier Networks from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - activate
import numpy as np

def activate(a, kind):
    """
    Apply an activation function and compute its elementwise derivative.

    Supported activation functions:
        - "tanh":     Hyperbolic tangent.
        - "softplus": Smooth approximation of the rectifier.
        - "rectifier": ReLU (Rectified Linear Unit).

    Parameters
    ----------
    a : array_like
        Input array containing the total inputs of each neuron.
    kind : str
        Activation function to apply: "tanh", "softplus", or "rectifier".

    Returns
    -------
    h : numpy.ndarray
        Activation values as a float64 array.
    dh : numpy.ndarray
        Derivatives of the activation function with respect to a,
        as a float64 array with the same shape as the input.
    """
    if kind not in ("tanh", "softplus", "rectifier"):
        raise ValueError(f"Unsupported activation kind: {kind!r}")

    # Convert the input to a float64 array without modifying the original.
    a_array = np.asarray(a, dtype=np.float64)

    if kind == "tanh":
        # Hyperbolic tangent and its derivative.
        h = np.tanh(a_array)
        dh = 1.0 - h**2

    elif kind == "softplus":
        # Numerically stable softplus: log(1 + exp(a)).
        h = np.logaddexp(0.0, a_array)

        # Compute the sigmoid derivative using separate branches
        # to prevent overflow for large positive or negative inputs.
        dh = np.empty_like(a_array, dtype=np.float64)

        positive = a_array >= 0.0

        # For non-negative inputs, exp(-a) cannot overflow.
        dh[positive] = 1.0 / (1.0 + np.exp(-a_array[positive]))

        # For negative inputs, exp(a) cannot overflow.
        exp_a = np.exp(a_array[~positive])
        dh[~positive] = exp_a / (1.0 + exp_a)

    elif kind == "rectifier":
        # ReLU: max(0, a).
        h = np.maximum(0.0, a_array)

        # The derivative is 1 for a > 0 and 0 otherwise.
        # At exactly a = 0, the derivative is 0.
        dh = (a_array > 0.0).astype(np.float64)

    return (
        np.asarray(h, dtype=np.float64),
        np.asarray(dh, dtype=np.float64)
    )

