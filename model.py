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

# Step 2 - init_mlp
def init_mlp(sizes, kind, rng):
    """
    Initialize the parameters of a fully connected neural network.

    Parameters
    ----------
    sizes : list or tuple of int
        Number of units in each layer, from input to output.
    kind : str
        Hidden activation type: "rectifier", "tanh", or "softplus".
    rng : numpy.random.Generator
        Random number generator used to initialize the weights.

    Returns
    -------
    dict
        A dictionary containing:
        - "W": List of weight matrices, one per layer.
        - "b": List of zero-initialized bias vectors, one per layer.
        - "s": List of sign vectors, one per hidden layer.
    """
    if kind not in ("rectifier", "tanh", "softplus"):
        raise ValueError(f"Unsupported activation kind: {kind!r}")

    W = []
    b = []
    s = []

    # Initialize weights and biases layer by layer.
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):

        # Xavier-style uniform initialization.
        r = np.sqrt(6.0 / (n_in + n_out))

        W.append(
            rng.uniform(-r, r, size=(n_in, n_out))
        )

        # Initialize biases to zero.
        b.append(
            np.zeros(n_out, dtype=np.float64)
        )

    # Initialize sign vectors for hidden layers only.
    for d in sizes[1:-1]:

        # All hidden units have positive signs by default.
        signs = np.ones(d, dtype=np.float64)

        if kind == "rectifier":
            # First half of rectifier units have positive signs.
            # Remaining units have negative signs.
            signs[d // 2:] = -1.0

        s.append(signs)

    return {
        "W": W,
        "b": b,
        "s": s
    }

# Step 3 - mlp_forward
def mlp_forward(params, x, kind):
    """
    Perform the forward pass through a fully connected neural network.

    Each hidden layer applies the specified activation function and
    multiplies its output by the corresponding sign vector.

    The output layer is linear and returns logits without applying softmax.

    Parameters
    ----------
    params : dict
        Network parameters containing:
        - "W": List of weight matrices.
        - "b": List of bias vectors.
        - "s": List of hidden-layer sign vectors.
    x : array_like
        Input data of shape (n, d), where n is the number of examples
        and d is the number of input features.
    kind : str
        Hidden activation function: "tanh", "softplus", or "rectifier".

    Returns
    -------
    logits : numpy.ndarray
        Output logits of shape (n, n_classes).
    cache : dict
        Intermediate values required for backpropagation:
        - "x": Input data converted to float64.
        - "a": List of hidden-layer total inputs before activation.
        - "h": List of hidden-layer outputs after applying signs.
    """
    # Convert input data to float64.
    x = np.asarray(x, dtype=np.float64)

    # Retrieve network parameters.
    W = params["W"]
    b = params["b"]
    s = params["s"]

    # Store intermediate values for backpropagation.
    a_list = []
    h_list = []

    # Initialize the output of the input layer.
    h = x

    # Forward propagation through all hidden layers.
    for i in range(len(W) - 1):

        # Calculate the total input to the current hidden layer.
        a = h @ W[i] + b[i]

        # Apply the specified activation function.
        activation, _ = activate(a, kind)

        # Apply the hidden-layer sign vector.
        h = activation * s[i]

        # Store intermediate values for backpropagation.
        a_list.append(a)
        h_list.append(h)

    # Compute logits using the final linear output layer.
    logits = h @ W[-1] + b[-1]

    # Construct the cache dictionary.
    cache = {
        "x": x,
        "a": a_list,
        "h": h_list
    }

    return logits, cache

# Step 4 - hidden_sparsity
def hidden_sparsity(params, x, kind):
    """
    Measure the fraction of exactly zero activations in each hidden layer.

    Parameters
    ----------
    params : dict
        Network parameters containing the weight matrices, biases,
        and hidden-layer sign vectors.
    x : array_like
        Input examples of shape (n, d).
    kind : str
        Hidden activation function: "tanh", "softplus", or "rectifier".

    Returns
    -------
    list of float
        Fraction of exactly zero activations in each hidden layer,
        ordered from the first hidden layer to the last.
    """
    # Perform a forward pass to obtain hidden-layer activations.
    _, cache = mlp_forward(params, x, kind)

    # Retrieve hidden-layer outputs after applying their sign vectors.
    hidden_outputs = cache["h"]

    # Calculate the fraction of exactly zero activations in each layer.
    sparsity = [
        float(np.mean(h == 0.0))
        for h in hidden_outputs
    ]

    return sparsity

# Step 5 - softmax_nll
def softmax_nll(logits, y):
    """
    Compute the mean negative log-likelihood loss and its gradient
    with respect to the input logits.

    Parameters
    ----------
    logits : array_like
        Array of shape (n, c), containing the output logits for
        n examples and c classes.
    y : array_like
        Integer class labels of shape (n,), with values ranging
        from 0 to c - 1.

    Returns
    -------
    loss : float
        Mean negative log-likelihood over all examples.
    dlogits : numpy.ndarray
        Gradient of the mean loss with respect to logits,
        having shape (n, c).
    """
    # Convert inputs to the appropriate NumPy data types.
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    # Subtract the maximum logit in each row for numerical stability.
    # This prevents overflow when computing exponentials.
    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)

    # Compute exponentials of the shifted logits.
    exp_logits = np.exp(shifted_logits)

    # Calculate softmax probabilities.
    probabilities = (
        exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    )

    # Compute log probabilities using the stable shifted logits.
    log_probabilities = (
        shifted_logits
        - np.log(np.sum(exp_logits, axis=1, keepdims=True))
    )

    # Calculate the mean negative log-likelihood of the correct classes.
    n = logits.shape[0]
    loss = float(-np.mean(log_probabilities[np.arange(n), y]))

    # Compute the gradient of the mean NLL loss with respect to logits.
    dlogits = probabilities.copy()

    # Subtract 1 from the probability of each correct class.
    dlogits[np.arange(n), y] -= 1.0

    # Average the gradients across all examples.
    dlogits /= n

    return loss, dlogits

