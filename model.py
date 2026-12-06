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

# Step 6 - mlp_backward
def mlp_backward(params, cache, dlogits, kind, l1=0.0):
    """
    Perform backpropagation through the network and compute gradients
    of the mean data loss combined with the L1 activation penalty.

    The objective is:

        J = loss + (l1 / n) * sum(|hidden activations|)

    where the sum includes every example and every hidden unit
    across all hidden layers.

    Parameters
    ----------
    params : dict
        Network parameters containing:
        - "W": List of weight matrices.
        - "b": List of bias vectors.
        - "s": List of hidden-layer sign vectors.

    cache : dict
        Intermediate values returned by mlp_forward():
        - "x": Input data.
        - "a": List of hidden-layer total inputs.
        - "h": List of hidden-layer outputs after applying signs.

    dlogits : numpy.ndarray
        Gradient of the mean data loss with respect to the output logits,
        having shape (n, n_classes).

    kind : str
        Hidden activation function: "tanh", "softplus", or "rectifier".

    l1 : float, optional
        Coefficient of the L1 penalty on hidden activations.
        Defaults to 0.0.

    Returns
    -------
    dict
        Dictionary containing:
        - "W": Gradients for all weight matrices.
        - "b": Gradients for all bias vectors.

        Each gradient has the same shape as its corresponding parameter.
    """
    # Retrieve network parameters and cached values.
    W = params["W"]
    b = params["b"]
    s = params["s"]

    x = cache["x"]
    a_list = cache["a"]
    h_list = cache["h"]

    # Number of training examples in the batch.
    n = x.shape[0]

    # Number of layers, including the output layer.
    n_layers = len(W)

    # Initialize gradient lists with the required number of layers.
    dW = [None] * n_layers
    db = [None] * n_layers

    # ---------------------------------------------------------
    # 1. Backpropagation through the linear output layer.
    # ---------------------------------------------------------

    # Gradient of the output-layer weights.
    dW[-1] = h_list[-1].T @ dlogits

    # Gradient of the output-layer biases.
    db[-1] = np.sum(dlogits, axis=0)

    # Propagate the gradient back to the final hidden layer.
    dh = dlogits @ W[-1].T

    # ---------------------------------------------------------
    # 2. Backpropagation through the hidden layers.
    # ---------------------------------------------------------

    for i in reversed(range(n_layers - 1)):

        # Retrieve the current hidden layer's total inputs
        # and outputs after applying the sign vector.
        a = a_list[i]
        h = h_list[i]

        # Calculate the derivative of the activation function.
        _, da_activation = activate(a, kind)

        # Gradient contributed by the L1 activation penalty.
        # np.sign(0.0) = 0.0, as required by the instructions.
        dl1 = (l1 / n) * np.sign(h)

        # Combine the gradient from the next layer with
        # the gradient contributed by the L1 penalty.
        dh_total = dh + dl1

        # Account for the hidden-layer sign vector and
        # the derivative of the activation function.
        da = dh_total * s[i] * da_activation

        # Retrieve the input to the current hidden layer.
        if i == 0:
            h_prev = x
        else:
            h_prev = h_list[i - 1]

        # Gradient of the current hidden-layer weights.
        dW[i] = h_prev.T @ da

        # Gradient of the current hidden-layer biases.
        db[i] = np.sum(da, axis=0)

        # Propagate the gradient to the preceding layer.
        dh = da @ W[i].T

    return {
        "W": dW,
        "b": db
    }

# Step 7 - train_supervised
def train_supervised(params, x, y, kind, lr, epochs, l1=0.0, batch=10, seed=0):
    """
    Train a neural network using mini-batch stochastic gradient descent.

    The training procedure uses:
        - Softmax negative log-likelihood for classification.
        - An optional L1 penalty on hidden-layer activations.
        - A constant learning rate.
        - Randomly shuffled mini-batches for every epoch.

    Network parameters are updated in place.

    Parameters
    ----------
    params : dict
        Network parameters containing:
        - "W": List of weight matrices.
        - "b": List of bias vectors.
        - "s": List of hidden-layer sign vectors.

    x : array_like
        Training inputs of shape (n, d).

    y : array_like
        Integer class labels of shape (n,).

    kind : str
        Hidden activation function: "tanh", "softplus", or "rectifier".

    lr : float
        Constant learning rate used for gradient updates.

    epochs : int
        Number of complete passes through the training dataset.

    l1 : float, optional
        Coefficient of the L1 penalty on hidden activations.
        Defaults to 0.0.

    batch : int, optional
        Number of examples in each mini-batch. Defaults to 10.
        The final mini-batch may contain fewer examples.

    seed : int, optional
        Random seed for reproducible mini-batch shuffling.
        Defaults to 0.

    Returns
    -------
    list of float
        Mean softmax classification loss for each epoch.
        The reported loss does not include the L1 penalty.
    """
    # Convert training data to NumPy arrays.
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    # Initialize the random number generator.
    rng = np.random.default_rng(seed)

    # Number of training examples.
    n = len(x)

    # Store the mean classification loss for each epoch.
    epoch_losses = []

    # Perform the requested number of training epochs.
    for epoch in range(epochs):

        # Randomly shuffle the training example indices.
        order = rng.permutation(n)

        # Accumulate the total classification loss for this epoch.
        total_loss = 0.0

        # Process the training data in mini-batches.
        for k in range(0, n, batch):

            # Select the indices for the current mini-batch.
            indices = order[k:k + batch]

            # Extract the current mini-batch.
            xb = x[indices]
            yb = y[indices]

            # -------------------------------------------------
            # 1. Forward propagation.
            # -------------------------------------------------
            logits, cache = mlp_forward(params, xb, kind)

            # -------------------------------------------------
            # 2. Compute softmax negative log-likelihood.
            # -------------------------------------------------
            loss, dlogits = softmax_nll(logits, yb)

            # Accumulate the classification loss weighted
            # by the number of examples in the mini-batch.
            total_loss += loss * len(indices)

            # -------------------------------------------------
            # 3. Backpropagation with the L1 penalty.
            # -------------------------------------------------
            grads = mlp_backward(
                params,
                cache,
                dlogits,
                kind,
                l1=l1
            )

            # -------------------------------------------------
            # 4. Update weights and biases using SGD.
            # -------------------------------------------------
            for i in range(len(params["W"])):

                # Update the weight matrix in place.
                params["W"][i] -= lr * grads["W"][i]

                # Update the bias vector in place.
                params["b"][i] -= lr * grads["b"][i]

        # Calculate the mean classification loss over
        # all training examples in the current epoch.
        mean_epoch_loss = total_loss / n

        # Store the epoch loss as a Python float.
        epoch_losses.append(float(mean_epoch_loss))

    return epoch_losses

# Step 8 - error_rate
def error_rate(params, x, y, kind):
    """
    Calculate the classification error rate of a neural network.

    Predictions are made by selecting the class with the largest
    output logit. In case of a tie, np.argmax selects the first class.

    Parameters
    ----------
    params : dict
        Network parameters containing weight matrices, biases,
        and hidden-layer sign vectors.
    x : array_like
        Input examples of shape (n, d).
    y : array_like
        True integer class labels of shape (n,).
    kind : str
        Hidden activation function: "tanh", "softplus", or "rectifier".

    Returns
    -------
    float
        Fraction of examples whose predicted class differs
        from the corresponding true label.
    """
    # Convert the true labels to a NumPy array.
    y = np.asarray(y)

    # Perform forward propagation to obtain the output logits.
    logits, _ = mlp_forward(params, x, kind)

    # Predict the class with the largest logit.
    # np.argmax returns the first index when multiple values are tied.
    predictions = np.argmax(logits, axis=1)

    # Calculate the fraction of incorrect predictions.
    return float(np.mean(predictions != y))

# Step 9 - mask_noise
def mask_noise(x, p, rng):
    """
    Apply masking noise to an input array.

    Each entry is independently set to zero with probability p.
    Entries that are not masked retain their original values.

    Parameters
    ----------
    x : array_like
        Input array of any shape.
    p : float
        Probability of masking each entry.
    rng : numpy.random.Generator
        Random number generator used to generate the masking pattern.

    Returns
    -------
    numpy.ndarray
        A new float64 array with the same shape as x, containing
        the corrupted input.
    """
    # Convert the input to float64 without modifying the original.
    x_array = np.asarray(x, dtype=np.float64)

    # Generate masking decisions using exactly one random draw.
    mask = rng.random(x_array.shape) < p

    # Set masked entries to zero and preserve all other values.
    corrupted = np.where(mask, 0.0, x_array)

    return np.asarray(corrupted, dtype=np.float64)

# Step 10 - dae_loss_grads
def dae_loss_grads(dae, x_noisy, target, kind, l1=0.0):
    """
    Compute the denoising auto-encoder reconstruction loss and gradients.

    The corrupted input is passed through an encoder, followed by a
    decoder that reconstructs the original clean input.

    Reconstruction strategies:
        - "rectifier" and "softplus":
            Softplus reconstruction activation with squared error.
        - "tanh":
            Sigmoid reconstruction activation with binary cross-entropy.

    An optional L1 penalty is applied to the hidden representations.

    Parameters
    ----------
    dae : dict
        Auto-encoder parameters containing:
        - "W": Encoder weight matrix of shape (d_in, d_h).
        - "b": Encoder bias vector of shape (d_h,).
        - "s": Hidden-layer sign vector of shape (d_h,).
        - "W_dec": Decoder weight matrix of shape (d_h, d_in).
        - "b_dec": Decoder bias vector of shape (d_in,).

    x_noisy : array_like
        Corrupted input data of shape (n, d_in).

    target : array_like
        Original clean input data of shape (n, d_in).

    kind : str
        Hidden activation function: "rectifier", "softplus", or "tanh".

    l1 : float, optional
        Coefficient of the L1 penalty on hidden activations.
        Defaults to 0.0.

    Returns
    -------
    loss : float
        Mean reconstruction loss over all examples, excluding the L1 penalty.

    grads : dict
        Gradients of the reconstruction loss plus L1 penalty:
        - "W": Encoder weight gradients.
        - "b": Encoder bias gradients.
        - "W_dec": Decoder weight gradients.
        - "b_dec": Decoder bias gradients.
    """
    # Convert inputs to float64 arrays.
    x_noisy = np.asarray(x_noisy, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    # Retrieve encoder and decoder parameters.
    W = dae["W"]
    b = dae["b"]
    s = dae["s"]
    W_dec = dae["W_dec"]
    b_dec = dae["b_dec"]

    # Number of training examples.
    n = x_noisy.shape[0]

    # ---------------------------------------------------------
    # 1. Encoder forward pass.
    # ---------------------------------------------------------

    # Calculate the encoder's total input.
    a = x_noisy @ W + b

    # Apply the selected hidden activation function.
    activation, d_activation = activate(a, kind)

    # Apply the hidden-layer sign vector.
    h = s * activation

    # ---------------------------------------------------------
    # 2. Decoder forward pass.
    # ---------------------------------------------------------

    # Calculate the decoder's linear output.
    z = h @ W_dec + b_dec

    # Compute sigmoid(z) using a numerically stable formulation.
    sigmoid_z = np.empty_like(z, dtype=np.float64)

    positive = z >= 0.0

    # Stable sigmoid for non-negative inputs.
    sigmoid_z[positive] = (
        1.0 / (1.0 + np.exp(-z[positive]))
    )

    # Stable sigmoid for negative inputs.
    exp_z = np.exp(z[~positive])
    sigmoid_z[~positive] = (
        exp_z / (1.0 + exp_z)
    )

    # ---------------------------------------------------------
    # 3. Reconstruction loss and decoder gradient.
    # ---------------------------------------------------------

    if kind == "tanh":

        # Sigmoid reconstruction uses binary cross-entropy.
        # Compute it directly from logits for numerical stability.
        reconstruction_loss = np.sum(
            np.logaddexp(0.0, z) - target * z,
            axis=1
        )

        # Gradient of binary cross-entropy with respect to z.
        dz = sigmoid_z - target

    else:

        # Rectifier and softplus use softplus reconstruction.
        reconstruction = np.logaddexp(0.0, z)

        # Calculate squared reconstruction error.
        difference = reconstruction - target

        reconstruction_loss = np.sum(
            difference ** 2,
            axis=1
        )

        # Gradient of squared error with respect to z.
        dz = (
            2.0 * difference * sigmoid_z
        )

    # Mean reconstruction loss over all examples.
    loss = float(np.mean(reconstruction_loss))

    # Average decoder gradients over the batch.
    dz /= n

    # Gradient of decoder weights.
    dW_dec = h.T @ dz

    # Gradient of decoder biases.
    db_dec = np.sum(dz, axis=0)

    # ---------------------------------------------------------
    # 4. Backpropagation through the encoder.
    # ---------------------------------------------------------

    # Propagate the decoder gradient to hidden activations.
    dh = dz @ W_dec.T

    # Add the gradient of the L1 activation penalty.
    dh += (l1 / n) * np.sign(h)

    # Account for the hidden-layer sign vector and
    # the derivative of the activation function.
    da = dh * s * d_activation

    # Gradient of encoder weights.
    dW = x_noisy.T @ da

    # Gradient of encoder biases.
    db = np.sum(da, axis=0)

    # ---------------------------------------------------------
    # 5. Return all parameter gradients.
    # ---------------------------------------------------------

    grads = {
        "W": dW,
        "b": db,
        "W_dec": dW_dec,
        "b_dec": db_dec
    }

    return loss, grads

# Step 11 - pretrain_stack
def pretrain_stack(params, x, kind, lr, epochs, p=0.25, l1=0.0,
                   batch=10, seed=0):
    """
    Perform greedy layer-wise denoising auto-encoder pre-training.

    Each hidden layer is pretrained independently to reconstruct
    its clean input from a corrupted version using masking noise.

    The trained encoder weights and biases directly initialize
    the corresponding hidden layers of the main network.

    Parameters
    ----------
    params : dict
        Network parameters containing:
        - "W": List of weight matrices.
        - "b": List of bias vectors.
        - "s": List of hidden-layer sign vectors.

    x : array_like
        Input training data of shape (n, d).

    kind : str
        Hidden activation function: "rectifier", "softplus", or "tanh".

    lr : float
        Constant learning rate for auto-encoder training.

    epochs : int
        Number of training epochs for each auto-encoder.

    p : float, optional
        Probability of masking each input entry. Defaults to 0.25.

    l1 : float, optional
        Coefficient of the L1 penalty on hidden activations.
        Defaults to 0.0.

    batch : int, optional
        Number of examples in each mini-batch. Defaults to 10.

    seed : int, optional
        Random seed for reproducible initialization and training.
        Defaults to 0.

    Returns
    -------
    list of list of float
        One list per hidden layer, containing the mean reconstruction
        cost for each epoch. Mini-batch costs are weighted by their
        respective batch sizes.
    """
    # Initialize the random number generator.
    rng = np.random.default_rng(seed)

    # Convert the input data to float64.
    # These are the clean inputs for the first hidden layer.
    inp = np.asarray(x, dtype=np.float64)

    # Store the reconstruction costs for every hidden layer.
    all_costs = []

    # Pretrain hidden layers from bottom to top.
    # The output layer is intentionally excluded.
    for i in range(len(params["s"])):

        # -------------------------------------------------
        # 1. Construct the denoising auto-encoder.
        # -------------------------------------------------

        # Reuse the actual encoder parameters from the network.
        # Updates to these arrays will directly modify params.
        W = params["W"][i]
        b = params["b"][i]
        s = params["s"][i]

        # Determine the encoder input and hidden dimensions.
        d_in, d_h = W.shape

        # Initialize the decoder using the specified uniform range.
        r = np.sqrt(6.0 / (d_in + d_h))

        W_dec = rng.uniform(
            -r,
            r,
            size=(d_h, d_in)
        )

        # Initialize decoder biases to zero.
        b_dec = np.zeros(d_in, dtype=np.float64)

        # Build the auto-encoder parameter dictionary.
        dae = {
            "W": W,
            "b": b,
            "s": s,
            "W_dec": W_dec,
            "b_dec": b_dec
        }

        # -------------------------------------------------
        # 2. Prepare the clean reconstruction target.
        # -------------------------------------------------

        if i == 0:
            # The first layer reconstructs the original input.
            target = inp.copy()

        elif kind == "tanh":
            # Convert tanh representations from [-1, 1] to [0, 1].
            target = (inp + 1.0) / 2.0

        else:
            # Use unsigned representations for rectifier
            # and softplus networks.
            target = np.abs(inp)

        # Store the reconstruction cost for each epoch.
        layer_costs = []

        # -------------------------------------------------
        # 3. Train the current auto-encoder.
        # -------------------------------------------------

        for epoch in range(epochs):

            # Randomly shuffle the current layer's examples.
            order = rng.permutation(len(inp))

            # Accumulate the total reconstruction cost.
            total_cost = 0.0

            # Process the examples in mini-batches.
            for k in range(0, len(inp), batch):

                # Select the current mini-batch indices.
                idx = order[k:k + batch]

                # Obtain the corrupted inputs using masking noise.
                x_noisy = mask_noise(inp[idx], p, rng)

                # Calculate reconstruction loss and gradients.
                loss, grads = dae_loss_grads(
                    dae,
                    x_noisy,
                    target[idx],
                    kind,
                    l1=l1
                )

                # Accumulate the reconstruction cost,
                # weighted by the number of examples in this batch.
                total_cost += loss * len(idx)

                # Update encoder weights in place.
                dae["W"] -= lr * grads["W"]

                # Update encoder biases in place.
                dae["b"] -= lr * grads["b"]

                # Update decoder weights in place.
                dae["W_dec"] -= lr * grads["W_dec"]

                # Update decoder biases in place.
                dae["b_dec"] -= lr * grads["b_dec"]

            # Calculate the mean reconstruction cost for this epoch.
            mean_cost = total_cost / len(inp)

            layer_costs.append(float(mean_cost))

        # Store the training history for this hidden layer.
        all_costs.append(layer_costs)

        # -------------------------------------------------
        # 4. Generate clean representations for the next layer.
        # -------------------------------------------------

        # Calculate the current layer's total input using
        # the updated encoder weights and biases.
        a = inp @ dae["W"] + dae["b"]

        # Apply the selected hidden activation function.
        h, _ = activate(a, kind)

        # Apply the hidden-layer sign vector.
        # These clean outputs become the next layer's inputs.
        inp = dae["s"] * h

    return all_costs

# Step 12 - linear_piece
def linear_piece(params, x):
    """
    Compute the affine transformation of a rectifier network
    in the linear region containing the given input.

    For a fixed input, the active rectifier units are identified
    using their pre-activation values. The network is then expressed as:

        logits = x @ A + c

    This affine transformation remains valid for inputs that preserve
    exactly the same activation pattern.

    Parameters
    ----------
    params : dict
        Network parameters containing:
        - "W": List of weight matrices, including the output layer.
        - "b": List of bias vectors, including the output layer.
        - "s": List of hidden-layer sign vectors.

    x : array_like
        A single input example represented as a 1-D array
        of shape (d,).

    Returns
    -------
    A : numpy.ndarray
        Equivalent weight matrix of shape (d, n_classes).

    c : numpy.ndarray
        Equivalent bias vector of shape (n_classes,).

    Notes
    -----
    The active units are those whose total input is strictly
    greater than zero. Units with a total input of exactly zero
    are treated as inactive.
    """
    # Convert the input to a float64 NumPy array.
    x = np.asarray(x, dtype=np.float64)

    # Retrieve network parameters.
    W = params["W"]
    b = params["b"]
    s = params["s"]

    # Input dimension.
    d = x.shape[0]

    # Initialize the affine transformation:
    # hidden representation = x @ A + c.
    A = np.eye(d, dtype=np.float64)
    c = np.zeros(d, dtype=np.float64)

    # Track the actual network output for the given input.
    h = x.copy()

    # ---------------------------------------------------------
    # 1. Propagate through the hidden rectifier layers.
    # ---------------------------------------------------------

    for i in range(len(s)):

        # Calculate the total input to the current hidden layer.
        a = h @ W[i] + b[i]

        # Identify active units (strictly positive total input).
        active = (a > 0.0).astype(np.float64)

        # Apply the hidden-layer sign vector.
        # Inactive units contribute zero.
        q = s[i] * active

        # Update the equivalent affine weight matrix.
        A = (A @ W[i]) * q[np.newaxis, :]

        # Update the equivalent affine bias vector.
        c = (c @ W[i] + b[i]) * q

        # Compute the actual hidden output for the given input.
        h = a * q

    # ---------------------------------------------------------
    # 2. Incorporate the final linear output layer.
    # ---------------------------------------------------------

    # Transform the accumulated affine weights through
    # the final output-layer weight matrix.
    A = A @ W[-1]

    # Incorporate the final output-layer bias.
    c = c @ W[-1] + b[-1]

    return A, c

# Step 13 - rescale_layers
def rescale_layers(params, alphas):
    """
    Rescale the weights and biases of a rectifier network.

    For each layer i, the transformations are:

        W'_i = W_i / alpha_i

        b'_i = b_i / (alpha_1 * alpha_2 * ... * alpha_i)

    The sign vectors remain unchanged, but are copied into the
    new parameter dictionary.

    Parameters
    ----------
    params : dict
        Original network parameters containing:
        - "W": List of weight matrices.
        - "b": List of bias vectors.
        - "s": List of hidden-layer sign vectors.

    alphas : array_like
        One positive scaling factor per layer, including the
        output layer.

    Returns
    -------
    dict
        A new parameter dictionary containing:
        - "W": Rescaled weight matrices.
        - "b": Rescaled bias vectors.
        - "s": Copies of the original sign vectors.

    Notes
    -----
    The original parameters are not modified.

    For a rectifier network, the resulting logits equal the
    original logits divided by the product of all scaling factors.
    When this product is 1, the network computes exactly the
    same function.
    """
    # Convert scaling factors to float64.
    alphas = np.asarray(alphas, dtype=np.float64)

    # Retrieve the number of network layers.
    n_layers = len(params["W"])

    # Validate the number of scaling factors.
    if alphas.ndim != 1 or len(alphas) != n_layers:
        raise ValueError(
            "alphas must contain exactly one scaling factor per layer."
        )

    # Scaling factors must be finite and strictly positive.
    if not np.all(np.isfinite(alphas)) or np.any(alphas <= 0.0):
        raise ValueError(
            "All scaling factors must be finite and positive."
        )

    # Calculate cumulative products of the scaling factors.
    cumulative_alphas = np.cumprod(alphas)

    # Rescale each weight matrix by its corresponding alpha.
    W_new = [
        np.asarray(params["W"][i], dtype=np.float64) / alphas[i]
        for i in range(n_layers)
    ]

    # Rescale each bias vector by the cumulative alpha product.
    b_new = [
        np.asarray(params["b"][i], dtype=np.float64)
        / cumulative_alphas[i]
        for i in range(n_layers)
    ]

    # Create independent copies of the original sign vectors.
    s_new = [
        np.array(sign, copy=True)
        for sign in params["s"]
    ]

    # Return a new parameter dictionary.
    return {
        "W": W_new,
        "b": b_new,
        "s": s_new
    }

