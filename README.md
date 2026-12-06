# Deep Sparse Rectifier Networks from Scratch in NumPy

Deep Sparse Rectifier Neural Networks (Glorot, Bordes and Bengio, 2011), rebuilt in NumPy with every gradient written by hand. Write the three hidden units the paper compares: the hyperbolic tangent, the softplus log(1 + e^x) and the rectifier max(0, x), with the paper's variant in which half of the rectifier units are negated. Build a network with three hidden layers, a softmax output and the paper's L1 penalty on the activations, and measure its sparsity: the fraction of hidden activations that are exactly zero. Train it with mini-batches of 10 and a constant learning rate, then add the paper's unsupervised pre-training: a stack of denoising auto-encoders with masking noise, a softplus reconstruction layer and a squared error for rectifier and softplus units, and a sigmoid reconstruction layer with cross-entropy for tanh units. Finally, look inside a trained rectifier network: for one input it is exactly a linear function on its active units, and rescaling its layers changes its weights but not what it computes. The final script reruns the paper's main comparison on an MNIST subset: tanh, softplus and rectifier networks, each with and without pre-training, with test error and the sparsity of the rectifier representations with and without the L1 penalty.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** activate
- [x] **2.** init_mlp
- [x] **3.** mlp_forward
- [x] **4.** hidden_sparsity
- [x] **5.** softmax_nll
- [x] **6.** mlp_backward
- [x] **7.** train_supervised
- [x] **8.** error_rate
- [x] **9.** mask_noise
- [x] **10.** dae_loss_grads
- [x] **11.** pretrain_stack
- [x] **12.** linear_piece
- [x] **13.** rescale_layers

## Results

```
[1] the three hidden units at a few total inputs a
    a            -3.0   -1.0    0.0    1.0    3.0
    tanh       -0.995 -0.762  0.000  0.762  0.995   slope  0.01  0.42  1.00  0.42  0.01
    softplus    0.049  0.313  0.693  1.313  3.049   slope  0.05  0.27  0.50  0.73  0.95
    rectifier   0.000  0.000  0.000  1.000  3.000   slope  0.00  0.00  0.00  1.00  1.00

[2] networks 784-256-256-256-10 at initialisation (uniform weights, same draw for all three)
    tanh       exact zeros per hidden layer:   0.0%    0.0%    0.0%
    softplus   exact zeros per hidden layer:   0.0%    0.0%    0.0%
    rectifier  exact zeros per hidden layer:  52.9%   50.8%   52.1%
    the paper: about 50% of rectifier outputs are exact zeros after a uniform initialisation

[3] MNIST subset: 2000 training digits, 2000 test digits
    the paper: 3 hidden layers of 1000 units and 50,000 training digits; here 256 units per layer and a
      small subset with few epochs, to fit the time limit of a CPU run, so every error is several times larger
    supervised: softmax + negative log-likelihood, mini-batches of 10, constant rate 0.1, 10 epochs
    pre-training: denoising auto-encoders, masking noise 0.25, mini-batches of 10, constant rate 0.01, 5 epochs per layer
    both rates were picked once on 2000 held-out training digits (the paper picked the pre-training rate
      by the lowest reconstruction error, which here chose 0.1 for tanh and gave it a worse classifier)
    rectifier networks: half of each layer negated, L1 penalty 0.001 on the activations in both phases

    unit        pre-training   test error   (paper, MNIST)   exact zeros
    tanh        without             7.7%   (1.57%)            0.0%
    softplus    without             9.1%   (1.77%)            0.0%
    rectifier   without             6.1%   (1.43%)           72.4%
    tanh        with                5.7%   (1.16%)            0.0%
    softplus    with                5.9%   (1.17%)            0.0%
    rectifier   with                5.9%   (1.20%)           86.4%

    without pre-training, the rectifier network beats tanh and softplus: True
    pre-training changes the tanh      test error by  -2.0 points
    pre-training changes the softplus  test error by  -3.2 points
    pre-training changes the rectifier test error by  -0.2 points
    the paper: -0.41 for tanh, -0.60 for softplus, -0.23 for the rectifier ("almost no improvement")
    the rectifier without pre-training   6.1% vs the best pre-trained network   5.7% (tanh); the paper: 1.43% vs 1.16% (tanh)

[4] exact zeros of the rectifier network without pre-training, per hidden layer, by L1 penalty
    L1 0.0     layers  60.6%   54.2%   51.8%   average  55.5%   test error   5.9%
    L1 0.001   layers  84.2%   68.8%   64.2%   average  72.4%   test error   6.1%
    L1 0.01    layers  97.5%   91.5%   84.3%   average  91.1%   test error   9.9%
    the paper: 83.4% average exact sparsity on MNIST; error flat up to about 85% zeros, worse beyond

[5] the trained rectifier network on one test digit (label 8)
    active units per hidden layer: 27 of 256, 66 of 256, 88 of 256
    x @ A + c equals the network's logits: True
    the linear model's answer: 8
    distinct sets of active units among 500 test digits: 500

[6] rescaling the layers by [4.0, 0.5, 2.0, 0.25] (product 1)
    largest weight per layer before: 0.216  0.221  0.228  0.595
    largest weight per layer after:  0.054  0.442  0.114  2.381
    same logits on every test digit: True; same test error: True
    the same rescaling of the trained tanh network: test error   7.7% becomes   8.6%
```
