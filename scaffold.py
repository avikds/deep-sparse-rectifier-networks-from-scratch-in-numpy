"""
Deep Sparse Rectifier Networks from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Deep Sparse Rectifier Networks from Scratch in NumPy (Glorot, Bordes and Bengio, 2011).

Story: on a few thousand MNIST digits, train networks with three hidden layers of tanh, softplus and rectifier
units, each without and with denoising auto-encoder pre-training, the paper's main comparison. Print the test
error of each and the exact sparsity of the rectifier representations with and without the L1 penalty. Then
look inside the trained rectifier network: one digit's exact linear model, and a rescaling that changes every
weight but not the function. Takes one to two minutes on the site's CPU.
"""
import numpy as np


def load_mnist(n_train, n_test, seed=0):
    """A random subset of MNIST: (x_train, y_train, x_test, y_test). Each image is flattened to 784 float64 values in
    [0, 1] (0 = white background, 1 = full ink); labels are int64 digits 0-9. The same seed always gives the same
    subset."""
    import dml_data
    ds = dml_data.load("mnist")
    rng = np.random.default_rng(seed)
    tr = rng.permutation(len(ds.y_train))[:n_train]
    te = rng.permutation(len(ds.y_test))[:n_test]
    flat = lambda images: images.reshape(len(images), -1).astype(np.float64) / 255.0
    return flat(ds.x_train[tr]), ds.y_train[tr].astype(np.int64), flat(ds.x_test[te]), ds.y_test[te].astype(np.int64)


def pct(v):
    return f"{100.0 * v:5.1f}%"


def main():
    N_TRAIN, N_TEST, WIDTH = 2000, 2000, 256
    SIZES = [784, WIDTH, WIDTH, WIDTH, 10]
    EPOCHS, PRE_EPOCHS, L1 = 10, 5, 0.001
    LR, PRE_LR = 0.1, 0.01          # constant rates for all three units, from the paper's set {0.1, 0.01, 0.001, 0.0001}
    PAPER = {("tanh", False): 1.57, ("softplus", False): 1.77, ("rectifier", False): 1.43,
             ("tanh", True): 1.16, ("softplus", True): 1.17, ("rectifier", True): 1.20}
    x_train, y_train, x_test, y_test = load_mnist(N_TRAIN, N_TEST, seed=0)

    # ---- 1. The three units ----
    print("[1] the three hidden units at a few total inputs a")
    a = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    print("    a          " + " ".join(f"{v:6.1f}" for v in a))
    for kind in ("tanh", "softplus", "rectifier"):
        h, dh = activate(a, kind)
        print(f"    {kind:10s} " + " ".join(f"{v:6.3f}" for v in h) + "   slope " + " ".join(f"{v:5.2f}" for v in dh))

    # ---- 2. Sparsity before training ----
    print(f"\n[2] networks {SIZES[0]}-{WIDTH}-{WIDTH}-{WIDTH}-10 at initialisation (uniform weights, same draw for all three)")
    for kind in ("tanh", "softplus", "rectifier"):
        p = init_mlp(SIZES, kind, np.random.default_rng(1))
        sp = hidden_sparsity(p, x_test, kind)
        print(f"    {kind:10s} exact zeros per hidden layer: " + "  ".join(pct(v) for v in sp))
    print("    the paper: about 50% of rectifier outputs are exact zeros after a uniform initialisation")

    # ---- 3. The paper's comparison ----
    print(f"\n[3] MNIST subset: {N_TRAIN} training digits, {N_TEST} test digits")
    print(f"    the paper: 3 hidden layers of 1000 units and 50,000 training digits; here {WIDTH} units per layer and a")
    print("      small subset with few epochs, to fit the time limit of a CPU run, so every error is several times larger")
    print(f"    supervised: softmax + negative log-likelihood, mini-batches of 10, constant rate {LR}, {EPOCHS} epochs")
    print(f"    pre-training: denoising auto-encoders, masking noise 0.25, mini-batches of 10, constant rate {PRE_LR}, {PRE_EPOCHS} epochs per layer")
    print("    both rates were picked once on 2000 held-out training digits (the paper picked the pre-training rate")
    print("      by the lowest reconstruction error, which here chose 0.1 for tanh and gave it a worse classifier)")
    print(f"    rectifier networks: half of each layer negated, L1 penalty {L1} on the activations in both phases")
    print("\n    unit        pre-training   test error   (paper, MNIST)   exact zeros")
    results, nets = {}, {}
    for pre in (False, True):
        for kind in ("tanh", "softplus", "rectifier"):
            p = init_mlp(SIZES, kind, np.random.default_rng(1))
            l1 = L1 if kind == "rectifier" else 0.0
            if pre:
                pretrain_stack(p, x_train, kind, PRE_LR, PRE_EPOCHS, p=0.25, l1=l1, seed=2)
            train_supervised(p, x_train, y_train, kind, LR, EPOCHS, l1=l1, seed=3)
            err = error_rate(p, x_test, y_test, kind)
            sp = float(np.mean(hidden_sparsity(p, x_test, kind)))
            results[(kind, pre)] = err
            nets[(kind, pre)] = p
            print(f"    {kind:10s}  {'with' if pre else 'without':12s}  {pct(err):>10s}   ({PAPER[(kind, pre)]:.2f}%)          {pct(sp)}")
    best_pre = min(("tanh", "softplus", "rectifier"), key=lambda k: results[(k, True)])
    print(f"\n    without pre-training, the rectifier network beats tanh and softplus: "
          f"{results[('rectifier', False)] < min(results[('tanh', False)], results[('softplus', False)])}")
    for kind in ("tanh", "softplus", "rectifier"):
        change = results[(kind, False)] - results[(kind, True)]
        print(f"    pre-training changes the {kind:9s} test error by {-100.0 * change + 0.0:+5.1f} points")
    print("    the paper: -0.41 for tanh, -0.60 for softplus, -0.23 for the rectifier (\"almost no improvement\")")
    print(f"    the rectifier without pre-training {pct(results[('rectifier', False)])} vs the best pre-trained network "
          f"{pct(results[(best_pre, True)])} ({best_pre}); the paper: 1.43% vs 1.16% (tanh)")

    # ---- 4. Sparsity with and without the L1 penalty ----
    print("\n[4] exact zeros of the rectifier network without pre-training, per hidden layer, by L1 penalty")
    for l1 in (0.0, L1, 0.01):
        if l1 == L1:
            p = nets[("rectifier", False)]
        else:
            p = init_mlp(SIZES, "rectifier", np.random.default_rng(1))
            train_supervised(p, x_train, y_train, "rectifier", LR, EPOCHS, l1=l1, seed=3)
        sp = hidden_sparsity(p, x_test, "rectifier")
        print(f"    L1 {l1:<6}  layers " + "  ".join(pct(v) for v in sp) + f"   average {pct(float(np.mean(sp)))}"
              f"   test error {pct(error_rate(p, x_test, y_test, 'rectifier'))}")
    print("    the paper: 83.4% average exact sparsity on MNIST; error flat up to about 85% zeros, worse beyond")

    # ---- 5. One digit's linear model ----
    p = nets[("rectifier", False)]
    x = x_test[0]
    A, c = linear_piece(p, x)
    logits, cache = mlp_forward(p, x[None, :], "rectifier")
    print(f"\n[5] the trained rectifier network on one test digit (label {int(y_test[0])})")
    print("    active units per hidden layer: " + ", ".join(f"{int((a > 0).sum())} of {WIDTH}" for a in cache["a"]))
    print(f"    x @ A + c equals the network's logits: {bool(np.allclose(x @ A + c, logits[0], atol=1e-9))}")
    print(f"    the linear model's answer: {int((x @ A + c).argmax())}")
    _, full = mlp_forward(p, x_test[:500], "rectifier")
    patterns = {tuple(np.concatenate([(a[j] > 0) for a in full["a"]]).tolist()) for j in range(500)}
    print(f"    distinct sets of active units among 500 test digits: {len(patterns)}")

    # ---- 6. Rescaling ----
    alphas = [4.0, 0.5, 2.0, 0.25]
    q = rescale_layers(p, alphas)
    zp, _ = mlp_forward(p, x_test, "rectifier")
    zq, _ = mlp_forward(q, x_test, "rectifier")
    print(f"\n[6] rescaling the layers by {alphas} (product 1)")
    print("    largest weight per layer before: " + "  ".join(f"{np.abs(w).max():.3f}" for w in p["W"]))
    print("    largest weight per layer after:  " + "  ".join(f"{np.abs(w).max():.3f}" for w in q["W"]))
    print(f"    same logits on every test digit: {bool(np.allclose(zp, zq))}; same test error: "
          f"{error_rate(q, x_test, y_test, 'rectifier') == error_rate(p, x_test, y_test, 'rectifier')}")
    t = nets[("tanh", False)]
    tq = rescale_layers(t, alphas)
    print(f"    the same rescaling of the trained tanh network: test error {pct(error_rate(t, x_test, y_test, 'tanh'))} "
          f"becomes {pct(error_rate(tq, x_test, y_test, 'tanh'))}")


if __name__ == "__main__":
    main()

