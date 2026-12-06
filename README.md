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

---

Built on Deep-ML.
