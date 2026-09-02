<h1 align="center">Digit Classifier</h1>

<p align="center">
  <em>A convolutional neural network written from scratch in C.<br>
  No ML framework, no autodiff, no BLAS — just libc and hand-derived calculus.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C-99-555555?style=flat-square" alt="C99">
  <img src="https://img.shields.io/badge/test%20accuracy-99.46%25-1f6f4a?style=flat-square" alt="99.46% test accuracy">
  <img src="https://img.shields.io/badge/dependencies-none-555555?style=flat-square" alt="No dependencies">
  <img src="https://img.shields.io/badge/parameters-421%2C642-555555?style=flat-square" alt="421,642 parameters">
</p>

---

Every part of this project is built up from first principles: the convolution and
its gradient, the Adam optimiser, the data augmentation pipeline, the MNIST binary
parser, and even the HTTP server that hosts the live demo. The only things it links
against are the C standard library, POSIX sockets, and Apple's `libdispatch` for
multithreading.

It classifies handwritten digits with **99.46% accuracy on the 10,000 MNIST test
images it never saw during training** — 54 mistakes out of 10,000.

<!-- Nice spot for a screenshot or GIF of the drawing demo:
     ![demo](web/demo.gif) -->

## Try it

The trained weights are committed, so the demo runs without training anything:

```sh
./run
```

That compiles the inference server and starts it. Open
**http://localhost:8080** and draw a digit — predictions appear the moment you lift
the mouse, alongside the full softmax distribution and a 28×28 preview of exactly
what the network is being shown.

<details>
<summary>Or build it by hand</summary>

```sh
cc -O3 -std=c99 serve.c cnn.c layers.c tensor.c -o serve -lm
./serve            # must be run from the repo root
```
</details>

## Architecture

```
                1 × 28 × 28          input image
                     │
      conv 3×3       │   1 → 32 channels, same padding            288 w
      ReLU           │
      maxpool 2×2    ▼
               32 × 14 × 14
                     │
      conv 3×3       │   32 → 64 channels, same padding        18,432 w
      ReLU           │
      maxpool 2×2    ▼
                64 × 7 × 7
                     │
      flatten        ▼
                   3,136
                     │
      dense          │   3,136 → 128                          401,408 w
      ReLU           ▼
                    128
                     │
      dense          │   128 → 10                               1,280 w
      softmax        ▼
                     10                P(digit = 0 … 9)
```

421,408 weights plus 234 biases — **421,642 parameters**, stored as raw
`double`s in `cnn.weights` (3.4 MB).

## Results

| | |
|---|---|
| Test accuracy | **99.46%** (9,946 / 10,000) |
| Test error | 54 images |
| Accuracy after a single epoch | 98.66% (validation) |
| Training throughput | ~2,200 images/sec (199 single-threaded — an 11× speedup) |
| Time per epoch | 24.9 s (50k train + 10k validation, 18 workers) |
| Full 30-epoch run | ~12 minutes |

Measured on an 18-core Apple Silicon machine. The test set is the standard MNIST
10k split, held out entirely from training; a further 10,000 training images are
held back as a validation set during the run.

## How it works

**Hand-derived backpropagation.** Each layer implements a `forward` and a
`backward`, and every gradient is worked out by hand — including the full
convolution gradient, which accumulates into the kernel weights while
simultaneously scattering the upstream gradient back across overlapping receptive
fields. Max-pooling caches the argmax of each window on the way forward so the
backward pass can route the gradient to exactly the pixel that won. The softmax
and cross-entropy gradients are fused into the clean `probs - onehot` form.

**Adam with a cosine schedule.** Every parameter carries first- and second-moment
estimates with proper bias correction. The learning rate follows a cosine anneal
from 1e-3 down to 5e-5 across the run, so early epochs move fast and later ones
settle. Weights use He-style uniform initialisation, scaled to each layer's fan-in
to suit ReLU.

**Data-parallel training.** Mini-batches are split across all available cores via
`libdispatch`. The trick that makes this contention-free: model weights are
strictly read-only during the parallel region, and each worker accumulates into its
own private gradient buffer. Once the batch finishes, the per-worker gradients are
reduced, averaged, and applied as a single Adam step — mathematically identical to
serial training, but **11× faster in wall-clock time** (199 images/sec on one core
versus ~2,200 across eighteen).

**Augmentation for real handwriting.** MNIST digits are size-normalised and
perfectly centred; digits drawn with a mouse are not. Every training sample is
therefore passed through a random affine transform — ±15° rotation, 0.85–1.15
scale, ±3px translation — resampled bilinearly through the *inverse* map so every
output pixel is well defined. This is what makes the browser demo hold up on
genuinely messy input.

**Matching the canonical form in the browser.** The demo doesn't just downscale
your drawing. It crops to the ink's bounding box, scales the digit into a 20-pixel
box, and positions it by centre of mass in a 28×28 frame — reproducing the
preprocessing used to build MNIST itself, so inference-time input matches what the
network trained on.

## Training from scratch

Training needs the MNIST IDX files at `training_data/train-images.idx3-ubyte` and
`training_data/train-labels.idx1-ubyte`. If you have the CSV distribution instead,
convert it:

```sh
cc -O2 -std=c99 csv_to_idx.c -o csv_to_idx
./csv_to_idx mnist_train.csv train-images.idx3-ubyte train-labels.idx1-ubyte
```

Then build and run the trainer:

```sh
cc -O3 -funroll-loops -std=c99 \
   train_cnn.c cnn.c layers.c tensor.c augment.c training_data.c -o train_cnn -lm
./train_cnn                # full run: 50k images, 30 epochs
./train_cnn 3000 3         # quick smoke test: 3k images, 3 epochs
```

A live single-line progress bar reports loss, running accuracy, throughput and ETA
during each epoch, collapsing to one summary line when the epoch ends:

```
Training on 50000 images, validating on 10000 (held out), 30 epochs, 18 workers
Epoch 1/30  done in  24.9s  lr 0.00100  loss 0.2816  train acc 91.14%  val acc 98.66%
```

> **Note:** `train_cnn` overwrites `cnn.weights` when it finishes, including on
> short smoke-test runs. Back up the trained weights first if you want to keep them.

There is also a CMake build (`cmake -B build && cmake --build build`) producing the
`train_cnn` and `serve` targets; `csv_to_idx` is a standalone tool and is compiled
directly as above.

## Repo map

| File | |
|---|---|
| `cnn.h` | Network definition and the full public API |
| `cnn.c` | Forward/backward composition, Adam step, gradient reduction, weight I/O |
| `layers.c` | Convolution, dense, ReLU, max-pool, softmax — forward, backward, and update |
| `tensor.c` | Minimal 3-D tensor type |
| `augment.c` | Random affine augmentation with bilinear inverse sampling |
| `train_cnn.c` | Training loop, parallel batching, LR schedule, validation, progress UI |
| `run` | Builds the server and launches the demo — `./run` |
| `serve.c` | Dependency-free HTTP server exposing the model |
| `web/index.html` | Canvas drawing UI, MNIST-style preprocessing, probability bars |
| `training_data.c` | MNIST IDX binary format parser |
| `csv_to_idx.c` | MNIST CSV → IDX converter |

## API

`serve` exposes two routes:

| | |
|---|---|
| `GET /` | The drawing interface |
| `POST /predict` | Body: JSON array of 784 floats in `[0,1]`. Returns `{"prediction":N,"probs":[...]}` |

```sh
curl -X POST --data-binary @digit.json http://localhost:8080/predict
# {"prediction":7,"probs":[0.000000,...,0.999999,0.000000,0.000000]}
```

## Notes

Training uses Apple's `libdispatch` (`<dispatch/dispatch.h>`) and so targets macOS
as written; swapping the two `dispatch_apply_f` call sites for pthreads or OpenMP
would make it portable. The inference server and the network itself are plain
C99 and POSIX.

The project began as a fully connected network with its own matrix and vector
maths (see the `main` branch) before growing into the convolutional model here.
