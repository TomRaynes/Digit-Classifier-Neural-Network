#pragma once

#include "nn.h"

// ---------------------------------------------------------------------------
// A small convolutional network for MNIST, written from scratch in C.
//
//   input 1x28x28
//     -> conv1 (3x3, 1->8,  same padding) -> ReLU -> maxpool 2x2  (8x14x14)
//     -> conv2 (3x3, 8->16, same padding) -> ReLU -> maxpool 2x2  (16x7x7)
//     -> flatten (784) -> dense (784->10) -> softmax
//
// The convolutions give the translation tolerance a fully-connected net lacks,
// and the training loop augments each sample with a random affine transform so
// the model sees many stroke positions/sizes/rotations rather than only the
// centred, size-normalised MNIST canonical form.
// ---------------------------------------------------------------------------

#define CNN_WEIGHTS_PATH "cnn.weights"

typedef struct {
    int channels, height, width;
    double* data;            // channels * height * width, row-major
} Tensor;

typedef struct {
    int inC, outC, kH, kW, pad;
    double* weights;         // outC * inC * kH * kW
    double* biases;          // outC
    double* dW;              // gradient accumulators, same shapes
    double* db;
    double* vW;              // momentum velocities, same shapes
    double* vb;
} ConvLayer;

typedef struct {
    int inSize, outSize;
    double* weights;         // outSize * inSize
    double* biases;          // outSize
    double* dW;
    double* db;
    double* vW;
    double* vb;
} DenseLayer;

typedef struct {
    ConvLayer* conv1;
    ConvLayer* conv2;
    DenseLayer* fc;
} CNN;

// Activations cached during the forward pass, consumed by the backward pass.
typedef struct {
    Tensor* x;               // input (borrowed, not freed here)
    Tensor* z1;              // conv1 output, post-ReLU
    int*    p1_arg;          // pool1 argmax: source index into z1 per output cell
    Tensor* p1;              // pool1 output
    Tensor* z2;              // conv2 output, post-ReLU
    int*    p2_arg;          // pool2 argmax: source index into z2 per output cell
    Tensor* p2;              // pool2 output (also the flattened dense input)
    double* probs;           // softmax output, length 10
} Activations;

// Tensor helpers (tensor.c)
Tensor* tensor_new(int channels, int height, int width);   // zero-initialised
void    tensor_free(Tensor* t);

// Layer primitives (layers.c)
ConvLayer*  conv_new(int inC, int outC, int k, int pad);
void        conv_free(ConvLayer* L);
Tensor*     conv_forward(ConvLayer* L, const Tensor* in);
Tensor*     conv_backward(ConvLayer* L, const Tensor* in, const Tensor* dOut);
void        conv_step(ConvLayer* L, double lr, double momentum);

DenseLayer* dense_new(int inSize, int outSize);
void        dense_free(DenseLayer* L);
double*     dense_forward(DenseLayer* L, const double* in);
double*     dense_backward(DenseLayer* L, const double* in, const double* dOut);
void        dense_step(DenseLayer* L, double lr, double momentum);

void    relu_forward_inplace(Tensor* t);
void    relu_backward_inplace(Tensor* dOut, const Tensor* postRelu);
Tensor* maxpool_forward(const Tensor* in, int* argmax);
Tensor* maxpool_backward(const Tensor* dOut, const int* argmax,
                         int channels, int height, int width);
void    softmax_inplace(double* v, int n);

// Network (cnn.c)
CNN*         cnn_new(void);
void         cnn_free(CNN* net);
Activations* cnn_forward(CNN* net, Tensor* x);
void         activations_free(Activations* a);
void         cnn_backward(CNN* net, Activations* a, int target);  // accumulate grads
void         cnn_step(CNN* net, double lr, double momentum);      // apply + reset grads
int          cnn_predict(const Activations* a);     // argmax of probs
void         cnn_save(const CNN* net, const char* path);
void         cnn_load(CNN* net, const char* path);

// Augmentation (augment.c)
// Build a normalised 1xHxW input tensor from a raw MNIST image. When augment
// is non-zero a random rotation/scale/translation is applied.
Tensor* image_to_input(const unsigned char* img, int H, int W, int augment);
