#include "cnn.h"

// 1x28x28 -> conv1(1->8) -> pool -> conv2(8->16) -> pool -> 16*7*7=784 -> fc 10
#define CONV1_OUT 8
#define CONV2_OUT 16
#define NUM_CLASSES 10

CNN* cnn_new(void) {
    CNN* net = malloc(sizeof(CNN));
    net->conv1 = conv_new(1, CONV1_OUT, 3, 1);
    net->conv2 = conv_new(CONV1_OUT, CONV2_OUT, 3, 1);
    net->fc = dense_new(CONV2_OUT * 7 * 7, NUM_CLASSES);
    return net;
}

void cnn_free(CNN* net) {
    conv_free(net->conv1);
    conv_free(net->conv2);
    dense_free(net->fc);
    free(net);
}

Activations* cnn_forward(CNN* net, Tensor* x) {
    Activations* a = malloc(sizeof(Activations));
    a->x = x;

    Tensor* c1 = conv_forward(net->conv1, x);
    relu_forward_inplace(c1);
    a->z1 = c1;

    int p1n = c1->channels * (c1->height / 2) * (c1->width / 2);
    a->p1_arg = malloc(p1n * sizeof(int));
    a->p1 = maxpool_forward(c1, a->p1_arg);

    Tensor* c2 = conv_forward(net->conv2, a->p1);
    relu_forward_inplace(c2);
    a->z2 = c2;

    int p2n = c2->channels * (c2->height / 2) * (c2->width / 2);
    a->p2_arg = malloc(p2n * sizeof(int));
    a->p2 = maxpool_forward(c2, a->p2_arg);

    a->probs = dense_forward(net->fc, a->p2->data);  // logits, then softmax
    softmax_inplace(a->probs, net->fc->outSize);
    return a;
}

void activations_free(Activations* a) {
    // a->x is borrowed from the caller and freed there.
    tensor_free(a->z1);
    tensor_free(a->p1);
    tensor_free(a->z2);
    tensor_free(a->p2);
    free(a->p1_arg);
    free(a->p2_arg);
    free(a->probs);
    free(a);
}

// Accumulates gradients into each layer's dW/db. Call cnn_step() after a batch
// to apply the averaged update.
void cnn_backward(CNN* net, Activations* a, int target) {
    int K = net->fc->outSize;

    // Softmax + cross-entropy: dLoss/dLogits = probs - oneHot(target).
    double* dLogits = malloc(K * sizeof(double));
    for (int i = 0; i < K; i++) {
        dLogits[i] = a->probs[i] - (i == target ? 1.0 : 0.0);
    }

    double* dFlat = dense_backward(net->fc, a->p2->data, dLogits);
    free(dLogits);

    // Reshape the flat dense-input gradient back to pool2's tensor shape.
    Tensor* dp2 = tensor_new(a->p2->channels, a->p2->height, a->p2->width);
    int p2n = a->p2->channels * a->p2->height * a->p2->width;
    for (int i = 0; i < p2n; i++) dp2->data[i] = dFlat[i];
    free(dFlat);

    Tensor* dc2 = maxpool_backward(dp2, a->p2_arg,
                                   a->z2->channels, a->z2->height, a->z2->width);
    relu_backward_inplace(dc2, a->z2);
    Tensor* dp1 = conv_backward(net->conv2, a->p1, dc2);

    Tensor* dc1 = maxpool_backward(dp1, a->p1_arg,
                                   a->z1->channels, a->z1->height, a->z1->width);
    relu_backward_inplace(dc1, a->z1);
    Tensor* dx = conv_backward(net->conv1, a->x, dc1);  // dx unused, drives conv1 grads

    tensor_free(dp2);
    tensor_free(dc2);
    tensor_free(dp1);
    tensor_free(dc1);
    tensor_free(dx);
}

// Momentum-SGD update for every layer; the *_step helpers also zero the
// gradient accumulators ready for the next batch.
void cnn_step(CNN* net, double lr, double momentum) {
    conv_step(net->conv1, lr, momentum);
    conv_step(net->conv2, lr, momentum);
    dense_step(net->fc, lr, momentum);
}

int cnn_predict(const Activations* a) {
    int best = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (a->probs[i] > a->probs[best]) best = i;
    }
    return best;
}

static void write_block(FILE* fp, const double* data, int n) {
    fwrite(data, sizeof(double), n, fp);
}

static void read_block(FILE* fp, double* data, int n) {
    if (fread(data, sizeof(double), n, fp) != (size_t) n) {
        printf("Unexpected end of weights file\n");
        exit(EXIT_FAILURE);
    }
}

void cnn_save(const CNN* net, const char* path) {
    FILE* fp = fopen(path, "wb");
    if (fp == NULL) {
        printf("Failed to open %s for writing\n", path);
        exit(EXIT_FAILURE);
    }
    ConvLayer* c1 = net->conv1;
    ConvLayer* c2 = net->conv2;
    DenseLayer* fc = net->fc;
    write_block(fp, c1->weights, c1->outC * c1->inC * c1->kH * c1->kW);
    write_block(fp, c1->biases, c1->outC);
    write_block(fp, c2->weights, c2->outC * c2->inC * c2->kH * c2->kW);
    write_block(fp, c2->biases, c2->outC);
    write_block(fp, fc->weights, fc->outSize * fc->inSize);
    write_block(fp, fc->biases, fc->outSize);
    fclose(fp);
}

void cnn_load(CNN* net, const char* path) {
    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        printf("Failed to open %s\n", path);
        exit(EXIT_FAILURE);
    }
    ConvLayer* c1 = net->conv1;
    ConvLayer* c2 = net->conv2;
    DenseLayer* fc = net->fc;
    read_block(fp, c1->weights, c1->outC * c1->inC * c1->kH * c1->kW);
    read_block(fp, c1->biases, c1->outC);
    read_block(fp, c2->weights, c2->outC * c2->inC * c2->kH * c2->kW);
    read_block(fp, c2->biases, c2->outC);
    read_block(fp, fc->weights, fc->outSize * fc->inSize);
    read_block(fp, fc->biases, fc->outSize);
    fclose(fp);
}
