#include "cnn.h"
#include <string.h>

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

// Accumulates gradients into g (reads, never writes, the model parameters), so
// many workers can run this concurrently into their own g. Call cnn_step() once
// per batch after reducing the per-worker grads.
void cnn_backward(CNN* net, Activations* a, int target, Grads* g) {
    int K = net->fc->outSize;

    // Softmax + cross-entropy: dLoss/dLogits = probs - oneHot(target).
    double* dLogits = malloc(K * sizeof(double));
    for (int i = 0; i < K; i++) {
        dLogits[i] = a->probs[i] - (i == target ? 1.0 : 0.0);
    }

    double* dFlat = dense_backward(net->fc, a->p2->data, dLogits, g->fc_dW, g->fc_db);
    free(dLogits);

    // Reshape the flat dense-input gradient back to pool2's tensor shape.
    Tensor* dp2 = tensor_new(a->p2->channels, a->p2->height, a->p2->width);
    int p2n = a->p2->channels * a->p2->height * a->p2->width;
    for (int i = 0; i < p2n; i++) dp2->data[i] = dFlat[i];
    free(dFlat);

    Tensor* dc2 = maxpool_backward(dp2, a->p2_arg,
                                   a->z2->channels, a->z2->height, a->z2->width);
    relu_backward_inplace(dc2, a->z2);
    Tensor* dp1 = conv_backward(net->conv2, a->p1, dc2, g->c2_dW, g->c2_db);

    Tensor* dc1 = maxpool_backward(dp1, a->p1_arg,
                                   a->z1->channels, a->z1->height, a->z1->width);
    relu_backward_inplace(dc1, a->z1);
    Tensor* dx = conv_backward(net->conv1, a->x, dc1, g->c1_dW, g->c1_db);  // dx unused

    tensor_free(dp2);
    tensor_free(dc2);
    tensor_free(dp1);
    tensor_free(dc1);
    tensor_free(dx);
}

// Momentum-SGD update for every layer from the reduced batch gradients.
void cnn_step(CNN* net, const Grads* g, double lr, double momentum) {
    conv_step(net->conv1, g->c1_dW, g->c1_db, lr, momentum);
    conv_step(net->conv2, g->c2_dW, g->c2_db, lr, momentum);
    dense_step(net->fc, g->fc_dW, g->fc_db, lr, momentum);
}

int cnn_predict(const Activations* a) {
    int best = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (a->probs[i] > a->probs[best]) best = i;
    }
    return best;
}

// ----- Gradient accumulators -----------------------------------------------

Grads* grads_new(const CNN* net) {
    Grads* g = malloc(sizeof(Grads));
    g->c1_dW = calloc(conv_wn(net->conv1), sizeof(double));
    g->c1_db = calloc(net->conv1->outC, sizeof(double));
    g->c2_dW = calloc(conv_wn(net->conv2), sizeof(double));
    g->c2_db = calloc(net->conv2->outC, sizeof(double));
    g->fc_dW = calloc(dense_wn(net->fc), sizeof(double));
    g->fc_db = calloc(net->fc->outSize, sizeof(double));
    return g;
}

void grads_free(Grads* g) {
    free(g->c1_dW); free(g->c1_db);
    free(g->c2_dW); free(g->c2_db);
    free(g->fc_dW); free(g->fc_db);
    free(g);
}

void grads_zero(const CNN* net, Grads* g) {
    memset(g->c1_dW, 0, conv_wn(net->conv1) * sizeof(double));
    memset(g->c1_db, 0, net->conv1->outC * sizeof(double));
    memset(g->c2_dW, 0, conv_wn(net->conv2) * sizeof(double));
    memset(g->c2_db, 0, net->conv2->outC * sizeof(double));
    memset(g->fc_dW, 0, dense_wn(net->fc) * sizeof(double));
    memset(g->fc_db, 0, net->fc->outSize * sizeof(double));
}

static void add_into(double* dst, const double* src, int n) {
    for (int i = 0; i < n; i++) dst[i] += src[i];
}

void grads_add(const CNN* net, Grads* dst, const Grads* src) {
    add_into(dst->c1_dW, src->c1_dW, conv_wn(net->conv1));
    add_into(dst->c1_db, src->c1_db, net->conv1->outC);
    add_into(dst->c2_dW, src->c2_dW, conv_wn(net->conv2));
    add_into(dst->c2_db, src->c2_db, net->conv2->outC);
    add_into(dst->fc_dW, src->fc_dW, dense_wn(net->fc));
    add_into(dst->fc_db, src->fc_db, net->fc->outSize);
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
    write_block(fp, c1->weights, conv_wn(c1));
    write_block(fp, c1->biases, c1->outC);
    write_block(fp, c2->weights, conv_wn(c2));
    write_block(fp, c2->biases, c2->outC);
    write_block(fp, fc->weights, dense_wn(fc));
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
    read_block(fp, c1->weights, conv_wn(c1));
    read_block(fp, c1->biases, c1->outC);
    read_block(fp, c2->weights, conv_wn(c2));
    read_block(fp, c2->biases, c2->outC);
    read_block(fp, fc->weights, dense_wn(fc));
    read_block(fp, fc->biases, fc->outSize);
    fclose(fp);
}
