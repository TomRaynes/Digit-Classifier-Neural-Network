#include "cnn.h"
#include <string.h>

// 1x28x28 -> conv1(1->32) -> pool -> conv2(32->64) -> pool
//         -> 64*7*7=3136 -> fc1 128 -> ReLU -> fc2 10 -> softmax
#define CONV1_OUT 32
#define CONV2_OUT 64
#define FC_HIDDEN 128
#define NUM_CLASSES 10
#define FLAT_SIZE (CONV2_OUT * 7 * 7)

CNN* cnn_new(void) {
    CNN* net = malloc(sizeof(CNN));
    net->conv1 = conv_new(1, CONV1_OUT, 3, 1);
    net->conv2 = conv_new(CONV1_OUT, CONV2_OUT, 3, 1);
    net->fc1 = dense_new(FLAT_SIZE, FC_HIDDEN);
    net->fc2 = dense_new(FC_HIDDEN, NUM_CLASSES);
    return net;
}

void cnn_free(CNN* net) {
    conv_free(net->conv1);
    conv_free(net->conv2);
    dense_free(net->fc1);
    dense_free(net->fc2);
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

    // Hidden dense layer with ReLU.
    double* h1 = dense_forward(net->fc1, a->p2->data);
    for (int i = 0; i < net->fc1->outSize; i++) {
        if (h1[i] < 0) h1[i] = 0;
    }
    a->h1 = h1;

    // Output dense layer + softmax.
    a->probs = dense_forward(net->fc2, h1);
    softmax_inplace(a->probs, net->fc2->outSize);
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
    free(a->h1);
    free(a->probs);
    free(a);
}

// Accumulates gradients into g (reads, never writes, the model parameters), so
// many workers can run this concurrently into their own g. Call cnn_step() once
// per batch after reducing/averaging the per-worker grads.
void cnn_backward(CNN* net, Activations* a, int target, Grads* g) {
    int K = net->fc2->outSize;

    // Softmax + cross-entropy: dLoss/dLogits = probs - oneHot(target).
    double* dLogits = malloc(K * sizeof(double));
    for (int i = 0; i < K; i++) {
        dLogits[i] = a->probs[i] - (i == target ? 1.0 : 0.0);
    }

    // fc2 backward -> gradient w.r.t. h1.
    double* dh1 = dense_backward(net->fc2, a->h1, dLogits, g->fc2_dW, g->fc2_db);
    free(dLogits);

    // ReLU backward through the hidden layer (h1 > 0 marks live units).
    for (int i = 0; i < net->fc1->outSize; i++) {
        if (a->h1[i] <= 0) dh1[i] = 0;
    }

    // fc1 backward -> gradient w.r.t. the flattened pool2.
    double* dFlat = dense_backward(net->fc1, a->p2->data, dh1, g->fc1_dW, g->fc1_db);
    free(dh1);

    // Reshape the flat gradient back to pool2's tensor shape.
    Tensor* dp2 = tensor_new(a->p2->channels, a->p2->height, a->p2->width);
    int p2n = a->p2->channels * a->p2->height * a->p2->width;
    memcpy(dp2->data, dFlat, p2n * sizeof(double));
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

// One Adam step for every layer from the reduced, averaged batch gradients.
void cnn_step(CNN* net, const Grads* g, double lr, int t) {
    conv_step(net->conv1, g->c1_dW, g->c1_db, lr, t);
    conv_step(net->conv2, g->c2_dW, g->c2_db, lr, t);
    dense_step(net->fc1, g->fc1_dW, g->fc1_db, lr, t);
    dense_step(net->fc2, g->fc2_dW, g->fc2_db, lr, t);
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
    g->fc1_dW = calloc(dense_wn(net->fc1), sizeof(double));
    g->fc1_db = calloc(net->fc1->outSize, sizeof(double));
    g->fc2_dW = calloc(dense_wn(net->fc2), sizeof(double));
    g->fc2_db = calloc(net->fc2->outSize, sizeof(double));
    return g;
}

void grads_free(Grads* g) {
    free(g->c1_dW);  free(g->c1_db);
    free(g->c2_dW);  free(g->c2_db);
    free(g->fc1_dW); free(g->fc1_db);
    free(g->fc2_dW); free(g->fc2_db);
    free(g);
}

void grads_zero(const CNN* net, Grads* g) {
    memset(g->c1_dW, 0, conv_wn(net->conv1) * sizeof(double));
    memset(g->c1_db, 0, net->conv1->outC * sizeof(double));
    memset(g->c2_dW, 0, conv_wn(net->conv2) * sizeof(double));
    memset(g->c2_db, 0, net->conv2->outC * sizeof(double));
    memset(g->fc1_dW, 0, dense_wn(net->fc1) * sizeof(double));
    memset(g->fc1_db, 0, net->fc1->outSize * sizeof(double));
    memset(g->fc2_dW, 0, dense_wn(net->fc2) * sizeof(double));
    memset(g->fc2_db, 0, net->fc2->outSize * sizeof(double));
}

static void add_into(double* dst, const double* src, int n) {
    for (int i = 0; i < n; i++) dst[i] += src[i];
}

void grads_add(const CNN* net, Grads* dst, const Grads* src) {
    add_into(dst->c1_dW, src->c1_dW, conv_wn(net->conv1));
    add_into(dst->c1_db, src->c1_db, net->conv1->outC);
    add_into(dst->c2_dW, src->c2_dW, conv_wn(net->conv2));
    add_into(dst->c2_db, src->c2_db, net->conv2->outC);
    add_into(dst->fc1_dW, src->fc1_dW, dense_wn(net->fc1));
    add_into(dst->fc1_db, src->fc1_db, net->fc1->outSize);
    add_into(dst->fc2_dW, src->fc2_dW, dense_wn(net->fc2));
    add_into(dst->fc2_db, src->fc2_db, net->fc2->outSize);
}

static void scale_arr(double* a, int n, double s) {
    for (int i = 0; i < n; i++) a[i] *= s;
}

void grads_scale(const CNN* net, Grads* g, double s) {
    scale_arr(g->c1_dW, conv_wn(net->conv1), s);
    scale_arr(g->c1_db, net->conv1->outC, s);
    scale_arr(g->c2_dW, conv_wn(net->conv2), s);
    scale_arr(g->c2_db, net->conv2->outC, s);
    scale_arr(g->fc1_dW, dense_wn(net->fc1), s);
    scale_arr(g->fc1_db, net->fc1->outSize, s);
    scale_arr(g->fc2_dW, dense_wn(net->fc2), s);
    scale_arr(g->fc2_db, net->fc2->outSize, s);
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
    write_block(fp, net->conv1->weights, conv_wn(net->conv1));
    write_block(fp, net->conv1->biases, net->conv1->outC);
    write_block(fp, net->conv2->weights, conv_wn(net->conv2));
    write_block(fp, net->conv2->biases, net->conv2->outC);
    write_block(fp, net->fc1->weights, dense_wn(net->fc1));
    write_block(fp, net->fc1->biases, net->fc1->outSize);
    write_block(fp, net->fc2->weights, dense_wn(net->fc2));
    write_block(fp, net->fc2->biases, net->fc2->outSize);
    fclose(fp);
}

void cnn_load(CNN* net, const char* path) {
    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        printf("Failed to open %s\n", path);
        exit(EXIT_FAILURE);
    }
    read_block(fp, net->conv1->weights, conv_wn(net->conv1));
    read_block(fp, net->conv1->biases, net->conv1->outC);
    read_block(fp, net->conv2->weights, conv_wn(net->conv2));
    read_block(fp, net->conv2->biases, net->conv2->outC);
    read_block(fp, net->fc1->weights, dense_wn(net->fc1));
    read_block(fp, net->fc1->biases, net->fc1->outSize);
    read_block(fp, net->fc2->weights, dense_wn(net->fc2));
    read_block(fp, net->fc2->biases, net->fc2->outSize);
    fclose(fp);
}
