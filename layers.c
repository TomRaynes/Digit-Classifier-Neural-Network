#include "cnn.h"

#define ADAM_B1 0.9
#define ADAM_B2 0.999
#define ADAM_EPS 1e-8

// He-style uniform init: limit = sqrt(6 / fan_in), suited to ReLU layers.
static void he_init(double* w, int n, int fanIn) {
    double limit = sqrt(6.0 / fanIn);
    for (int i = 0; i < n; i++) {
        double u = (double) rand() / RAND_MAX * 2.0 - 1.0;  // [-1, 1]
        w[i] = u * limit;
    }
}

static double* zeros(int n) {
    double* p = calloc(n, sizeof(double));
    if (p == NULL) {
        printf("Failed to allocate parameter buffer\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

// Adam update for one parameter array. t is the 1-based step count.
static void adam_update(double* w, double* m1, double* m2, const double* g,
                        int n, double lr, int t) {
    double bc1 = 1.0 - pow(ADAM_B1, t);
    double bc2 = 1.0 - pow(ADAM_B2, t);
    for (int i = 0; i < n; i++) {
        m1[i] = ADAM_B1 * m1[i] + (1.0 - ADAM_B1) * g[i];
        m2[i] = ADAM_B2 * m2[i] + (1.0 - ADAM_B2) * g[i] * g[i];
        double mhat = m1[i] / bc1;
        double vhat = m2[i] / bc2;
        w[i] -= lr * mhat / (sqrt(vhat) + ADAM_EPS);
    }
}

// ----- Convolution (stride 1, 'same' padding) ------------------------------

int conv_wn(const ConvLayer* L) {
    return L->outC * L->inC * L->kH * L->kW;
}

ConvLayer* conv_new(int inC, int outC, int k, int pad) {
    ConvLayer* L = malloc(sizeof(ConvLayer));
    L->inC = inC;
    L->outC = outC;
    L->kH = k;
    L->kW = k;
    L->pad = pad;

    int wn = outC * inC * k * k;
    L->weights = zeros(wn);
    L->m1W = zeros(wn);
    L->m2W = zeros(wn);
    L->biases = zeros(outC);
    L->m1b = zeros(outC);
    L->m2b = zeros(outC);

    he_init(L->weights, wn, inC * k * k);
    return L;
}

void conv_free(ConvLayer* L) {
    free(L->weights); free(L->m1W); free(L->m2W);
    free(L->biases);  free(L->m1b); free(L->m2b);
    free(L);
}

// out[oc][oy][ox] = bias[oc] + sum_{ic,ky,kx} W * in[ic][oy+ky-pad][ox+kx-pad]
Tensor* conv_forward(ConvLayer* L, const Tensor* in) {
    int H = in->height, W = in->width;
    Tensor* out = tensor_new(L->outC, H, W);

    for (int oc = 0; oc < L->outC; oc++) {
        for (int oy = 0; oy < H; oy++) {
            for (int ox = 0; ox < W; ox++) {
                double sum = L->biases[oc];
                for (int ic = 0; ic < L->inC; ic++) {
                    for (int ky = 0; ky < L->kH; ky++) {
                        int iy = oy + ky - L->pad;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < L->kW; kx++) {
                            int ix = ox + kx - L->pad;
                            if (ix < 0 || ix >= W) continue;
                            int widx = ((oc * L->inC + ic) * L->kH + ky) * L->kW + kx;
                            sum += L->weights[widx] * in->data[(ic * H + iy) * W + ix];
                        }
                    }
                }
                out->data[(oc * H + oy) * W + ox] = sum;
            }
        }
    }
    return out;
}

// Accumulates into the caller-supplied dW/db; returns gradient w.r.t. the input.
Tensor* conv_backward(ConvLayer* L, const Tensor* in, const Tensor* dOut,
                      double* dW, double* db) {
    int H = in->height, W = in->width;
    Tensor* dIn = tensor_new(in->channels, H, W);  // zeroed

    for (int oc = 0; oc < L->outC; oc++) {
        for (int oy = 0; oy < H; oy++) {
            for (int ox = 0; ox < W; ox++) {
                double g = dOut->data[(oc * H + oy) * W + ox];
                db[oc] += g;
                for (int ic = 0; ic < L->inC; ic++) {
                    for (int ky = 0; ky < L->kH; ky++) {
                        int iy = oy + ky - L->pad;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < L->kW; kx++) {
                            int ix = ox + kx - L->pad;
                            if (ix < 0 || ix >= W) continue;
                            int widx = ((oc * L->inC + ic) * L->kH + ky) * L->kW + kx;
                            int xidx = (ic * H + iy) * W + ix;
                            dW[widx] += g * in->data[xidx];
                            dIn->data[xidx] += g * L->weights[widx];
                        }
                    }
                }
            }
        }
    }
    return dIn;
}

void conv_step(ConvLayer* L, const double* dW, const double* db,
               double lr, int t) {
    adam_update(L->weights, L->m1W, L->m2W, dW, conv_wn(L), lr, t);
    adam_update(L->biases, L->m1b, L->m2b, db, L->outC, lr, t);
}

// ----- Dense / fully connected ---------------------------------------------

int dense_wn(const DenseLayer* L) {
    return L->outSize * L->inSize;
}

DenseLayer* dense_new(int inSize, int outSize) {
    DenseLayer* L = malloc(sizeof(DenseLayer));
    L->inSize = inSize;
    L->outSize = outSize;

    int wn = outSize * inSize;
    L->weights = zeros(wn);
    L->m1W = zeros(wn);
    L->m2W = zeros(wn);
    L->biases = zeros(outSize);
    L->m1b = zeros(outSize);
    L->m2b = zeros(outSize);

    he_init(L->weights, wn, inSize);
    return L;
}

void dense_free(DenseLayer* L) {
    free(L->weights); free(L->m1W); free(L->m2W);
    free(L->biases);  free(L->m1b); free(L->m2b);
    free(L);
}

double* dense_forward(DenseLayer* L, const double* in) {
    double* out = malloc(L->outSize * sizeof(double));
    for (int o = 0; o < L->outSize; o++) {
        double s = L->biases[o];
        const double* row = &L->weights[o * L->inSize];
        for (int f = 0; f < L->inSize; f++) {
            s += row[f] * in[f];
        }
        out[o] = s;
    }
    return out;
}

double* dense_backward(DenseLayer* L, const double* in, const double* dOut,
                       double* dW, double* db) {
    double* dIn = calloc(L->inSize, sizeof(double));
    for (int o = 0; o < L->outSize; o++) {
        double g = dOut[o];
        db[o] += g;
        double* dRow = &dW[o * L->inSize];
        const double* wRow = &L->weights[o * L->inSize];
        for (int f = 0; f < L->inSize; f++) {
            dRow[f] += g * in[f];
            dIn[f] += g * wRow[f];
        }
    }
    return dIn;
}

void dense_step(DenseLayer* L, const double* dW, const double* db,
                double lr, int t) {
    adam_update(L->weights, L->m1W, L->m2W, dW, dense_wn(L), lr, t);
    adam_update(L->biases, L->m1b, L->m2b, db, L->outSize, lr, t);
}

// ----- Activations & pooling -----------------------------------------------

void relu_forward_inplace(Tensor* t) {
    int n = t->channels * t->height * t->width;
    for (int i = 0; i < n; i++) {
        if (t->data[i] < 0) t->data[i] = 0;
    }
}

// postRelu is the forward activation; ReLU'(z) > 0 exactly where postRelu > 0.
void relu_backward_inplace(Tensor* dOut, const Tensor* postRelu) {
    int n = dOut->channels * dOut->height * dOut->width;
    for (int i = 0; i < n; i++) {
        if (postRelu->data[i] <= 0) dOut->data[i] = 0;
    }
}

// 2x2, stride 2. argmax[outCell] holds the source index into `in` that won,
// so the backward pass can route the gradient there.
Tensor* maxpool_forward(const Tensor* in, int* argmax) {
    int C = in->channels, H = in->height, W = in->width;
    int OH = H / 2, OW = W / 2;
    Tensor* out = tensor_new(C, OH, OW);

    for (int c = 0; c < C; c++) {
        for (int oy = 0; oy < OH; oy++) {
            for (int ox = 0; ox < OW; ox++) {
                int best = -1;
                double bestv = -INFINITY;
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        int iy = oy * 2 + dy, ix = ox * 2 + dx;
                        int sidx = (c * H + iy) * W + ix;
                        if (in->data[sidx] > bestv) {
                            bestv = in->data[sidx];
                            best = sidx;
                        }
                    }
                }
                int oidx = (c * OH + oy) * OW + ox;
                out->data[oidx] = bestv;
                argmax[oidx] = best;
            }
        }
    }
    return out;
}

Tensor* maxpool_backward(const Tensor* dOut, const int* argmax,
                         int channels, int height, int width) {
    Tensor* dIn = tensor_new(channels, height, width);  // zeroed
    int OH = height / 2, OW = width / 2;
    for (int c = 0; c < channels; c++) {
        for (int oy = 0; oy < OH; oy++) {
            for (int ox = 0; ox < OW; ox++) {
                int oidx = (c * OH + oy) * OW + ox;
                dIn->data[argmax[oidx]] += dOut->data[oidx];
            }
        }
    }
    return dIn;
}

void softmax_inplace(double* v, int n) {
    double maxv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > maxv) maxv = v[i];
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
        v[i] = exp(v[i] - maxv);
        sum += v[i];
    }
    for (int i = 0; i < n; i++) {
        v[i] /= sum;
    }
}
