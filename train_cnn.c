#include "cnn.h"
#include <unistd.h>
#include <dispatch/dispatch.h>

#define EPOCHS 5
#define LEARNING_RATE 0.01
#define MOMENTUM 0.9
#define BATCH_SIZE 64           // samples per step, processed in parallel
#define VAL_SIZE 10000          // last samples held out for validation

static void shuffle(int* order, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
}

static int imin(int a, int b) { return a < b ? a : b; }

// ----- Parallel mini-batch ------------------------------------------------
// Each worker owns one Grads buffer and processes a contiguous slice of the
// batch. Workers only read shared weights, so there is no contention; the
// per-worker gradients are reduced afterwards on the main thread.

typedef struct {
    CNN* net;
    Images* images;
    Labels* labels;
    int* order;          // training visit order
    int base;            // start offset into order for this batch
    int batchLen;        // samples in this batch
    int numWorkers;
    Grads** grads;       // [numWorkers]
    double* lossOut;     // [numWorkers]
    int* correctOut;     // [numWorkers]
    int augment;
} BatchJob;

static void batch_worker(void* ctx, size_t w) {
    BatchJob* j = ctx;
    int s0 = (int) (w * j->batchLen / j->numWorkers);
    int s1 = (int) ((w + 1) * j->batchLen / j->numWorkers);
    Grads* g = j->grads[w];
    double loss = 0;
    int correct = 0;

    for (int s = s0; s < s1; s++) {
        int idx = j->order[j->base + s];
        int target = j->labels->data[idx];

        Tensor* x = image_to_input(j->images->data[idx],
                                   j->images->rows, j->images->cols, j->augment);
        Activations* a = cnn_forward(j->net, x);

        loss += -log(a->probs[target] + 1e-12);
        if (cnn_predict(a) == target) correct++;

        cnn_backward(j->net, a, target, g);

        activations_free(a);
        tensor_free(x);
    }
    j->lossOut[w] = loss;
    j->correctOut[w] = correct;
}

// ----- Parallel validation -------------------------------------------------

typedef struct {
    CNN* net;
    Images* images;
    Labels* labels;
    int start;
    int count;
    int numWorkers;
    int* correctOut;     // [numWorkers]
} EvalJob;

static void eval_worker(void* ctx, size_t w) {
    EvalJob* j = ctx;
    int s0 = (int) (w * j->count / j->numWorkers);
    int s1 = (int) ((w + 1) * j->count / j->numWorkers);
    int correct = 0;

    for (int i = s0; i < s1; i++) {
        int idx = j->start + i;
        Tensor* x = image_to_input(j->images->data[idx],
                                   j->images->rows, j->images->cols, 0);
        Activations* a = cnn_forward(j->net, x);
        if (cnn_predict(a) == j->labels->data[idx]) correct++;
        activations_free(a);
        tensor_free(x);
    }
    j->correctOut[w] = correct;
}

static double evaluate(CNN* net, Images* images, Labels* labels,
                       int start, int count, int numWorkers,
                       dispatch_queue_t queue) {
    if (count <= 0) return 0.0;
    int nw = imin(numWorkers, count);
    int* correctOut = calloc(nw, sizeof(int));
    EvalJob job = {net, images, labels, start, count, nw, correctOut};
    dispatch_apply_f(nw, queue, &job, eval_worker);

    int correct = 0;
    for (int w = 0; w < nw; w++) correct += correctOut[w];
    free(correctOut);
    return 100.0 * correct / count;
}

int main(int argc, char** argv) {
    srand(time(NULL));

    Images* images = load_images(TRAINING_IMAGES_PATH);
    Labels* labels = load_labels(TRAINING_LABELS_PATH);
    CNN* net = cnn_new();

    int total = images->size;
    int valSize = VAL_SIZE < total ? VAL_SIZE : total / 5;
    int trainSize = total - valSize;

    // Optional first arg caps samples per epoch (and validation) for a quick
    // smoke test, e.g. `./train_cnn 2000`.
    int trainCap = trainSize;
    int valCap = valSize;
    if (argc > 1) {
        int cap = atoi(argv[1]);
        if (cap > 0) {
            trainCap = imin(cap, trainCap);
            valCap = imin(cap, valCap);
        }
    }

    int numWorkers = imin((int) sysconf(_SC_NPROCESSORS_ONLN), BATCH_SIZE);
    if (numWorkers < 1) numWorkers = 1;
    dispatch_queue_t queue =
        dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0);

    printf("Training on %d images, validating on %d (held out), %d workers\n",
           trainCap, valCap, numWorkers);

    // One reusable gradient buffer per worker.
    Grads** grads = malloc(numWorkers * sizeof(Grads*));
    for (int w = 0; w < numWorkers; w++) grads[w] = grads_new(net);
    double* lossOut = malloc(numWorkers * sizeof(double));
    int* correctOut = malloc(numWorkers * sizeof(int));

    int* order = malloc(trainSize * sizeof(int));
    for (int i = 0; i < trainSize; i++) order[i] = i;

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        shuffle(order, trainSize);

        double sumLoss = 0;
        int correct = 0;

        for (int base = 0; base < trainCap; base += BATCH_SIZE) {
            int batchLen = imin(BATCH_SIZE, trainCap - base);
            int nw = imin(numWorkers, batchLen);
            for (int w = 0; w < nw; w++) grads_zero(net, grads[w]);

            BatchJob job = {net, images, labels, order, base, batchLen, nw,
                            grads, lossOut, correctOut, 1};
            dispatch_apply_f(nw, queue, &job, batch_worker);

            // Reduce per-worker gradients into grads[0], then one averaged step.
            for (int w = 1; w < nw; w++) grads_add(net, grads[0], grads[w]);
            cnn_step(net, grads[0], LEARNING_RATE / batchLen, MOMENTUM);

            for (int w = 0; w < nw; w++) {
                sumLoss += lossOut[w];
                correct += correctOut[w];
            }
        }

        double valAcc = evaluate(net, images, labels, trainSize, valCap,
                                 numWorkers, queue);
        printf("Epoch %d/%d: loss = %.4f, train acc = %.2f%%, val acc = %.2f%%\n",
               epoch + 1, EPOCHS, sumLoss / trainCap,
               100.0 * correct / trainCap, valAcc);
    }

    cnn_save(net, CNN_WEIGHTS_PATH);
    printf("Saved weights to %s\n", CNN_WEIGHTS_PATH);

    for (int w = 0; w < numWorkers; w++) grads_free(grads[w]);
    free(grads);
    free(lossOut);
    free(correctOut);
    free(order);
    cnn_free(net);
    free_images(images);
    free_labels(labels);
    return 0;
}
