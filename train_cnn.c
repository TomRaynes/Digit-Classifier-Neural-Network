#include "cnn.h"
#include <unistd.h>
#include <dispatch/dispatch.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define EPOCHS 30                // default; override with 2nd CLI arg
#define LR_MAX 0.001             // Adam base learning rate (cosine-decayed)
#define LR_MIN 0.00005           // floor of the cosine schedule
#define BATCH_SIZE 64            // samples per step, processed in parallel
#define VAL_SIZE 10000           // last samples held out for validation

// Cosine-annealed learning rate: LR_MAX at epoch 0 -> LR_MIN at the last epoch.
static double lr_schedule(int epoch, int epochs) {
    if (epochs <= 1) return LR_MAX;
    double frac = (double) epoch / (epochs - 1);
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + cos(M_PI * frac));
}

static void shuffle(int* order, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
}

static int imin(int a, int b) { return a < b ? a : b; }

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Live, in-place progress bar for the current epoch (redraws on one line).
static void print_progress(int epoch, int epochs, int done, int total,
                           double avgLoss, double trainAcc,
                           double imgPerSec, double eta) {
    const int width = 28;
    double frac = total > 0 ? (double) done / total : 1.0;
    if (frac > 1.0) frac = 1.0;
    int filled = (int) (frac * width);

    char bar[width + 1];
    for (int i = 0; i < width; i++) bar[i] = i < filled ? '#' : '.';
    bar[width] = '\0';

    printf("\rEpoch %d/%d [%s] %3.0f%%  %6d/%-6d  loss %.4f  acc %5.2f%%  %5.0f img/s  ETA %4.1fs ",
           epoch, epochs, bar, frac * 100.0, done, total,
           avgLoss, trainAcc, imgPerSec, eta);
    fflush(stdout);
}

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

    // Optional args: [1] caps samples per epoch (and validation), [2] overrides
    // the epoch count. Both are mainly for quick smoke tests,
    // e.g. `./train_cnn 3000 3`.
    int trainCap = trainSize;
    int valCap = valSize;
    int epochs = EPOCHS;
    if (argc > 1) {
        int cap = atoi(argv[1]);
        if (cap > 0) {
            trainCap = imin(cap, trainCap);
            valCap = imin(cap, valCap);
        }
    }
    if (argc > 2) {
        int e = atoi(argv[2]);
        if (e > 0) epochs = e;
    }

    int numWorkers = imin((int) sysconf(_SC_NPROCESSORS_ONLN), BATCH_SIZE);
    if (numWorkers < 1) numWorkers = 1;
    dispatch_queue_t queue =
        dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0);

    printf("Training on %d images, validating on %d (held out), "
           "%d epochs, %d workers\n",
           trainCap, valCap, epochs, numWorkers);

    // One reusable gradient buffer per worker.
    Grads** grads = malloc(numWorkers * sizeof(Grads*));
    for (int w = 0; w < numWorkers; w++) grads[w] = grads_new(net);
    double* lossOut = malloc(numWorkers * sizeof(double));
    int* correctOut = malloc(numWorkers * sizeof(int));

    int* order = malloc(trainSize * sizeof(int));
    for (int i = 0; i < trainSize; i++) order[i] = i;

    int adamStep = 0;  // global Adam timestep, incremented once per batch update

    for (int epoch = 0; epoch < epochs; epoch++) {
        shuffle(order, trainSize);
        double lr = lr_schedule(epoch, epochs);

        double sumLoss = 0;
        int correct = 0;
        int done = 0;
        double epochStart = now_seconds();
        double lastDraw = 0;

        for (int base = 0; base < trainCap; base += BATCH_SIZE) {
            int batchLen = imin(BATCH_SIZE, trainCap - base);
            int nw = imin(numWorkers, batchLen);
            for (int w = 0; w < nw; w++) grads_zero(net, grads[w]);

            BatchJob job = {net, images, labels, order, base, batchLen, nw,
                            grads, lossOut, correctOut, 1};
            dispatch_apply_f(nw, queue, &job, batch_worker);

            // Reduce per-worker gradients into grads[0], average over the
            // batch, then apply one Adam step.
            for (int w = 1; w < nw; w++) grads_add(net, grads[0], grads[w]);
            grads_scale(net, grads[0], 1.0 / batchLen);
            adamStep++;
            cnn_step(net, grads[0], lr, adamStep);

            for (int w = 0; w < nw; w++) {
                sumLoss += lossOut[w];
                correct += correctOut[w];
            }
            done += batchLen;

            // Redraw at most ~10x/sec (and always on the final batch) to keep
            // the bar smooth without flooding the console.
            double elapsed = now_seconds() - epochStart;
            int last = (base + BATCH_SIZE >= trainCap);
            if (elapsed - lastDraw >= 0.1 || last) {
                lastDraw = elapsed;
                double imgPerSec = elapsed > 0 ? done / elapsed : 0;
                double eta = imgPerSec > 0 ? (trainCap - done) / imgPerSec : 0;
                print_progress(epoch + 1, epochs, done, trainCap,
                               sumLoss / done, 100.0 * correct / done,
                               imgPerSec, eta);
            }
        }

        printf("\rEpoch %d/%d  validating...%50s", epoch + 1, epochs, "");
        fflush(stdout);
        double valAcc = evaluate(net, images, labels, trainSize, valCap,
                                 numWorkers, queue);
        double epochTime = now_seconds() - epochStart;

        // Overwrite the progress bar with the final one-line epoch summary.
        printf("\rEpoch %d/%d  done in %5.1fs  lr %.5f  loss %.4f  train acc %5.2f%%  val acc %5.2f%%%12s\n",
               epoch + 1, epochs, epochTime, lr, sumLoss / trainCap,
               100.0 * correct / trainCap, valAcc, "");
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
