#include "cnn.h"

#define EPOCHS 5
#define LEARNING_RATE 0.01
#define MOMENTUM 0.9
#define BATCH_SIZE 16           // gradients averaged over this many samples
#define VAL_SIZE 10000          // last samples held out for validation

static void shuffle(int* order, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
}

// Evaluate accuracy on [start, start + count) without augmentation.
static double evaluate(CNN* net, Images* images, Labels* labels,
                       int start, int count) {
    int correct = 0;
    for (int i = 0; i < count; i++) {
        int idx = start + i;
        Tensor* x = image_to_input(images->data[idx], images->rows, images->cols, 0);
        Activations* a = cnn_forward(net, x);
        if (cnn_predict(a) == labels->data[idx]) correct++;
        activations_free(a);
        tensor_free(x);
    }
    return count > 0 ? 100.0 * correct / count : 0.0;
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
    // smoke test, e.g. `./train_cnn 800`.
    int trainCap = trainSize;
    int valCap = valSize;
    if (argc > 1) {
        int cap = atoi(argv[1]);
        if (cap > 0) {
            if (cap < trainCap) trainCap = cap;
            if (cap < valCap) valCap = cap;
        }
    }
    printf("Training on %d images, validating on %d (held out)\n",
           trainCap, valCap);

    int* order = malloc(trainSize * sizeof(int));
    for (int i = 0; i < trainSize; i++) order[i] = i;

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        shuffle(order, trainSize);

        double sumLoss = 0;
        int correct = 0;
        int batchCount = 0;
        for (int n = 0; n < trainCap; n++) {
            int idx = order[n];
            int target = labels->data[idx];

            Tensor* x = image_to_input(images->data[idx], images->rows, images->cols, 1);
            Activations* a = cnn_forward(net, x);

            sumLoss += -log(a->probs[target] + 1e-12);
            if (cnn_predict(a) == target) correct++;

            cnn_backward(net, a, target);   // accumulate gradients
            batchCount++;

            // Apply an averaged update once a batch has accumulated (or at the
            // end): scaling the LR by 1/batchCount turns the summed gradients
            // into a mean, which keeps steps stable.
            if (batchCount == BATCH_SIZE || n == trainCap - 1) {
                cnn_step(net, LEARNING_RATE / batchCount, MOMENTUM);
                batchCount = 0;
            }

            activations_free(a);
            tensor_free(x);
        }

        double valAcc = evaluate(net, images, labels, trainSize, valCap);
        printf("Epoch %d/%d: loss = %.4f, train acc = %.2f%%, val acc = %.2f%%\n",
               epoch + 1, EPOCHS, sumLoss / trainCap,
               100.0 * correct / trainCap, valAcc);
    }

    cnn_save(net, CNN_WEIGHTS_PATH);
    printf("Saved weights to %s\n", CNN_WEIGHTS_PATH);

    free(order);
    cnn_free(net);
    free_images(images);
    free_labels(labels);
    return 0;
}
