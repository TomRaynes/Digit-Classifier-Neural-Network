#include "nn.h"

#define EPOCHS 5
#define LEARNING_RATE 0.01

int main(void) {
    srand(time(NULL));

    Images* images = load_images(TRAINING_IMAGES_PATH);
    Labels* labels = load_labels(TRAINING_LABELS_PATH);
    Layers* layers = model_layers();

    int pixels = images->rows * images->cols;
    Vector* input = newVector(pixels);

    // Visit order, reshuffled each epoch so consecutive SGD steps are
    // decorrelated.
    int* order = malloc(images->size * sizeof(int));

    for (unsigned int i = 0; i < images->size; i++) {
        order[i] = i;
    }

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        // Fisher-Yates shuffle.
        for (int i = images->size - 1; i > 0; i--) {
            int j = rand() % (i + 1);
            int tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }

        double sumLoss = 0;
        int correct = 0;

        for (unsigned int n = 0; n < images->size; n++) {
            int idx = order[n];
            int target = labels->data[idx];

            // Normalise pixel intensities from [0, 255] to [0, 1].
            for (int p = 0; p < pixels; p++) {
                input->data[p] = images->data[idx][p] / 255.0;
            }

            Vector *a1, *a2;
            Vector* output = model(input, layers, &a1, &a2);

            sumLoss += -log(output->data[target]);

            // Prediction = argmax of the output distribution.
            int predicted = 0;

            for (int c = 1; c < output->size; c++) {
                if (output->data[c] > output->data[predicted]) {
                    predicted = c;
                }
            }
            if (predicted == target) {
                correct++;
            }

            back_propagate(input, a1, a2, output, target, layers, LEARNING_RATE);

            freeVector(a1);
            freeVector(a2);
            freeVector(output);
        }
        printf("Epoch %d/%d: avg loss = %.4f, accuracy = %.2f%%\n",
               epoch + 1, EPOCHS, sumLoss / images->size,
               100.0 * correct / images->size);
    }

    saveWeights(layers->layer1, "layer1.weights");
    saveWeights(layers->layer2, "layer2.weights");
    saveWeights(layers->layer3, "layer3.weights");

    freeVector(input);
    free(order);
    freeMatrix(layers->layer1);
    freeMatrix(layers->layer2);
    freeMatrix(layers->layer3);
    free(layers);
    free_images(images);
    free_labels(labels);
    return 0;
}

double loss(Vector** outputs, int* targets, int batchSize) {
    double sumLoss = 0;

    for (int i=0; i < batchSize; i++) {
        sumLoss += -log(outputs[i]->data[targets[i]]);
    }
    return sumLoss / batchSize;
}

void back_propagate(Vector* input, Vector* a1, Vector* a2, Vector* output,
                    int target, Layers* layers, double learningRate) {

    Matrix* W1 = layers->layer1;  // 784 -> 128
    Matrix* W2 = layers->layer2;  // 128 -> 64
    Matrix* W3 = layers->layer3;  // 64  -> 10

    // Output layer: for softmax + cross-entropy the gradient w.r.t. the
    // pre-activation z3 collapses to (output - oneHot(target)).
    double* delta3 = malloc(W3->depth * sizeof(double));

    for (int i = 0; i < W3->depth; i++) {
        delta3[i] = output->data[i] - (i == target ? 1.0 : 0.0);
    }

    // Hidden layer 2: backprop through W3, then through the ReLU. a2 is the
    // post-ReLU activation, so a2 > 0 iff the pre-activation was > 0.
    double* delta2 = malloc(W2->depth * sizeof(double));

    for (int k = 0; k < W2->depth; k++) {
        double sum = 0;
        for (int i = 0; i < W3->depth; i++) {
            sum += delta3[i] * W3->weights[i][k];
        }
        delta2[k] = (a2->data[k] > 0) ? sum : 0.0;
    }

    // Hidden layer 1: backprop through W2, then through the ReLU.
    double* delta1 = malloc(W1->depth * sizeof(double));

    for (int m = 0; m < W1->depth; m++) {
        double sum = 0;
        for (int k = 0; k < W2->depth; k++) {
            sum += delta2[k] * W2->weights[k][m];
        }
        delta1[m] = (a1->data[m] > 0) ? sum : 0.0;
    }

    // SGD update: each weight feeding output neuron i sees gradient
    // delta[i] * activation_of_its_input; each bias sees delta[i].
    for (int i = 0; i < W3->depth; i++) {
        for (int k = 0; k < W3->size; k++) {
            W3->weights[i][k] -= learningRate * delta3[i] * a2->data[k];
        }
        W3->biases[i] -= learningRate * delta3[i];
    }
    for (int k = 0; k < W2->depth; k++) {
        for (int m = 0; m < W2->size; m++) {
            W2->weights[k][m] -= learningRate * delta2[k] * a1->data[m];
        }
        W2->biases[k] -= learningRate * delta2[k];
    }
    for (int m = 0; m < W1->depth; m++) {
        for (int n = 0; n < W1->size; n++) {
            W1->weights[m][n] -= learningRate * delta1[m] * input->data[n];
        }
        W1->biases[m] -= learningRate * delta1[m];
    }

    free(delta3);
    free(delta2);
    free(delta1);
}