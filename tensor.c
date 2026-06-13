#include "cnn.h"

Tensor* tensor_new(int channels, int height, int width) {
    Tensor* t = malloc(sizeof(Tensor));

    if (t == NULL) {
        printf("Failed to allocate Tensor\n");
        exit(EXIT_FAILURE);
    }
    t->channels = channels;
    t->height = height;
    t->width = width;
    t->data = calloc((size_t) channels * height * width, sizeof(double));

    if (t->data == NULL) {
        printf("Failed to allocate Tensor data\n");
        exit(EXIT_FAILURE);
    }
    return t;
}

void tensor_free(Tensor* t) {
    if (t == NULL) {
        return;
    }
    free(t->data);
    free(t);
}
