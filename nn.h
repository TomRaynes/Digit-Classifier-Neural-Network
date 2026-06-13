#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define TRAINING_IMAGES_PATH "training_data/train-images.idx3-ubyte"
#define TRAINING_LABELS_PATH "training_data/train-labels.idx1-ubyte"
#define READ_ITEM_BYTES 4

typedef struct {
    unsigned int size, rows, cols, magicNumber;
    unsigned char** data;
} Images;

typedef struct {
    int size, magicNumber;
    unsigned char* data;
} Labels;

unsigned int swap_endian(unsigned int val);
unsigned int readReverseEndian(FILE* fp);
Images* load_images(char* filename);
Labels* load_labels(const char* filename);
void free_images(Images* images);
void free_labels(Labels* labels);
