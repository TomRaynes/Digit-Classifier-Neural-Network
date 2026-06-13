#include "cnn.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double randu(double lo, double hi) {
    return lo + (double) rand() / RAND_MAX * (hi - lo);
}

// Bilinear sample of the raw image at (real) coordinate (sx, sy). Pixels
// outside the image read as 0 (background). Returns a value in [0, 255].
static double sample(const unsigned char* img, int H, int W, double sx, double sy) {
    int x0 = (int) floor(sx), y0 = (int) floor(sy);
    int x1 = x0 + 1, y1 = y0 + 1;
    double fx = sx - x0, fy = sy - y0;

    double v00 = (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H) ? img[y0 * W + x0] : 0.0;
    double v10 = (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H) ? img[y0 * W + x1] : 0.0;
    double v01 = (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H) ? img[y1 * W + x0] : 0.0;
    double v11 = (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H) ? img[y1 * W + x1] : 0.0;

    double top = v00 * (1 - fx) + v10 * fx;
    double bot = v01 * (1 - fx) + v11 * fx;
    return top * (1 - fy) + bot * fy;
}

// Produce a normalised 1xHxW input. With augment != 0, apply a random affine
// transform (rotation, scale, translation) about the image centre. The inverse
// map is sampled per output pixel so every output cell gets a defined value.
Tensor* image_to_input(const unsigned char* img, int H, int W, int augment) {
    Tensor* t = tensor_new(1, H, W);

    double angle = 0, scale = 1.0, tx = 0, ty = 0;
    if (augment) {
        angle = randu(-15.0, 15.0) * M_PI / 180.0;  // +/-15 degrees
        scale = randu(0.85, 1.15);
        tx = randu(-3.0, 3.0);
        ty = randu(-3.0, 3.0);
    }
    double cs = cos(angle), sn = sin(angle);
    double cx = (W - 1) / 2.0, cy = (H - 1) / 2.0;

    for (int oy = 0; oy < H; oy++) {
        for (int ox = 0; ox < W; ox++) {
            // Map output pixel back to a source coordinate (inverse transform).
            double dx = ox - cx - tx;
            double dy = oy - cy - ty;
            double sx = cx + (cs * dx + sn * dy) / scale;
            double sy = cy + (-sn * dx + cs * dy) / scale;
            t->data[oy * W + ox] = sample(img, H, W, sx, sy) / 255.0;
        }
    }
    return t;
}
