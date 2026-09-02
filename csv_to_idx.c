// Converts an MNIST CSV (one row per sample: label,p0,p1,...,p783) into the
// original IDX ubyte files used by load_images()/load_labels().
//
//   usage: csv_to_idx <input.csv> <out-images.idx3-ubyte> <out-labels.idx1-ubyte>
//
// The image header stores the sample count, which is unknown until the whole
// file is read, so we write a placeholder and seek back to patch it at the end.

#include <stdio.h>
#include <stdlib.h>

#define ROWS 28
#define COLS 28
#define PIXELS (ROWS * COLS)
#define LINE_BUF 8192

#define IMAGE_MAGIC 0x00000803u
#define LABEL_MAGIC 0x00000801u

static void write_be32(FILE* f, unsigned int v) {
    unsigned char b[4] = {
        (unsigned char) (v >> 24), (unsigned char) (v >> 16),
        (unsigned char) (v >> 8),  (unsigned char) v
    };
    fwrite(b, 1, 4, f);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <input.csv> <out-images> <out-labels>\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE* in = fopen(argv[1], "r");
    FILE* imgs = fopen(argv[2], "wb+");
    FILE* lbls = fopen(argv[3], "wb+");
    if (in == NULL || imgs == NULL || lbls == NULL) {
        fprintf(stderr, "Failed to open a file\n");
        return EXIT_FAILURE;
    }

    // Headers with a placeholder count (patched once the total is known).
    write_be32(imgs, IMAGE_MAGIC);
    write_be32(imgs, 0);
    write_be32(imgs, ROWS);
    write_be32(imgs, COLS);
    write_be32(lbls, LABEL_MAGIC);
    write_be32(lbls, 0);

    char line[LINE_BUF];
    unsigned int count = 0;
    int lineNo = 0;

    while (fgets(line, sizeof(line), in) != NULL) {
        lineNo++;

        // Skip blank lines (e.g. a trailing newline at EOF).
        char* p = line;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == '\0') continue;

        char* end;
        long label = strtol(p, &end, 10);
        if (end == p) {
            fprintf(stderr, "Bad label on line %d\n", lineNo);
            return EXIT_FAILURE;
        }
        p = end;
        fputc((unsigned char) label, lbls);

        for (int i = 0; i < PIXELS; i++) {
            while (*p == ',' || *p == ' ') p++;
            long v = strtol(p, &end, 10);
            if (end == p) {
                fprintf(stderr, "Line %d: expected %d pixels, got %d\n",
                        lineNo, PIXELS, i);
                return EXIT_FAILURE;
            }
            p = end;
            fputc((unsigned char) v, imgs);
        }
        count++;
    }

    // Patch the sample counts at offset 4 in each file.
    fseek(imgs, 4, SEEK_SET);
    write_be32(imgs, count);
    fseek(lbls, 4, SEEK_SET);
    write_be32(lbls, count);

    fclose(in);
    fclose(imgs);
    fclose(lbls);

    printf("Wrote %u samples\n  %s\n  %s\n", count, argv[2], argv[3]);
    return EXIT_SUCCESS;
}
