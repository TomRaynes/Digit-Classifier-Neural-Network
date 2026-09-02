// Minimal HTTP server that serves the digit-drawing page and runs the trained
// CNN on submitted 28x28 inputs. Uses only POSIX sockets - no external deps.
//
//   GET  /          -> web/index.html (the drawing UI)
//   POST /predict   -> body is a JSON array of 784 floats in [0,1]; replies
//                      {"prediction":N,"probs":[...]}
//
// Run from the repo root so it finds cnn.weights and web/index.html.

#include "cnn.h"
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#define PORT 8080
#define INPUT_SIZE 784
#define REQ_BUF 65536

static CNN* g_net;
static char* g_html;
static long g_html_len;

static void load_html(const char* path) {
    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "Could not open %s (run from the repo root)\n", path);
        exit(EXIT_FAILURE);
    }
    fseek(fp, 0, SEEK_END);
    g_html_len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    g_html = malloc(g_html_len + 1);
    if (fread(g_html, 1, g_html_len, fp) != (size_t) g_html_len) {
        fprintf(stderr, "Failed to read %s\n", path);
        exit(EXIT_FAILURE);
    }
    g_html[g_html_len] = '\0';
    fclose(fp);
}

// Write the whole buffer, tolerating partial sends.
static void send_all(int fd, const char* buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n <= 0) return;
        sent += n;
    }
}

static void send_response(int fd, const char* status, const char* type,
                          const char* body, size_t bodyLen) {
    char header[256];
    int h = snprintf(header, sizeof(header),
                     "HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                     "Connection: close\r\n\r\n",
                     status, type, bodyLen);
    send_all(fd, header, h);
    send_all(fd, body, bodyLen);
}

// Run the model on 784 floats and write a JSON reply.
static void handle_predict(int fd, const char* body) {
    Tensor* x = tensor_new(1, 28, 28);
    int n = 0;
    const char* p = body;
    while (n < INPUT_SIZE && *p) {
        char* end;
        double v = strtod(p, &end);
        if (end == p) { p++; continue; }   // skip brackets/commas/whitespace
        x->data[n++] = v;
        p = end;
    }
    if (n != INPUT_SIZE) {
        tensor_free(x);
        const char* msg = "{\"error\":\"expected 784 values\"}";
        send_response(fd, "400 Bad Request", "application/json", msg, strlen(msg));
        return;
    }

    Activations* a = cnn_forward(g_net, x);
    int pred = cnn_predict(a);

    char json[1024];
    int len = snprintf(json, sizeof(json), "{\"prediction\":%d,\"probs\":[", pred);
    for (int i = 0; i < 10; i++) {
        len += snprintf(json + len, sizeof(json) - len, "%s%.6f",
                        i ? "," : "", a->probs[i]);
    }
    len += snprintf(json + len, sizeof(json) - len, "]}");

    send_response(fd, "200 OK", "application/json", json, len);
    activations_free(a);
    tensor_free(x);
}

static void handle_client(int fd) {
    char buf[REQ_BUF];
    size_t total = 0;

    // Read until headers are complete.
    char* headerEnd = NULL;
    while (total < REQ_BUF - 1) {
        ssize_t n = read(fd, buf + total, REQ_BUF - 1 - total);
        if (n <= 0) break;
        total += n;
        buf[total] = '\0';
        headerEnd = strstr(buf, "\r\n\r\n");
        if (headerEnd) break;
    }
    if (headerEnd == NULL) return;

    // For POST, read the remaining body per Content-Length.
    size_t bodyStart = (headerEnd - buf) + 4;
    long contentLen = 0;
    char* cl = strstr(buf, "Content-Length:");
    if (cl == NULL) cl = strstr(buf, "content-length:");
    if (cl) contentLen = strtol(cl + 15, NULL, 10);
    while ((long) (total - bodyStart) < contentLen && total < REQ_BUF - 1) {
        ssize_t n = read(fd, buf + total, REQ_BUF - 1 - total);
        if (n <= 0) break;
        total += n;
        buf[total] = '\0';
    }

    if (strncmp(buf, "POST /predict", 13) == 0) {
        handle_predict(fd, buf + bodyStart);
    } else if (strncmp(buf, "GET ", 4) == 0) {
        send_response(fd, "200 OK", "text/html; charset=utf-8",
                      g_html, g_html_len);
    } else {
        const char* msg = "Not Found";
        send_response(fd, "404 Not Found", "text/plain", msg, strlen(msg));
    }
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    g_net = cnn_new();
    cnn_load(g_net, CNN_WEIGHTS_PATH);
    load_html("web/index.html");

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(PORT);

    if (bind(srv, (struct sockaddr*) &addr, sizeof(addr)) < 0) {
        fprintf(stderr, "Failed to bind port %d (is it already in use?)\n", PORT);
        exit(EXIT_FAILURE);
    }
    listen(srv, 16);

    printf("Digit classifier ready -> open http://localhost:%d in your browser\n",
           PORT);
    fflush(stdout);

    for (;;) {
        int fd = accept(srv, NULL, NULL);
        if (fd < 0) continue;
        handle_client(fd);
        close(fd);
    }
    return 0;
}
