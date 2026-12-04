
#include <stdint.h>
void glass_swap(uint8_t *x, int H, int W, int C, int max_delta, int iters, const int32_t *dxy) {
    int idx = 0;
    for (int it = 0; it < iters; ++it) {
        for (int h = H - max_delta; h > max_delta; --h) {
            for (int w = W - max_delta; w > max_delta; --w) {
                int dx = dxy[idx++];
                int dy = dxy[idx++];
                int hp = h + dy;
                int wp = w + dx;
                uint8_t *p1 = x + (h * W + w) * C;
                uint8_t *p2 = x + (hp * W + wp) * C;
                for (int c = 0; c < C; ++c) {
                    p1[c] = p2[c];
                }
            }
        }
    }
}
