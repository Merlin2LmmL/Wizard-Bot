// The sparse part of a training step, on the graphics card: which inputs are
// active, their sums, and the way back with the step of Adam in one go.
// Compiled by fast.py with hipcc.
#include <hip/hip_runtime.h>
#include <cstdint>

#define WIDTH 1024
#define LANES 256
#define CHUNK 256

__device__ __forceinline__ int code_at(uint64_t occ, const uint8_t* pieces, int s) {
    int k = __popcll(occ & ((1ull << s) - 1));
    return pieces[k >> 1] >> (k & 1) * 4 & 15;
}

// Active inputs of each position from both sides, as in board.py: single
// pieces, attacks, pairs of pawns. Up to "stride" numbers per row.
__global__ void generate_kernel(const uint8_t* records, int n, int stride, int zones, const int* blocks, const int* ways, int attacks, int base, int* list, int* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* r = records + 32 * (size_t)i;
    uint64_t occ = *(const uint64_t*)r;
    const uint8_t* pieces = r + 8;
    int stm = r[29], total = __popcll(occ), king[2] = {0, 0}, queens[2] = {0, 0};
    int pawn_square[16], pawn_color[16], pawns = 0;
    unsigned long long left = occ;
    for (int k = 0; k < total; k++, left &= left - 1) {
        int s = __ffsll(left) - 1, c = pieces[k >> 1] >> (k & 1) * 4 & 15;
        if ((c & 7) == 5) king[c >> 3] = s;
        if ((c & 7) == 4) queens[c >> 3] = 1;
        if ((c & 7) == 0 && pawns < 16) { pawn_square[pawns] = s; pawn_color[pawns++] = c >> 3; }
    }
    int turn[2], zone[2], used[2] = {0, 0};
    for (int side = 0; side < 2; side++) {
        int view = side ? 1 - stm : stm;
        int k = king[view] ^ 56 * view;
        turn[side] = 56 * view ^ ((k & 7) < 4 ? 7 : 0);
        zone[side] = zones > 100 ? queens[1 - view] * 3 + (total >= 12) + (total >= 20) : 0;
    }
    int* out[2] = {list + (size_t)i * stride, list + (size_t)(n + i) * stride};
    auto add = [&](int side, int number) { if (used[side] < stride) out[side][used[side]++] = number; };
    left = occ;
    for (int k = 0; k < total; k++, left &= left - 1) {
        int a = __ffsll(left) - 1, c = pieces[k >> 1] >> (k & 1) * 4 & 15, t = c & 7, color = c >> 3;
        for (int side = 0; side < 2; side++) {
            int view = side ? 1 - stm : stm;
            add(side, (zone[side] * 12 + t * 2 + (color ^ view)) * 64 + (a ^ turn[side]));
        }
        if (t == 5) continue;
        auto hit = [&](int b) {
            int cb = code_at(occ, pieces, b);
            for (int side = 0; side < 2; side++) {
                int view = side ? 1 - stm : stm;
                int ka = t * 2 + (color ^ view), kb = (cb & 7) * 2 + ((cb >> 3) ^ view), x = a ^ turn[side], y = b ^ turn[side];
                int begin = blocks[(ka * 12 + kb) * 2 + (x > y)];
                if (begin >= 0) add(side, base + begin + ways[(ka * 64 + x) * 64 + y]);
            }
        };
        int rank = a >> 3, file = a & 7;
        if (t == 0) {
            int up = color ? -1 : 1;
            for (int df = -1; df <= 1; df += 2) {
                int rr = rank + up, f = file + df;
                if (rr >= 0 && rr < 8 && f >= 0 && f < 8 && (occ >> (rr * 8 + f) & 1)) hit(rr * 8 + f);
            }
        } else if (t == 1) {
            for (int j = 0; j < 8; j++) {
                int dr = (j & 4 ? 2 : 1) * (j & 1 ? 1 : -1), df = (j & 4 ? 1 : 2) * (j & 2 ? 1 : -1), rr = rank + dr, f = file + df;
                if (rr >= 0 && rr < 8 && f >= 0 && f < 8 && (occ >> (rr * 8 + f) & 1)) hit(rr * 8 + f);
            }
        } else {
            for (int j = 0; j < 8; j++) {
                bool slant = j < 4;
                if (slant ? t == 3 : t == 2) continue;
                int dr = slant ? (j & 1 ? 1 : -1) : (j == 4 ? 1 : j == 5 ? -1 : 0), df = slant ? (j & 2 ? 1 : -1) : (j == 6 ? 1 : j == 7 ? -1 : 0);
                for (int rr = rank + dr, f = file + df; rr >= 0 && rr < 8 && f >= 0 && f < 8; rr += dr, f += df)
                    if (occ >> (rr * 8 + f) & 1) { hit(rr * 8 + f); break; }
            }
        }
    }
    for (int p = 0; p < pawns; p++)
        for (int q = 0; q < p; q++) {
            int d = (pawn_square[p] & 7) - (pawn_square[q] & 7);
            if (d < -1 || d > 1) continue;
            for (int side = 0; side < 2; side++) {
                int view = side ? 1 - stm : stm;
                int x = (pawn_color[p] ^ view) * 48 + (pawn_square[p] ^ turn[side]) - 8, y = (pawn_color[q] ^ view) * 48 + (pawn_square[q] ^ turn[side]) - 8;
                int high = x > y ? x : y, low = x > y ? y : x;
                add(side, base + attacks + high * (high - 1) / 2 + low);
            }
        }
    count[i] = used[0];
    count[n + i] = used[1];
}

// Puts the lists of all rows one after the other.
__global__ void pack_kernel(const int* list, const int* count, const int* begin, int rows, int stride, int* numbers, int* who) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int k = 0; k < count[r]; k++) {
        numbers[begin[r] + k] = list[(size_t)r * stride + k];
        who[begin[r] + k] = r;
    }
}

// Sums of whole numbers. Four bytes at a time, counted from -128, in two pairs
// of 16 bit fields, which hold 256 of them.
__global__ void sums_kernel(const uint32_t* weights, const int* numbers, const int* begin, const int* count, const float* bias, float* sums) {
    int r = blockIdx.x, t = threadIdx.x, from = begin[r], n = count[r];
    uint32_t even = 0, odd = 0;
    for (int k = 0; k < n; k++) {
        uint32_t w = weights[(size_t)numbers[from + k] * LANES + t];
        even += w & 0x00FF00FF;
        odd += w >> 8 & 0x00FF00FF;
    }
    int less = 128 * n;
    float* out = sums + ((size_t)r * LANES + t) * 4;
    const float* b = bias + 4 * t;
    out[0] = b[0] + ((int)(even & 0xFFFF) - less) * (1 / 255.0f);
    out[1] = b[1] + ((int)(odd & 0xFFFF) - less) * (1 / 255.0f);
    out[2] = b[2] + ((int)(even >> 16) - less) * (1 / 255.0f);
    out[3] = b[3] + ((int)(odd >> 16) - less) * (1 / 255.0f);
}

typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef float vec4 __attribute__((ext_vector_type(4)));

// Both sides' sums of a position, clipped, and the products of their halves as
// they go on to the first layer. A thread takes four numbers of each half.
__global__ void products_kernel(const uint32_t* weights, const int* numbers, const int* begin, const int* count, const short4* bias, short4* kept, vec4* out, const float* direct, const int* stack, float* straight, int n) {
    int i = blockIdx.x, side = threadIdx.x >> 7, u = threadIdx.x & 127, r = side ? n + i : i, from = begin[r], many = count[r];
    uint32_t sum[2][2] = {{0, 0}, {0, 0}};
    for (int k = 0; k < many; k++) {
        const uint32_t* w = weights + (size_t)numbers[from + k] * LANES + u;
        uint32_t a = w[0], b = w[128];
        sum[0][0] += a & 0x00FF00FF; sum[0][1] += a >> 8 & 0x00FF00FF;
        sum[1][0] += b & 0x00FF00FF; sum[1][1] += b >> 8 & 0x00FF00FF;
    }
    if (u == 0) {
        // the direct part: one number per input for the stack in use
        float d = 0;
        for (int k = 0; k < many; k++) d += direct[numbers[from + k] * 8 + stack[i]];
        straight[r] = d;
    }
    int s[2][4];
    for (int half = 0; half < 2; half++) {
        short4 b = bias[u + 128 * half];
        int e = sum[half][0], o = sum[half][1], less = 128 * many;
        int v[4] = {(int)((uint32_t)e & 0xFFFF) - less + b.x, (int)((uint32_t)o & 0xFFFF) - less + b.y, (int)((uint32_t)e >> 16) - less + b.z, (int)((uint32_t)o >> 16) - less + b.w};
        for (int j = 0; j < 4; j++) s[half][j] = v[j] < -1 ? -1 : v[j] > 256 ? 256 : v[j];
        kept[(size_t)r * LANES + u + 128 * half] = make_short4(s[half][0], s[half][1], s[half][2], s[half][3]);
    }
    vec4 x;
    for (int j = 0; j < 4; j++) {
        int a = min(max(s[0][j], 0), 255), b = min(max(s[1][j], 0), 255);
        x[j] = (a * b >> 9) * (1 / 127.0f);
    }
    out[(size_t)i * LANES + side * 128 + u] = x;
}

// The three small layers of a position, each with the weights of its stack.
// All weights are rounded already. What the way back needs is kept: outputs of
// the first and second layer, and both after the curve.
__device__ __forceinline__ float step_down(float x) { return floorf(x * 127 + 1e-4f) * (1 / 127.0f); }

__global__ void layers_kernel(const float* x, const int* stack, const float* w1, const float* b1, const float* w2, const float* b2, const float* w3, const float* b3, float* first, float* second, float* curved, float* out, int n) {
    int i = blockIdx.x, o = threadIdx.x, s = stack[i];
    __shared__ float c[128];
    const float* row = x + (size_t)i * WIDTH;
    const float* w = w1 + (size_t)(s * 32 + o) * WIDTH;
    float y = b1[s * 32 + o];
    vec4 sum = {0, 0, 0, 0};
    for (int k = 0; k < WIDTH; k += 4) sum += *(const vec4*)(w + k) * *(const vec4*)(row + k);
    y += sum.x + sum.y + sum.z + sum.w;
    first[(size_t)i * 32 + o] = y;
    c[o] = step_down(fminf(fmaxf(y, 0.0f), 1.0f));
    c[32 + o] = step_down(fminf(y * y, 1.0f));
    __syncthreads();
    y = b2[s * 32 + o];
    for (int k = 0; k < 64; k++) y += w2[(s * 32 + o) * 64 + k] * c[k];
    second[(size_t)i * 32 + o] = y;
    c[64 + o] = step_down(fminf(fmaxf(y, 0.0f), 1.0f));
    c[96 + o] = step_down(fminf(y * y, 1.0f));
    __syncthreads();
    for (int k = o; k < 128; k += 32) curved[(size_t)i * 128 + k] = c[k];
    if (o < 3) {
        y = b3[s * 3 + o];
        for (int k = 0; k < 128; k++) y += w3[(s * 3 + o) * 128 + k] * c[k];
        out[(size_t)i * 3 + o] = y;
    }
}

__device__ __forceinline__ float bend(float y, float plain, float square) {
    return (y >= 0 && y <= 1 ? plain : 0.0f) + (y * y <= 1 ? 2 * y * square : 0.0f);
}

// Slopes on the way back: of the answers to those of both layers' outputs and
// of what went into the first.
__global__ void back_kernel(const float* slopes, const int* stack, const float* w1, const float* w2, const float* w3, const float* first, const float* second, float* of_first, float* of_second, vec4* of_x, int n) {
    int i = blockIdx.x, t = threadIdx.x, s = stack[i];
    __shared__ float c[128], y2[32], y1[32];
    const float* g = slopes + (size_t)i * 3;
    if (t < 128) c[t] = w3[(s * 3) * 128 + t] * g[0] + w3[(s * 3 + 1) * 128 + t] * g[1] + w3[(s * 3 + 2) * 128 + t] * g[2];
    __syncthreads();
    if (t < 32) of_second[(size_t)i * 32 + t] = y2[t] = bend(second[(size_t)i * 32 + t], c[64 + t], c[96 + t]);
    __syncthreads();
    if (t < 64) for (int o = 0; o < 32; o++) c[t] += w2[(s * 32 + o) * 64 + t] * y2[o];
    __syncthreads();
    if (t < 32) of_first[(size_t)i * 32 + t] = y1[t] = bend(first[(size_t)i * 32 + t], c[t], c[32 + t]);
    __syncthreads();
    vec4 sum = {0, 0, 0, 0};
    for (int o = 0; o < 32; o++) sum += *(const vec4*)(w1 + (size_t)(s * 32 + o) * WIDTH + 4 * t) * y1[o];
    of_x[(size_t)i * LANES + t] = sum;
}

// Slopes of the small layers' weights, added up over parts of the positions
// that share a stack: 32 x 1024 of the first, 32 x 64 of the second, 3 x 128 of
// the last. A thread keeps the sums of all outputs for its inputs.
// Behind them the same for the biases: 32, 32 and 3.
#define SMALL (32 * WIDTH + 32 * 64 + 3 * 128 + 67)
__global__ void weights_kernel(const vec4* x, const float* curved, const float* of_first, const float* of_second, const float* slopes, const int* from, const int* to, float* parts) {
    int p = blockIdx.x, t = threadIdx.x;
    float* out = parts + (size_t)p * SMALL;
    vec4 a[32];
    for (int o = 0; o < 32; o++) a[o] = (vec4){0, 0, 0, 0};
    for (int i = from[p]; i < to[p]; i++) {
        vec4 v = x[(size_t)i * LANES + t];
        for (int o = 0; o < 32; o++) a[o] += v * of_first[(size_t)i * 32 + o];
    }
    for (int o = 0; o < 32; o++) *(vec4*)(out + o * WIDTH + 4 * t) = a[o];
    out += 32 * WIDTH;
    if (t < 64) {
        float b[32] = {0};
        for (int i = from[p]; i < to[p]; i++) {
            float v = curved[(size_t)i * 128 + t];
            for (int o = 0; o < 32; o++) b[o] += v * of_second[(size_t)i * 32 + o];
        }
        for (int o = 0; o < 32; o++) out[o * 64 + t] = b[o];
    }
    out += 32 * 64;
    if (t < 128) {
        float b[3] = {0};
        for (int i = from[p]; i < to[p]; i++) {
            float v = curved[(size_t)i * 128 + t];
            for (int o = 0; o < 3; o++) b[o] += v * slopes[(size_t)i * 3 + o];
        }
        for (int o = 0; o < 3; o++) out[o * 128 + t] = b[o];
    }
    out += 3 * 128;
    if (t < 67) {
        float b = 0;
        for (int i = from[p]; i < to[p]; i++) b += t < 32 ? of_first[(size_t)i * 32 + t] : t < 64 ? of_second[(size_t)i * 32 + t - 32] : slopes[(size_t)i * 3 + t - 64];
        out[t] = b;
    }
}

// From the slopes of the products to those of the sums.
__global__ void slopes_kernel(const vec4* slopes, const short4* kept, half4* out, float scale, int n) {
    int i = blockIdx.x, side = threadIdx.x >> 7, u = threadIdx.x & 127, r = side ? n + i : i;
    vec4 g = slopes[(size_t)i * LANES + side * 128 + u] * (scale / 255);
    size_t at = (size_t)r * LANES + u;
    short4 p = kept[at], q = kept[at + 128];
    int a[4] = {p.x, p.y, p.z, p.w}, b[4] = {q.x, q.y, q.z, q.w};
    half4 ga, gb;
    for (int j = 0; j < 4; j++) {
        // a sum beyond its limits has no slope, but its partner still counts it
        ga[j] = a[j] < 0 || a[j] > 255 ? 0.0f : g[j] * min(max(b[j], 0), 255);
        gb[j] = b[j] < 0 || b[j] > 255 ? 0.0f : g[j] * min(max(a[j], 0), 255);
    }
    out[at] = ga; out[at + 128] = gb;
}

// Rows that are active in many positions are added up in parts first.
__global__ void parts_kernel(const half4* slopes, const int* who, const int* part_from, const int* part_to, vec4* parts) {
    int p = blockIdx.x, t = threadIdx.x;
    vec4 g = {0, 0, 0, 0};
    for (int k = part_from[p]; k < part_to[p]; k++) g += __builtin_convertvector(slopes[(size_t)who[k] * LANES + t], vec4);
    parts[(size_t)p * LANES + t] = g;
}

struct Step { float rate, more, b1, b2, c1, c2, eps, scale; int pieces; };

__global__ void adam_kernel(const half4* slopes, const int* who, const int* row_from, const int* first_part, const vec4* parts, vec4* w, vec4* m, vec4* v, uint32_t* rounded, Step s) {
    int row = blockIdx.x, t = threadIdx.x;
    int from = row_from[row], to = row_from[row + 1];
    vec4 g = {0, 0, 0, 0};
    if (to - from > CHUNK)
        for (int p = first_part[row]; p < first_part[row + 1]; p++) g += parts[(size_t)p * LANES + t];
    else
        for (int k = from; k < to; k++) g += __builtin_convertvector(slopes[(size_t)who[k] * LANES + t], vec4);
    g *= s.scale;
    size_t at = (size_t)row * LANES + t;
    vec4 a = m[at] * s.b1 + g * (1 - s.b1), b = v[at] * s.b2 + g * g * (1 - s.b2), x = w[at];
    float rate = row < s.pieces ? s.rate * s.more : s.rate;
    uint32_t q = 0;
    for (int i = 0; i < 4; i++) {
        float y = x[i] - rate * (a[i] * s.c1) / (sqrtf(b[i] * s.c2) + s.eps);
        y = fminf(fmaxf(y, -127 / 255.0f), 127 / 255.0f);
        x[i] = y;
        q |= (uint32_t)((int)rintf(y * 255) + 128) << 8 * i;
    }
    m[at] = a; v[at] = b; w[at] = x; rounded[at] = q;
}

__global__ void round_kernel(const float* w, uint32_t* rounded) {
    size_t at = (size_t)blockIdx.x * LANES + threadIdx.x;
    uint32_t q = 0;
    for (int i = 0; i < 4; i++) q |= (uint32_t)((int)rintf(fminf(fmaxf(w[4 * at + i] * 255, -127.0f), 127.0f)) + 128) << 8 * i;
    rounded[at] = q;
}

extern "C" {
void generate(const void* records, int n, int stride, int zones, const void* blocks, const void* ways, int attacks, int base, void* list, void* count) {
    generate_kernel<<<(n + 63) / 64, 64>>>((const uint8_t*)records, n, stride, zones, (const int*)blocks, (const int*)ways, attacks, base, (int*)list, (int*)count);
}
void pack(const void* list, const void* count, const void* begin, int rows, int stride, void* numbers, void* who) {
    pack_kernel<<<(rows + 63) / 64, 64>>>((const int*)list, (const int*)count, (const int*)begin, rows, stride, (int*)numbers, (int*)who);
}
void sums(const void* weights, const void* numbers, const void* begin, const void* count, const void* bias, void* out, int rows) {
    sums_kernel<<<rows, LANES>>>((const uint32_t*)weights, (const int*)numbers, (const int*)begin, (const int*)count, (const float*)bias, (float*)out);
}
void products(const void* weights, const void* numbers, const void* begin, const void* count, const void* bias, void* kept, void* out, const void* direct, const void* stack, void* straight, int n) {
    products_kernel<<<n, LANES>>>((const uint32_t*)weights, (const int*)numbers, (const int*)begin, (const int*)count, (const short4*)bias, (short4*)kept, (vec4*)out, (const float*)direct, (const int*)stack, (float*)straight, n);
}
void layers(const void* x, const void* stack, const void* w1, const void* b1, const void* w2, const void* b2, const void* w3, const void* b3, void* first, void* second, void* curved, void* out, int n) {
    layers_kernel<<<n, 32>>>((const float*)x, (const int*)stack, (const float*)w1, (const float*)b1, (const float*)w2, (const float*)b2, (const float*)w3, (const float*)b3, (float*)first, (float*)second, (float*)curved, (float*)out, n);
}
void layers_back(const void* slopes, const void* stack, const void* w1, const void* w2, const void* w3, const void* first, const void* second, void* of_first, void* of_second, void* of_x, int n) {
    back_kernel<<<n, LANES>>>((const float*)slopes, (const int*)stack, (const float*)w1, (const float*)w2, (const float*)w3, (const float*)first, (const float*)second, (float*)of_first, (float*)of_second, (vec4*)of_x, n);
}
void layers_weights(const void* x, const void* curved, const void* of_first, const void* of_second, const void* slopes, const void* from, const void* to, void* parts, int count) {
    weights_kernel<<<count, LANES>>>((const vec4*)x, (const float*)curved, (const float*)of_first, (const float*)of_second, (const float*)slopes, (const int*)from, (const int*)to, (float*)parts);
}
void slopes(const void* from, const void* kept, void* out, float scale, int n) { slopes_kernel<<<n, LANES>>>((const vec4*)from, (const short4*)kept, (half4*)out, scale, n); }
void parts(const void* slopes, const void* who, const void* from, const void* to, void* out, int count) {
    if (count) parts_kernel<<<count, LANES>>>((const half4*)slopes, (const int*)who, (const int*)from, (const int*)to, (vec4*)out);
}
void adam(const void* slopes, const void* who, const void* row_from, const void* first_part, const void* parts, void* w, void* m, void* v, void* rounded, int rows, const Step* s) {
    adam_kernel<<<rows, LANES>>>((const half4*)slopes, (const int*)who, (const int*)row_from, (const int*)first_part, (const vec4*)parts, (vec4*)w, (vec4*)m, (vec4*)v, (uint32_t*)rounded, *s);
}
void round_all(const void* w, void* rounded, int rows) { round_kernel<<<rows, LANES>>>((const float*)w, (uint32_t*)rounded); }
int failed() { return hipGetLastError(); }
}
