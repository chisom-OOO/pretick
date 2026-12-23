// pretick: DeepLOB with the answer mostly computed before the tick arrives.
//
// Two ways to run the same network, sharing the same kernels:
//   full(window)  reads all 100 rows, every time. The usual way, and the reference.
//   tick(row)     takes one new row. Everything that did not depend on that row was
//                 already done by prepare(), so only the "tick-critical" part is left.
// Both add numbers up in the same order, so the outputs are bit-for-bit identical.
//
// No dependencies and no heap use: the file also compiles to bare WebAssembly.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace pretick {

// ---------------------------------------------------------------- vectors
#if defined(__AVX512F__)
constexpr int VW = 16;
#elif defined(__AVX2__)
constexpr int VW = 8;
#else
constexpr int VW = 4;
#endif
typedef float V __attribute__((vector_size(VW * 4), aligned(4), may_alias));
typedef int32_t I __attribute__((vector_size(VW * 4), aligned(4), may_alias));
#define PT_INLINE inline __attribute__((always_inline))

PT_INLINE V load(const float* p) { return *reinterpret_cast<const V*>(p); }
PT_INLINE void store(float* p, V v) { *reinterpret_cast<V*>(p) = v; }
PT_INLINE V splat(float x) { return x - V{}; }
PT_INLINE V vmin(V a, V b) { return a < b ? a : b; }
PT_INLINE V vmax(V a, V b) { return a > b ? a : b; }

// e^x, Cephes polynomial, about 1 ulp over the range used here.
PT_INLINE V vexp(V x) {
    x = vmin(vmax(x, splat(-87.3f)), splat(88.0f));
    V k = x * 1.44269504088896341f;
    I n = __builtin_convertvector(k + (k < 0 ? splat(-0.5f) : splat(0.5f)), I);
    V f = __builtin_convertvector(n, V);
    x = x - f * 0.693359375f;
    x = x - f * -2.12194440e-4f;
    V p = splat(1.9875691500e-4f);
    p = p * x + 1.3981999507e-3f;
    p = p * x + 8.3334519073e-3f;
    p = p * x + 4.1665795894e-2f;
    p = p * x + 1.6666665459e-1f;
    p = p * x + 5.0000001201e-1f;
    p = p * x * x + x + 1.0f;
    return p * reinterpret_cast<V>((n + 127) << 23);
}
PT_INLINE V vsigmoid(V x) { return 1.0f / (1.0f + vexp(-x)); }
PT_INLINE V vtanh(V x) {
    V a = x < 0 ? -x : x, z = x * x;
    V big = 1.0f - 2.0f / (1.0f + vexp(a + a));
    V p = splat(-5.70498872745e-3f);
    p = p * z + 2.06390887954e-2f;
    p = p * z - 5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z - 3.33332819422e-1f;
    V small = p * z * x + x;
    return a < 0.625f ? small : (x < 0 ? -big : big);
}

// ---------------------------------------------------------------- kernels
// y[p][0..OUT) += sum_j w[j][0..OUT) * x[p][j], for P positions side by side.
// Positions are interleaved only to keep the CPU's multiply-add units full.
template <int OUT, int P>
PT_INLINE void madd_block(float* y, int ys, const float* w, int ws, const float* x, int xs, int nin) {
    constexpr int R = OUT / VW;
    V a[P][R];
    for (int p = 0; p < P; p++)
        for (int r = 0; r < R; r++) a[p][r] = load(y + p * ys + r * VW);
    for (int j = 0; j < nin; j++)
        for (int p = 0; p < P; p++) {
            V b = splat(x[p * xs + j]);
            for (int r = 0; r < R; r++) a[p][r] += b * load(w + j * ws + r * VW);
        }
    for (int p = 0; p < P; p++)
        for (int r = 0; r < R; r++) store(y + p * ys + r * VW, a[p][r]);
}

// Same, for `np` positions of a layer with OUT outputs.
template <int OUT>
inline void madd(float* y, const float* w, const float* x, int xs, int nin, int np = 1) {
    constexpr int CH = OUT < 8 * VW ? OUT : 8 * VW;       // outputs per pass
    constexpr int P = CH >= 8 * VW ? 1 : 8 * VW / CH;     // positions per pass
    int p = 0;
    for (; p + P <= np; p += P)
        for (int o = 0; o < OUT; o += CH)
            madd_block<CH, P>(y + p * OUT + o, OUT, w + o, OUT, x + p * xs, xs, nin);
    for (; p < np; p++)
        for (int o = 0; o < OUT; o += CH)
            madd_block<CH, 1>(y + p * OUT + o, OUT, w + o, OUT, x + p * xs, xs, nin);
}

inline void copy(float* d, const float* s, int n) { for (int i = 0; i < n; i++) d[i] = s[i]; }
inline void fill(float* d, float v, int n) { for (int i = 0; i < n; i++) d[i] = v; }

// ---------------------------------------------------------------- weights
constexpr int T = 100, D = 40, C = 32, F = 64, H = 64, CLASSES = 3;
constexpr int FEAT = T - 18;                               // 82 rows reach the LSTM
constexpr int W1 = 20, W2 = 10;                            // widths after blocks 1 and 2

template <int K, int NIN, int NOUT>
struct Layer {                                             // w[k][in][out], oldest row first
    float w[K][NIN][NOUT], bias[NOUT], scale[NOUT], shift[NOUT];
    // activation then batch norm (a fixed scale and shift at inference time)
    template <bool TANH>
    inline void finish(float* out, const float* acc, int np = 1) const {
        for (int p = 0; p < np; p++)
            for (int i = 0; i < NOUT; i += VW) {
                V a = load(acc + p * NOUT + i);
                a = TANH ? vtanh(a) : (a < 0 ? a * 0.01f : a);
                store(out + p * NOUT + i, a * load(scale + i) + load(shift + i));
            }
    }
    inline void start(float* acc, int np = 1) const { for (int p = 0; p < np; p++) copy(acc + p * NOUT, bias, NOUT); }
};

struct Weights {
    Layer<1, 2, C> c1a;  Layer<4, C, C> c1b, c1c;
    Layer<1, 2 * C, C> c2a;  Layer<4, C, C> c2b, c2c;
    Layer<1, W2 * C, C> c3a;  Layer<4, C, C> c3b, c3c;
    Layer<1, C, F> p1;  Layer<3, F, F> q1;                 // inception branch 1
    Layer<1, C, F> p2;  Layer<5, F, F> q2;                 // inception branch 2
    Layer<1, C, F> r;                                      // inception branch 3, after max-pool
    float wq1[F][4 * H], wr[F][4 * H], wq2[F][4 * H], wh[H][4 * H], lbias[4 * H];
    float fc[H][4], fcb[4];                                // padded from 3 to 4 classes
};
constexpr size_t WEIGHT_FLOATS = sizeof(Weights) / 4;

struct LstmState { float h[H], c[H]; };

// ---------------------------------------------------------------- engine
class Engine {
public:
    Weights w;

    void reset() {
        char* p = reinterpret_cast<char*>(&s_);
        for (size_t i = 0; i < sizeof(s_); i++) p[i] = 0;
        for (auto& c : s_.conv32)
            for (auto& a : c.acc) for (int i = 0; i < W1; i++) fill(a + i * C, 0, C);
        start_conv(w.c1b, s_.conv32[0], W1); start_conv(w.c1c, s_.conv32[1], W1);
        start_conv(w.c2b, s_.conv32[2], W2); start_conv(w.c2c, s_.conv32[3], W2);
        start_conv(w.c3b, s_.conv32[4], 1);  start_conv(w.c3c, s_.conv32[5], 1);
        for (int i = 0; i < 8; i++) { w.q1.start(s_.q1acc[i]); w.q2.start(s_.q2acc[i]); }
        s_.n = -1;
    }

    // One new order-book row in, class scores out. Returns true once 100 rows have been seen.
    bool tick(const float* x, float* out) {
        prepare_critical();
        const int n = ++s_.n;
        Cols& k = s_.cols[n & 1];
        point(w.c1a, k.a1, x, 2, 2, W1, false);
        newest(w.c1b, s_.conv32[0], n, k.a1, k.b1, W1, false);
        newest(w.c1c, s_.conv32[1], n, k.b1, k.c1, W1, false);
        point(w.c2a, k.a2, k.c1, 2 * C, 2 * C, W2, true);
        newest(w.c2b, s_.conv32[2], n, k.a2, k.b2, W2, true);
        newest(w.c2c, s_.conv32[3], n, k.b2, k.c2, W2, true);
        point(w.c3a, k.a3, k.c2, W2 * C, W2 * C, 1, false);
        newest(w.c3b, s_.conv32[4], n, k.a3, k.b3, 1, false);
        float* f = s_.f[n & 127];
        newest(w.c3c, s_.conv32[5], n, k.b3, f, 1, false);

        // Inception. Rows n and n-1 see the edge of the window; row n-2 is now final.
        float *p1 = s_.p1[n & 127], *p2 = s_.p2[n & 127];
        point(w.p1, p1, f, C, C, 1, false);
        point(w.p2, p2, f, C, C, 1, false);
        const float *f1 = s_.f[(n - 1) & 127], *f2 = s_.f[(n - 2) & 127];
        float un[3][F], um[3][F], u2q2[F], m[C];           // [q1, r, q2]
        madd<F>(q1acc(n), w.q1.w[1][0], p1, F, F);      w.q1.template finish<false>(un[0], q1acc(n));
        madd<F>(q1acc(n - 1), w.q1.w[2][0], p1, F, F);  w.q1.template finish<false>(um[0], q1acc(n - 1));
        madd<F>(q2acc(n), w.q2.w[2][0], p2, F, F);      w.q2.template finish<false>(un[2], q2acc(n));
        madd<F>(q2acc(n - 1), w.q2.w[3][0], p2, F, F);  w.q2.template finish<false>(um[2], q2acc(n - 1));
        madd<F>(q2acc(n - 2), w.q2.w[4][0], p2, F, F);  w.q2.template finish<false>(u2q2, q2acc(n - 2));
        pool(m, f1, f, nullptr);  point(w.r, un[1], m, C, C, 1, false);
        pool(m, f2, f1, f);       point(w.r, um[1], m, C, C, 1, false);

        // Row n-2 is final: finish its LSTM input sum, shared by every open window.
        madd<4 * H>(s_.base[(n - 2) & 127], w.wq2[0], u2q2, F, F);
        copy(s_.q1last, um[0], F); copy(s_.rlast, um[1], F);   // row n-1, final for q1 and r
        s_.critical_due = true;  s_.lo = 0;

        if (n < T - 1) return false;
        LstmState st = s_.st[(n - FEAT + 1) & 127];
        float g[4 * H];
        lstm_step(st, s_.base[(n - 2) & 127]);
        lstm_input(g, um[0], um[1], um[2]); lstm_step(st, g);
        lstm_input(g, un[0], un[1], un[2]); lstm_step(st, g);
        head(out, st);
        return true;
    }

    // The part the *next* tick will wait for. Call it first; it is short.
    void prepare_critical() {
        if (!s_.critical_due) { if (s_.n >= 0) ready_state(s_.n + 1); return; }
        const int n = s_.n;
        if (s_.rest_due) rest(n - 1);
        const Cols& k = s_.cols[n & 1];
        accumulate(w.c1b, s_.conv32[0], n + 1, 2, k.a1, W1);
        accumulate(w.c1c, s_.conv32[1], n + 1, 2, k.b1, W1);
        accumulate(w.c2b, s_.conv32[2], n + 1, 2, k.a2, W2);
        accumulate(w.c2c, s_.conv32[3], n + 1, 2, k.b2, W2);
        accumulate(w.c3b, s_.conv32[4], n + 1, 2, k.a3, 1);
        accumulate(w.c3c, s_.conv32[5], n + 1, 2, k.b3, 1);
        w.q1.start(q1acc(n + 1)); madd<F>(q1acc(n + 1), w.q1.w[0][0], s_.p1[n & 127], F, F);
        madd<F>(q2acc(n + 1), w.q2.w[1][0], s_.p2[n & 127], F, F);
        float* b = s_.base[(n - 1) & 127];
        copy(b, w.lbias, 4 * H);
        madd<4 * H>(b, w.wq1[0], s_.q1last, F, F);
        madd<4 * H>(b, w.wr[0], s_.rlast, F, F);
        s_.critical_due = false; s_.rest_due = true;
        if (n >= 3 + 18) open_window(n - 3);
        ready_state(n + 1);
    }

    // Everything else that can be done early. Returns true if some is still left.
    // `steps` caps the LSTM steps done in this call, so a caller can poll the feed between calls.
    bool prepare(int steps = 1 << 30) {
        if (s_.n < 0) return false;
        prepare_critical();
        if (s_.rest_due) rest(s_.n);
        const int last = s_.n - 2;                         // newest final row
        for (int s = s_.lo > s_.n - FEAT + 2 ? s_.lo : s_.n - FEAT + 2; s <= s_.n - 3; s++) {
            if (s < 18) continue;
            while (s_.next[s & 127] <= last) {
                if (steps-- <= 0) { s_.lo = s; return true; }
                advance(s);
            }
        }
        s_.lo = 0;
        return false;
    }

    // The usual way: run the network over a whole 100 x 40 window.
    void full(const float* x, float* out) {
        Full& z = z_;
        for (int t = 0; t < T; t++) point(w.c1a, z.a[t], x + t * D, 2, 2, W1, false);
        conv_all(w.c1b, z.a, z.b, 97, W1, false);
        conv_all(w.c1c, z.b, z.a, 94, W1, false);
        for (int t = 0; t < 94; t++) point(w.c2a, z.b[t], z.a[t], 2 * C, 2 * C, W2, true);
        conv_all(w.c2b, z.b, z.a, 91, W2, true);
        conv_all(w.c2c, z.a, z.b, 88, W2, true);
        for (int t = 0; t < 88; t++) point(w.c3a, z.a[t], z.b[t], W2 * C, W2 * C, 1, false);
        conv_all(w.c3b, z.a, z.b, 85, 1, false);
        conv_all(w.c3c, z.b, z.a, FEAT, 1, false);
        for (int t = 0; t < FEAT; t++) {
            point(w.p1, z.p1[t], z.a[t], C, C, 1, false);
            point(w.p2, z.p2[t], z.a[t], C, C, 1, false);
        }
        LstmState st; fill(st.h, 0, H); fill(st.c, 0, H);
        for (int t = 0; t < FEAT; t++) {
            float acc[F], q1[F], q2[F], r[F], m[C], g[4 * H];
            w.q1.start(acc);
            for (int k = 0; k < 3; k++) if (unsigned(t + k - 1) < unsigned(FEAT)) madd<F>(acc, w.q1.w[k][0], z.p1[t + k - 1], F, F);
            w.q1.template finish<false>(q1, acc);
            w.q2.start(acc);
            for (int k = 0; k < 5; k++) if (unsigned(t + k - 2) < unsigned(FEAT)) madd<F>(acc, w.q2.w[k][0], z.p2[t + k - 2], F, F);
            w.q2.template finish<false>(q2, acc);
            pool(m, z.a[t], t ? z.a[t - 1] : nullptr, t + 1 < FEAT ? z.a[t + 1] : nullptr);
            point(w.r, r, m, C, C, 1, false);
            lstm_input(g, q1, r, q2);
            lstm_step(st, g);
        }
        head(out, st);
    }

private:
    struct Conv { float acc[4][W1 * C]; };                 // sums under way for the next rows
    struct Cols { float a1[W1 * C], b1[W1 * C], c1[W1 * C], a2[W2 * C], b2[W2 * C], c2[W2 * C], a3[C], b3[C]; };
    struct State {
        Conv conv32[6];
        Cols cols[2];
        float f[128][C], p1[128][F], p2[128][F], q1acc[8][F], q2acc[8][F];
        float q1last[F], rlast[F];
        float base[128][4 * H];                            // LSTM input sums of final rows
        LstmState st[128];                                 // one open LSTM per future window
        int next[128];                                     // next row each of them still has to read
        int n, lo; bool critical_due, rest_due;
    } s_;
    struct Full { float a[T][W1 * C], b[T][W1 * C], p1[T][F], p2[T][F]; } z_;

    float* q1acc(int t) { return s_.q1acc[t & 7]; }
    float* q2acc(int t) { return s_.q2acc[t & 7]; }

    template <class L> void start_conv(const L& l, Conv& c, int np) { for (auto& a : c.acc) l.start(a, np); }

    template <int NIN, int NOUT>
    static void point(const Layer<1, NIN, NOUT>& l, float* y, const float* x, int xs, int nin, int np, bool th) {
        float acc[W1 * F];
        l.start(acc, np); madd<NOUT>(acc, l.w[0][0], x, xs, nin, np);
        th ? l.template finish<true>(y, acc, np) : l.template finish<false>(y, acc, np);
    }
    // add the newest input row to the waiting sum for row t and finish it
    static void newest(const Layer<4, C, C>& l, Conv& c, int t, const float* x, float* y, int np, bool th) {
        float* a = c.acc[t & 3];
        madd<C>(a, l.w[3][0], x, C, C, np);
        th ? l.template finish<true>(y, a, np) : l.template finish<false>(y, a, np);
        l.start(a, np);                                    // slot is reused for row t+4
    }
    static void accumulate(const Layer<4, C, C>& l, Conv& c, int t, int k, const float* x, int np) {
        madd<C>(c.acc[t & 3], l.w[k][0], x, C, C, np);
    }
    // older kernel rows for the sums of rows n+2 and n+3
    void rest(int n) {
        const Cols& k = s_.cols[n & 1];
        const float* in[6] = {k.a1, k.b1, k.a2, k.b2, k.a3, k.b3};
        const Layer<4, C, C>* l[6] = {&w.c1b, &w.c1c, &w.c2b, &w.c2c, &w.c3b, &w.c3c};
        const int np[6] = {W1, W1, W2, W2, 1, 1};
        for (int i = 0; i < 6; i++) {
            accumulate(*l[i], s_.conv32[i], n + 2, 1, in[i], np[i]);
            accumulate(*l[i], s_.conv32[i], n + 3, 0, in[i], np[i]);
        }
        w.q2.start(q2acc(n + 2)); madd<F>(q2acc(n + 2), w.q2.w[0][0], s_.p2[n & 127], F, F);
        s_.rest_due = false;
    }
    template <size_t N>
    static void conv_all(const Layer<4, C, C>& l, const float (&in)[N][W1 * C], float (&out)[N][W1 * C], int rows, int np, bool th) {
        float acc[W1 * C];
        for (int t = 0; t < rows; t++) {
            l.start(acc, np);
            for (int k = 0; k < 4; k++) madd<C>(acc, l.w[k][0], in[t + k], C, C, np);
            th ? l.template finish<true>(out[t], acc, np) : l.template finish<false>(out[t], acc, np);
        }
    }
    static void pool(float* m, const float* a, const float* b, const float* c) {
        for (int i = 0; i < C; i++) {
            float v = a[i];
            if (b && b[i] > v) v = b[i];
            if (c && c[i] > v) v = c[i];
            m[i] = v;
        }
    }
    void lstm_input(float* g, const float* q1, const float* r, const float* q2) const {
        copy(g, w.lbias, 4 * H);
        madd<4 * H>(g, w.wq1[0], q1, F, F); madd<4 * H>(g, w.wr[0], r, F, F); madd<4 * H>(g, w.wq2[0], q2, F, F);
    }
    void lstm_step(LstmState& s, const float* base) const {
        float g[4 * H]; copy(g, base, 4 * H);
        madd<4 * H>(g, w.wh[0], s.h, H, H);
        for (int i = 0; i < H; i += VW) {
            V c = vsigmoid(load(g + H + i)) * load(s.c + i) + vsigmoid(load(g + i)) * vtanh(load(g + 2 * H + i));
            store(s.c + i, c);
            store(s.h + i, vsigmoid(load(g + 3 * H + i)) * vtanh(c));
        }
    }
    void head(float* out, const LstmState& s) const {
        float a[4]; copy(a, w.fcb, 4);
        for (int j = 0; j < H; j++) for (int k = 0; k < 4; k++) a[k] += w.fc[j][k] * s.h[j];
        for (int k = 0; k < CLASSES; k++) out[k] = a[k];
    }
    void advance(int s) { int& t = s_.next[s & 127]; lstm_step(s_.st[s & 127], s_.base[t & 127]); t++; }
    // bring the window that the tick n will close up to row n-3
    void ready_state(int n) {
        int s = n - FEAT + 1;
        if (s >= 18) while (s_.next[s & 127] <= n - 3) advance(s);
    }
    // A window starting at row s sees zero padding on its left, so its first two rows are its own.
    void open_window(int s) {
        float acc[F], q1[F], q2[F], r[F], m[C], g[4 * H];
        LstmState& st = s_.st[s & 127];
        fill(st.h, 0, H); fill(st.c, 0, H);
        for (int t = s; t < s + 2; t++) {
            w.q1.start(acc);
            for (int k = 0; k < 3; k++) if (t + k - 1 >= s) madd<F>(acc, w.q1.w[k][0], s_.p1[(t + k - 1) & 127], F, F);
            w.q1.template finish<false>(q1, acc);
            w.q2.start(acc);
            for (int k = 0; k < 5; k++) if (t + k - 2 >= s) madd<F>(acc, w.q2.w[k][0], s_.p2[(t + k - 2) & 127], F, F);
            w.q2.template finish<false>(q2, acc);
            pool(m, s_.f[t & 127], t > s ? s_.f[(t - 1) & 127] : nullptr, s_.f[(t + 1) & 127]);
            point(w.r, r, m, C, C, 1, false);
            lstm_input(g, q1, r, q2);
            lstm_step(st, g);
        }
        s_.next[s & 127] = s + 2;
    }
};

}  // namespace pretick
