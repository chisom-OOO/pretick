// Plain C interface: used from Python (ctypes) and from the browser (WebAssembly).
#include "pretick.hpp"
#if defined(_WIN32)
#define PT_API extern "C" __declspec(dllexport)
#else
#define PT_API extern "C" __attribute__((visibility("default")))
#endif
#if defined(__wasm__)
static pretick::Engine g_engine[1];
static float g_buf[8192];
PT_API void* pt_engine() { return g_engine; }
PT_API float* pt_buffer() { return g_buf; }
extern "C" void* memset(void* d, int v, size_t n) { char* p = (char*)d; while (n--) *p++ = (char)v; return d; }
extern "C" void* memcpy(void* d, const void* s, size_t n) { char* p = (char*)d; const char* q = (const char*)s; while (n--) *p++ = *q++; return d; }
#endif
using E = pretick::Engine;
PT_API size_t pt_sizeof() { return sizeof(E); }
PT_API size_t pt_weight_floats() { return pretick::WEIGHT_FLOATS; }
PT_API float* pt_weights(void* e) { return reinterpret_cast<float*>(&static_cast<E*>(e)->w); }
PT_API void pt_reset(void* e) { static_cast<E*>(e)->reset(); }
PT_API int pt_tick(void* e, const float* row, float* out) { return static_cast<E*>(e)->tick(row, out); }
PT_API void pt_prepare_critical(void* e) { static_cast<E*>(e)->prepare_critical(); }
PT_API int pt_prepare(void* e, int steps) { return static_cast<E*>(e)->prepare(steps); }
PT_API void pt_full(void* e, const float* window, float* out) { static_cast<E*>(e)->full(window, out); }
PT_API int pt_vector_width() { return pretick::VW; }
// n rows in, scores for each row from the 100th on. mode 0: streaming, 1: full window every row.
PT_API void pt_run(void* e, const float* rows, int n, float* out, int mode) {
    E* g = static_cast<E*>(e);
    if (mode) { for (int i = pretick::T - 1; i < n; i++) g->full(rows + (i - pretick::T + 1) * pretick::D, out + (i - pretick::T + 1) * 3); return; }
    g->reset();
    for (int i = 0; i < n; i++) {
        float y[3];
        if (g->tick(rows + i * pretick::D, y)) pretick::copy(out + (i - pretick::T + 1) * 3, y, 3);
        g->prepare();
    }
}
