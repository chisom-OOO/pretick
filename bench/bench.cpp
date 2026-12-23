// Latency benchmark. usage: bench model.bin rows.f32 [n_ticks]
// Prints JSON: per-tick latency for both engines, and a replay at fixed arrival rates.
#include "../cpp/pretick.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
using namespace pretick;
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static std::vector<float> slurp(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); std::vector<float> v(ftell(f) / 4); rewind(f);
    if (fread(v.data(), 4, v.size(), f) != v.size()) exit(1);
    fclose(f); return v;
}
static void stats(const char* name, std::vector<double> v, bool last = false) {
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, size_t(p * v.size()))]; };
    double m = 0; for (double x : v) m += x;
    printf("  \"%s\": {\"mean\": %.3f, \"p50\": %.3f, \"p90\": %.3f, \"p99\": %.3f, \"p999\": %.3f, \"max\": %.3f, \"n\": %zu}%s\n",
           name, m / v.size(), q(.5), q(.9), q(.99), q(.999), v.back(), v.size(), last ? "" : ",");
}
int main(int argc, char** argv) {
    auto wts = slurp(argv[1]), X = slurp(argv[2]);
    int n = std::min<int>(X.size() / D, argc > 3 ? atoi(argv[3]) : 50000);
    auto* e = static_cast<Engine*>(aligned_alloc(64, (sizeof(Engine) + 63) / 64 * 64));
    if (wts.size() != WEIGHT_FLOATS) { fprintf(stderr, "wrong model file\n"); return 1; }
    memcpy(&e->w, wts.data(), wts.size() * 4);
    float y[3], z[3]; long bad = 0;
    std::vector<double> tick, crit, rest, full;
    e->reset();
    for (int i = 0; i < n; i++) {
        const float* row = &X[size_t(i) * D];
        auto a = Clock::now(); bool ok = e->tick(row, y);
        auto b = Clock::now(); e->prepare_critical();
        auto c = Clock::now(); e->prepare();
        auto d = Clock::now();
        if (i >= 1000 && ok) { tick.push_back(us(a, b)); crit.push_back(us(b, c)); rest.push_back(us(c, d)); }
    }
    int nf = std::min(n, 11000);
    e->reset();
    for (int i = 0; i < nf; i++) {
        bool ok = e->tick(&X[size_t(i) * D], y); e->prepare();
        if (!ok) continue;
        auto a = Clock::now(); e->full(&X[size_t(i - T + 1) * D], z); auto b = Clock::now();
        if (i >= 1000) full.push_back(us(a, b));
        bad += memcmp(y, z, 12) != 0;
    }
    printf("{\n  \"vector_width\": %d, \"mismatches\": %ld,\n", VW, bad);
    stats("tick", tick); stats("prepare_critical", crit); stats("prepare_rest", rest); stats("full", full);
    // Replay: ticks arrive every `gap` us no matter what. Latency counts any queueing.
    printf("  \"replay\": [\n");
    const double gaps[] = {5000, 3000, 2000, 1500, 1200, 1000, 700, 500, 300, 200, 150, 120, 100, 90, 80, 70, 60};
    bool first = true;
    for (int mode = 0; mode < 2; mode++) for (double gap : gaps) {
        int m = gap >= 1000 ? 1500 : 4000; std::vector<double> lat;
        e->reset(); for (int i = 0; i < 200; i++) { e->tick(&X[size_t(i) * D], y); e->prepare(); }
        auto t0 = Clock::now();
        for (int i = 0; i < m; i++) {
            double due = i * gap;
            if (mode == 0) { e->prepare_critical(); while (us(t0, Clock::now()) < due && e->prepare(4)) {} }
            while (us(t0, Clock::now()) < due) {}
            if (mode == 0) e->tick(&X[size_t(200 + i) * D], y); else e->full(&X[size_t(200 + i - T + 1) * D], y);
            lat.push_back(us(t0, Clock::now()) - due);
        }
        std::sort(lat.begin(), lat.end());
        printf("%s    {\"engine\": \"%s\", \"gap_us\": %g, \"p50\": %.2f, \"p99\": %.2f}", first ? "" : ",\n", mode ? "full" : "pretick", gap, lat[m / 2], lat[size_t(m * .99)]);
        first = false;
    }
    printf("\n  ]\n}\n");
}
