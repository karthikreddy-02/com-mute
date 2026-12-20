// Single-stream, single-thread CPU benchmark for the small causal OVC network.
// The Python driver supplies a precomputed enrollment and fixed-size float arrays.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int D = 128, H = 256, N = 256, hops = 1005;

std::vector<float> read_data(int n) {
    std::vector<float> values(n);
    if (fread(values.data(), sizeof(float), n, stdin) != static_cast<size_t>(n)) {
        std::exit(2);
    }
    return values;
}

template<int In, int Out>
struct Dense {
    std::vector<float> weight = read_data(In * Out);
    std::vector<float> bias = read_data(Out);
    void operator()(const float *x, float *y) const {
        std::copy(bias.begin(), bias.end(), y);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, Out, In, 1, weight.data(), In,
                    x, 1, 1, y, 1);
    }
};

template<int Width>
struct Norm {
    std::vector<float> weight = read_data(Width);
    std::vector<float> bias = read_data(Width);
    void operator()(const float *x, float *y) const {
        float mean = 0, variance = 0;
        for (int i=0; i<Width; ++i) mean += x[i];
        mean /= Width;
        for (int i=0; i<Width; ++i) variance += (x[i]-mean)*(x[i]-mean);
        const float scale = 1 / std::sqrt(variance/Width + 1e-5f);
        for (int i=0; i<Width; ++i) y[i] = (x[i]-mean)*scale*weight[i] + bias[i];
    }
};

template<int Width>
void activate(float *x, bool silu) {
    float exponent[Width];
    constexpr int n = Width;
    for (int i=0; i<n; ++i) exponent[i] = -x[i];
    vvexpf(exponent, exponent, &n);
    for (int i=0; i<n; ++i) x[i] = (silu ? x[i] : 1.f) / (1.f + exponent[i]);
}

struct Block {
    Norm<D> norm;
    Dense<D,3*H> expand;
    std::vector<float> kernel = read_data(4*2*H);
    std::vector<float> bias = read_data(2*H);
    Dense<H,D> project;
    float history[4][2*H] = {};
    float state[H] = {};
    int slot = 0;

    void operator()(float *x) {
        float normalized[D], y[3*H], local[2*H], projected[D];
        norm(x, normalized);
        expand(normalized, y);
        std::copy_n(y, 2*H, history[slot]);
        slot = (slot+1) % 4;
        std::copy(bias.begin(), bias.end(), local);
        for (int j=0; j<4; ++j) {
            const float *past = history[(slot+j)%4];
            for (int i=0; i<2*H; ++i) local[i] += kernel[j*2*H+i]*past[i];
        }
        activate<2*H>(local, true);
        activate<H>(local, false);
        float *z = y + 2*H;
        activate<H>(z, true);
        for (int i=0; i<H; ++i) {
            state[i] += local[i]*(local[i+H]-state[i]);
            z[i] *= state[i];
        }
        project(z, projected);
        for (int i=0; i<D; ++i) x[i] += projected[i];
    }
};

struct Stream {
    std::vector<float> embedding = read_data(D);
    Dense<32,N> encoder;
    Norm<N> norm;
    Dense<N,D> input;
    std::array<Block,15> blocks;
    Dense<D,N> mask;
    Dense<N,32> decoder;
    float frame[32] = {}, tail[16] = {};

    void hop(const float *audio, float *output) {
        float features[N], normalized[N], x[D], gains[N], decoded[32];
        std::copy_n(frame+16, 16, frame);
        std::copy_n(audio, 16, frame+16);
        encoder(frame, features);
        for (float &value : features) value = std::max(0.f, value);
        norm(features, normalized);
        input(normalized, x);
        for (int j=0; j<15; ++j) {
            blocks[j](x);
            if (j == 7) for (int i=0; i<D; ++i) x[i] *= embedding[i];
        }
        mask(x, gains);
        activate<N>(gains, false);
        for (int i=0; i<N; ++i) features[i] *= gains[i];
        decoder(features, decoded);
        for (int i=0; i<16; ++i) {
            output[i] = tail[i]+decoded[i];
            tail[i] = decoded[i+16];
        }
    }
};
}

int main() {
    if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) != 0) return 3;
    Stream stream;
    auto samples = read_data(hops * 16);
    std::vector<float> output(hops * 16), times(hops);
    using Clock = std::chrono::steady_clock;
    for (int i=0; i<hops; ++i) {
        auto begin = Clock::now();
        stream.hop(samples.data()+16*i, output.data()+16*i);
        times[i] = std::chrono::duration<float, std::milli>(Clock::now()-begin).count();
    }
    fwrite(output.data(), sizeof(float), output.size(), stdout);
    fwrite(times.data(), sizeof(float), times.size(), stdout);
}
