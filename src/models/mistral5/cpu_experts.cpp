// Modified from NInfer-all (0c54e9c) for Mistral 5 Nano on two Tesla V100: see MODIFICATIONS.md.
#include "models/mistral5/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/cpu_rows.h"
#include "models/mistral5/model.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace ninfer::models::mistral5 {
namespace {

// Rows per task are a multiple of 16: 64 bytes of FP32 outputs.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

void rows(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_rows_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_rows_avx2(call); }
#endif
    (void)backend;
    cpu_rows_scalar(call);
}

int setting(const char* name, int otherwise) {
    const char* text = std::getenv(name);
    return text ? std::atoi(text) : otherwise;
}

double micros(std::chrono::steady_clock::duration d) {
    return std::chrono::duration<double, std::micro>(d).count();
}

// NINFER_CPU_STAT: where a call's time goes, one line per 4000 calls of a service thread.
struct CallTimes {
    double prep = 0, up = 0, copy = 0, down = 0, total = 0, busy_up = 0, busy_down = 0, held = 0;
    long calls = 0, groups = 0, columns = 0;
};

} // namespace

void cpu_rows_scalar(const CpuRowsCall& call) {
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int c = 0; c < call.columns; ++c) {
        for (int r = call.begin; r < call.end; ++r) {
            const std::uint8_t* w = call.weights + r * stride;
            float lane[32]        = {};
            for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
                const float scale =
                    w[0] ? std::bit_cast<float>(std::uint32_t(w[0]) << 23) : 0x1p-127F;
                for (int j = 0; j < 32; ++j) {
                    constexpr float kValues[16] = {0.F,  .5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                                                   -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};
                    const unsigned code         = unsigned(w[1 + j % 16]) >> (j / 16 * 4) & 15U;
                    lane[j] = std::fma(kValues[code] * scale, call.x[c][at + j], lane[j]);
                }
            }
            for (int n = 16; n; n /= 2) {
                // 32 lanes fold on their halves first, then neighbour by neighbour.
                for (int j = 0; j < n; ++j) {
                    lane[j] = n == 16 ? lane[j] + lane[j + 16] : lane[2 * j] + lane[2 * j + 1];
                }
            }
            const float sum = call.activate ? expert_relu2(lane[0]) : lane[0];
            const auto bits = std::bit_cast<std::uint32_t>(sum);
            call.out[c][r] =
                std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U);
        }
    }
}

CpuExperts::CpuExperts(int latent, int width, int routes, ops::GgufCpuBackend backend)
    : latent_(latent), width_(width), routes_(routes),
      backend_(ops::gguf_cpu_backend_selected(backend)) {}

std::size_t CpuExperts::input_bytes(int latent, int tokens) {
    return std::size_t(tokens) * latent * 2;
}

std::size_t CpuExperts::product_bytes(int latent, int tokens, int routes) {
    return std::size_t(routes) * input_bytes(latent, tokens);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int pairs    = int(work.ids.size());
    if (pairs == 0 || pairs % routes_ != 0) {
        throw std::invalid_argument("Mistral 5 CPU experts: a call of whole tokens");
    }
    const int latent = latent_, width = width_;
    const auto* values = reinterpret_cast<const std::uint16_t*>(work.inputs);
    inputs_.resize(std::size_t(pairs / routes_) * latent);
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        inputs_[i] = std::bit_cast<float>(std::uint32_t(values[i]) << 16);
    }
    groups_.clear();
    std::size_t columns = 0;
    for (std::size_t i = 0; i < work.experts.size(); ++i) {
        if (work.blobs[i].size() < 2) {
            throw std::invalid_argument("Mistral 5 CPU experts: an expert without its blobs");
        }
        bool open = false;
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != work.experts[i]) { continue; }
            if (!open || groups_.back().size == kCpuColumns) {
                groups_.push_back({reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]),
                                   reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]),
                                   {},
                                   0,
                                   columns});
                open = true;
            }
            groups_.back().pairs[groups_.back().size++] = p;
            ++columns;
        }
    }
    static const bool stat     = setting("NINFER_CPU_STAT", 0) != 0;
    static const bool one_run  = setting("NINFER_CPU_ONE_RUN", 1) != 0;
    static const int per_up    = std::max(1, setting("NINFER_CPU_TASKS_UP", 3));
    static const int per_down  = std::max(1, setting("NINFER_CPU_TASKS_DOWN", 3));
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    std::atomic<std::int64_t> busy_up{0}, busy_down{0}, held{0};
    const auto prepared = Clock::now();
    auto up_done = prepared, copied = prepared;
    // A phase's rows as about `per` tasks a thread.
    const auto tasks_of = [&](int n, int per, std::vector<RowTask>& out) {
        parts_.clear();
        for (const Group& g : groups_) { parts_.push_back({n, ExpertSplit::cpu_work(1.0, g.size)}); }
        const auto tasks = row_tasks(parts_, threads * std::uint32_t(per) / 3U + (per % 3 != 0), kRowQuantum);
        out.insert(out.end(), tasks.begin(), tasks.end());
    };
    if (one_run) {
        // One run of both phases: the down tasks follow every up task in the claim order, and one
        // waits only for its own expert's up rows, which threads that claimed earlier are
        // computing. The rows between the phases pass as the BF16 values they are.
        middle16_.resize(columns * width);
        tasks_.clear();
        tasks_of(width, per_up, tasks_);
        const std::size_t ups = tasks_.size();
        tasks_of(latent, per_down, tasks_);
        if (left_size_ < groups_.size()) {
            left_size_ = groups_.size() * 2;
            left_      = std::make_unique<Left[]>(left_size_);
        }
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            left_[g].rows.store(width, std::memory_order_relaxed);
        }
        const std::uint64_t serial = ++serial_;
        run(work.pool, tasks_.size(), [&](std::size_t index) {
            // This thread's outputs, and the expanded rows of the expert it last took down.
            thread_local std::vector<float> outputs, expanded;
            thread_local const CpuExperts* owner = nullptr;
            thread_local std::uint64_t of_call   = 0;
            thread_local std::uint32_t of_part   = 0;
            const auto begun    = stat ? Clock::now() : Clock::time_point{};
            const bool up       = index < ups;
            const RowTask& task = tasks_[index];
            const Group& g      = groups_[task.part];
            const int n = up ? width : latent, count = task.end - task.begin;
            if (outputs.size() < std::size_t(n) * kCpuColumns) {
                outputs.resize(std::size_t(n) * kCpuColumns);
            }
            auto work_from = begun;
            if (!up) {
                while (left_[task.part].rows.load(std::memory_order_acquire) != 0) { spin_hint(); }
                if (stat) { work_from = Clock::now(); }
                if (owner != this || of_call != serial || of_part != task.part) {
                    expanded.resize(std::size_t(width) * kCpuColumns);
                    const std::uint16_t* from = middle16_.data() + g.at * width;
                    const std::size_t size    = std::size_t(g.size) * width;
                    for (std::size_t i = 0; i < size; ++i) {
                        expanded[i] = std::bit_cast<float>(std::uint32_t(from[i]) << 16);
                    }
                    owner = this, of_call = serial, of_part = task.part;
                }
            }
            CpuRowsCall call;
            call.weights  = up ? g.up : g.down;
            call.k        = up ? latent : width;
            call.begin    = task.begin;
            call.end      = task.end;
            call.columns  = g.size;
            call.activate = up;
            for (int c = 0; c < g.size; ++c) {
                call.x[c]   = up ? inputs_.data() + std::size_t(g.pairs[c] / routes_) * latent
                                 : expanded.data() + std::size_t(c) * width;
                call.out[c] = outputs.data() + std::size_t(c) * n;
            }
            rows(call, backend_);
            for (int c = 0; c < g.size; ++c) {
                auto* to = up ? middle16_.data() + (g.at + c) * width
                              : reinterpret_cast<std::uint16_t*>(work.products) +
                                    std::size_t(g.pairs[c]) * latent;
                const float* from = call.out[c];
                for (int r = task.begin; r < task.end; ++r) {
                    to[r] = std::uint16_t(std::bit_cast<std::uint32_t>(from[r]) >> 16);
                }
            }
            if (up) { left_[task.part].rows.fetch_sub(count, std::memory_order_acq_rel); }
            if (stat) {
                const auto ended = Clock::now();
                (up ? busy_up : busy_down) += (ended - work_from).count();
                held += (work_from - begun).count();
            }
        });
    } else {
        middle_.resize(columns * width);
        rows_.resize(columns * latent);
        const auto phase = [&](bool up) {
            const int k = up ? latent : width, n = up ? width : latent;
            tasks_.clear();
            tasks_of(n, up ? per_up : per_down, tasks_);
            run(work.pool, tasks_.size(), [&](std::size_t index) {
                const auto begun    = stat ? Clock::now() : Clock::time_point{};
                const RowTask& task = tasks_[index];
                const Group& g      = groups_[task.part];
                CpuRowsCall call;
                call.weights  = up ? g.up : g.down;
                call.k        = k;
                call.begin    = task.begin;
                call.end      = task.end;
                call.columns  = g.size;
                call.activate = up;
                for (int c = 0; c < g.size; ++c) {
                    call.x[c]   = up ? inputs_.data() + std::size_t(g.pairs[c] / routes_) * latent
                                     : ready_.data() + (g.at + c) * width;
                    call.out[c] = (up ? middle_.data() : rows_.data()) + (g.at + c) * n;
                }
                rows(call, backend_);
                for (int c = 0; !up && c < g.size; ++c) {
                    auto* to = reinterpret_cast<std::uint16_t*>(work.products) +
                               std::size_t(g.pairs[c]) * latent;
                    for (int r = task.begin; r < task.end; ++r) {
                        to[r] = std::uint16_t(std::bit_cast<std::uint32_t>(call.out[c][r]) >> 16);
                    }
                }
                if (stat) { (up ? busy_up : busy_down) += (Clock::now() - begun).count(); }
            });
        };
        phase(true);
        if (stat) { up_done = Clock::now(); }
        // up leaves middle_ in pieces across every core; reading it from one copy
        // made by this thread halves the down phase (Broadwell, 16 threads).
        ready_.assign(middle_.begin(), middle_.end());
        if (stat) { copied = Clock::now(); }
        phase(false);
    }
    const auto done = work.pool ? work.pool->finished() : Clock::now();
    if (stat) {
        thread_local CallTimes t;
        ++t.calls;
        t.groups += long(groups_.size()), t.columns += long(columns);
        t.prep += micros(prepared - started), t.up += micros(up_done - prepared);
        t.copy += micros(copied - up_done), t.down += micros(done - copied);
        t.total += micros(Clock::now() - started);
        t.busy_up += micros(Clock::duration(busy_up.load())) / threads;
        t.busy_down += micros(Clock::duration(busy_down.load())) / threads;
        t.held += micros(Clock::duration(held.load())) / threads;
        if (t.calls == 4000) {
            const double n = double(t.calls);
            std::fprintf(stderr,
                         "CPUSTAT groups %.2f cols %.2f total %.1f = prep %.1f up %.1f copy %.1f "
                         "down %.1f | busy up %.1f down %.1f held %.1f us\n",
                         double(t.groups) / n, double(t.columns) / n, t.total / n, t.prep / n,
                         t.up / n, t.copy / n, t.down / n, t.busy_up / n, t.busy_down / n,
                         t.held / n);
            t = {};
        }
    }
    return {product_bytes(latent, pairs / routes_, routes_),
            std::chrono::duration<double, std::micro>(done - started).count()};
}

} // namespace ninfer::models::mistral5
