// Strata 680M CPU-only PLE cache-index equivalence and timing, no GPU required.
#include <strata/ngram/ple_cache_index.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
namespace ci = strata::ngram::cache_index;
static volatile uint64_t sink = 0;
static void require(bool yes, const char* what) { if (!yes) throw std::runtime_error(what); }
static double timing(const std::vector<uint32_t>& rows, uint64_t sets, bool fast, int repeats) {
    uint64_t total = 0;
    const auto begin = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r)
        for (uint32_t row : rows) total += ci::choose(row, sets, fast);
    const auto end = std::chrono::steady_clock::now();
    sink = total;
    return std::chrono::duration<double, std::nano>(end - begin).count() / (rows.size() * repeats);
}
int main() {
    static_assert(ci::choose(12345, 131072, true) == ci::reference(12345, 131072));
    static_assert(ci::choose(12345, 131071, true) == ci::reference(12345, 131071));
    const uint64_t capacities[] = {0,1,2,3,7,8,13,16,511,512,1024,131071,131072,131073,
                                    1048576,(uint64_t{1}<<32),(uint64_t{1}<<40)};
    uint64_t rng = 0xD1B54A32D192ED03ull;
    std::vector<uint32_t> rows;
    rows.reserve(65536);
    for (int i=0;i<65536;++i) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        rows.push_back(static_cast<uint32_t>(rng >> 17));
    }
    for (uint64_t cap : capacities)
        for (uint32_t row : rows) {
            require(ci::choose(row, cap, true) == ci::reference(row, cap), "fast index changed the cache set");
            require(ci::choose(row, cap, false) == ci::reference(row, cap), "disabled index changed the cache set");
        }
    const int repeats = 50;
    const double old1 = timing(rows,131072,false,repeats), fast1 = timing(rows,131072,true,repeats);
    const double fast2 = timing(rows,131072,true,repeats), old2 = timing(rows,131072,false,repeats);
    std::printf("CPU-only 131072-set PLE index ns/lookup: modulo %.3f/%.3f, opt-in mask %.3f/%.3f, checksum %llu. NOT full model decode.\n",
                old1,old2,fast1,fast2,static_cast<unsigned long long>(sink));
    return 0;
}
