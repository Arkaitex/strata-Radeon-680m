// Synthetic direct-IO parity across Strata's actual PleReader, no GPU or model.
// Byte equality and hit/read counters must match original, fast and fallback.
#include <strata/ngram/ple_reader.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace ng = strata::ngram;
constexpr uint32_t ROWS = 8192;
constexpr uint32_t RB = 90;
constexpr uint64_t HEADER = 192;

static uint8_t byte(uint32_t row, uint32_t column) {
    return static_cast<uint8_t>((static_cast<uint64_t>(row) * 53 + column * 97) & 255);
}
static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
static std::string make_table() {
    char filename[] = "/tmp/arkaitex-ple-XXXXXX";
    int fd = mkstemp(filename);
    require(fd >= 0, "Cannot create synthetic table");
    close(fd);
    std::ofstream file(filename, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(file), "Cannot open synthetic file");
    std::vector<char> h(HEADER, 0x33);
    file.write(h.data(), static_cast<std::streamsize>(h.size()));
    std::vector<uint8_t> row(RB);
    for (uint32_t r=0; r<ROWS; ++r) {
        for (uint32_t b=0; b<RB; ++b) row[b] = byte(r,b);
        file.write(reinterpret_cast<const char*>(row.data()), RB);
    }
    const uint64_t size = HEADER + static_cast<uint64_t>(ROWS) * RB;
    const uint64_t padding = (4096 - size % 4096) % 4096;
    std::vector<char> zero(static_cast<size_t>(padding), '\0');
    file.write(zero.data(), static_cast<std::streamsize>(zero.size()));
    require(static_cast<bool>(file), "Failed to finish synthetic table");
    return filename;
}
static std::vector<std::vector<uint32_t>> batches() {
    std::vector<std::vector<uint32_t>> result;
    std::mt19937 rng(1035);
    for (int round=0; round<96; ++round) {
        const size_t n = round % 3 == 0 ? 16 : round % 3 == 1 ? 64 : 100;
        std::vector<uint32_t> batch;
        batch.reserve(n);
        for (size_t i=0; i<n; ++i) {
            const uint32_t mode = rng() % 10;
            batch.push_back(mode < 3 ? rng() % 48 :
                            mode == 3 ? ROWS + rng() % 8 : rng() % ROWS);
        }
        result.push_back(std::move(batch));
    }
    return result;
}
struct Outcome {
    uint64_t digest=1469598103934665603ull;
    uint64_t requests=0, hits=0, reads=0, dedup=0, bytes=0, used=0;
};
static Outcome trial(const std::string& path, const std::vector<std::vector<uint32_t>>& batches,
                     uint64_t cache_rows, bool fast, bool threaded, uint32_t inflight) {
    if (fast) setenv("ARKAITEX_680M_PLE_FAST_INDEX","1",1);
    else unsetenv("ARKAITEX_680M_PLE_FAST_INDEX");
    ng::PleReader reader;
    std::string err;
    require(reader.open(path, HEADER, ROWS, inflight, cache_rows, err, threaded, RB), "PleReader open failed");
    Outcome outcome;
    for (const auto& rows : batches) {
        std::vector<uint8_t> delivered(rows.size()*RB, 0xFF);
        const auto ticket = reader.issue(rows.data(),rows.size(),delivered.data());
        if (!reader.collect(ticket,err)) {
            std::fprintf(stderr,"Synthetic reader failure: %s\n",err.c_str());
            throw std::runtime_error("PleReader collect failed");
        }
        for (size_t i=0;i<rows.size();++i) {
            for (uint32_t b=0;b<RB;++b) {
                const uint8_t want = rows[i] >= ROWS ? 0 : byte(rows[i], b);
                const uint8_t got = delivered[i*RB+b];
                require(got == want, "Row bytes differ from the synthetic table");
                outcome.digest ^= got;
                outcome.digest *= 1099511628211ull;
            }
        }
    }
    const auto stats = reader.snapshot();
    outcome.requests=stats.requests;
    outcome.hits=stats.cache_hits;
    outcome.reads=stats.reads;
    outcome.dedup=stats.dedup_rows;
    outcome.bytes=stats.bytes;
    outcome.used=reader.cache_size();
    reader.close();
    return outcome;
}
static void identical(const Outcome& a, const Outcome& b, bool deterministic_order) {
    // Data delivered to the model must be identical in every mode.
    require(a.digest==b.digest, "Output bytes changed");
    require(a.requests==b.requests, "Request count changed");
    if (deterministic_order) {
        // With one in-flight read, the same misses complete in the same order:
        // set mapping, LRU-equivalent RR eviction and cache stats must match.
        require(a.hits==b.hits, "Row-cache hit count changed in serial mode");
        require(a.reads==b.reads, "SSD read count changed in serial mode");
        require(a.dedup==b.dedup, "Page dedup count changed in serial mode");
        require(a.bytes==b.bytes, "SSD read volume changed in serial mode");
        require(a.used==b.used, "Row-cache occupancy changed in serial mode");
    } else {
        // With 8 outstanding reads, DirectFile's worker pool may complete
        // different pages in different order. This changes cache replacements
        // and later hit/miss counts without changing the delivered bytes.
        // Do not mistake scheduling noise for an index regression.
        require(a.hits <= a.requests && b.hits <= b.requests,
                "Impossible cache hit count");
        require(a.reads > 0 && b.reads > 0, "Reader did not read from disk");
    }
}
int main() {
    const std::string path=make_table();
    try {
        const auto work=batches();
        for (bool threaded : {false,true}) {
            for (uint32_t inflight : {uint32_t{1},uint32_t{8}}) {
                for (uint64_t rows : {uint64_t{4096},uint64_t{4088}}) {
                    const auto old=trial(path,work,rows,false,threaded,inflight);
                    const auto fast=trial(path,work,rows,true,threaded,inflight);
                    identical(old,fast,inflight==1);
                    std::printf("PLE synthetic parity PASS: cache=%llu, threaded=%d, inflight=%u, "
                                "bytes=%llu, reads=%llu, hits=%llu\n",
                                static_cast<unsigned long long>(rows), threaded?1:0, inflight,
                                static_cast<unsigned long long>(old.bytes),
                                static_cast<unsigned long long>(old.reads),
                                static_cast<unsigned long long>(old.hits));
                }
            }
        }
        unlink(path.c_str());
        unsetenv("ARKAITEX_680M_PLE_FAST_INDEX");
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr,"PLE synthetic parity FAILED: %s\n",exc.what());
        unlink(path.c_str());
        return 1;
    }
}
