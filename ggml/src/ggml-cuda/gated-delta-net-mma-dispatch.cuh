#pragma once

// Host-testable GDN MMA tile-selection dispatch.
// Contains zero CUDA includes so it can compile in a pure host test.

#include <cstdint>
#include <climits>

namespace gdn_mma {

// log2(e) for exp2f(x * LOG2E) == expf(x) conversion (MUFU fast path)
constexpr float log2e_f = 1.44269504089f;

// Architecture compute-capability constants (mirror common.cuh values)
constexpr int CC_AMPERE_GA10X  = 860;
constexpr int CC_ADA_LOVELACE  = 890;
constexpr int CC_HOPPER        = 900;
constexpr int CC_BLACKWELL     = 1200;
constexpr int CC_GB10          = 1210;

// Tile category selected by the dispatch logic
enum class tile {
    ar,                 // fall back to the AR (serial) kernel
    slice32_one_block,  // gdn_single<16, 32, 1>
    slice32_two_blocks, // gdn_single<16, 32, 2>
    slice64,            // gdn_single<16, 64> (AMD path)
    whole_head          // gdn_single<16, 128>
};

// Minimum fields needed for dispatch decisions
struct args {
    int      cc;        // compute capability
    int      nsm;       // number of SMs
    int64_t  H;         // number of heads
    int64_t  H_k;       // number of key heads
    int64_t  n_tokens;  // number of tokens
    int64_t  n_seqs;    // number of sequences
    int64_t  rq3;       // sequence-to-head ratio
    bool     eligible;  // shape eligibility (S_v==128, q->ne[0]==128, etc.)
};

// Select the GDN MMA tile category for the given arguments.
// Returns tile::ar when the AR fallback kernel should be used.
inline tile select_tile(const args & a) {
    // Gate: basic shape and count checks
    if (!a.eligible || a.H_k != 16 ||
        (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) ||
        a.n_tokens < 1 || a.n_tokens > INT64_MAX - 32 ||
        a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return tile::ar;
    }

    // Whitelist: architectures where the chunked MMA path has been validated
    const bool cc_ok = (a.cc == CC_AMPERE_GA10X  ||
                        a.cc == CC_ADA_LOVELACE  ||
                        a.cc == CC_HOPPER        ||
                        a.cc == CC_BLACKWELL     ||
                        a.cc == CC_GB10);
    if (!cc_ok) {
        return tile::ar;
    }

    // Prefill requires n_tokens >= 64 for the chunked MMA path
    // to amortise the per-chunk fixed cost over enough tokens.
    // Decode (n_tokens == 1) is also admitted.
    if (a.n_tokens != 1 && a.n_tokens < 64) {
        return tile::ar;
    }

    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= a.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= a.nsm) {
            return tile::slice32_one_block;
        }
        return tile::slice32_two_blocks;
    }
    return tile::whole_head;
}

}  // namespace gdn_mma
