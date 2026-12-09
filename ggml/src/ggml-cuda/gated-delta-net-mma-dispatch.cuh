#pragma once
// Host-only, CUDA-free extraction of the GDN MMA tile-selection decision so it can be unit
// tested without a CUDA toolchain. select_gdn_mma_path() in gated-delta-net-mma.cu delegates its
// architecture-agnostic gate / whitelist / tile choice to gdn_mma::select_tile() and only adds the
// device-side shared-memory availability checks (init<...>()).

#include <cstdint>
#include <climits>

namespace gdn_mma {

// log2(e): exp2f(x * log2e_f) == expf(x). exp2f compiles to the MUFU.EX2 fast path, whereas expf
// falls back to a slower SFU sequence. Shared with the kernel so host tests and device code agree.
constexpr float log2e_f = 1.4426950408889634f;

// Compute-capability values (mirror common.cuh).
constexpr int CC_AMPERE_GA10X = 860;
constexpr int CC_ADA_LOVELACE = 890;
constexpr int CC_HOPPER       = 900;
constexpr int CC_BLACKWELL    = 1200;
constexpr int CC_GB10         = 1210;

// The tensor-core tile a gdn_single<> instantiation would use. Mirrors gdn_path minus the AMD
// value-split variant (which is handled on the device side).
enum class tile {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    whole_head,
};

// Pure decision, assuming every requested shared-memory attribute is available.
//
//   cc              : compute capability (e.g. 900 for Hopper sm_90)
//   nsm             : number of streaming multiprocessors on the device
//   ampere_mma      : true when the device has an Ampere-class or newer tensor-core ISA
//   eligible        : precomputed shape eligibility (S_v == 128, q->ne[0] == 128, K < n_tokens)
//   H, H_k          : value head count, key head count
//   n_tokens        : tokens in this call (1 == decode)
//   n_seqs          : batched sequences
//   rq3             : sequence repeat factor of q/k
inline tile select_tile(int cc, int nsm, bool ampere_mma,
                       bool eligible, int64_t H, int64_t H_k,
                       int64_t n_tokens, int64_t n_seqs, int64_t rq3) {
    // Gate: the chunked MMA kernel only amortizes over a full C-token chunk, so a sub-chunk
    // multi-token call (2..63) is better served by the serial AR kernel. A single-token decode
    // (n_tokens == 1) runs a one-valid-token chunk, which still beats the HBM-bound AR fallback.
    if (!eligible || H_k != 16 || (H != 16 && H != 32 && H != 48 && H != 64) ||
        (n_tokens != 1 && n_tokens < 64) ||
        n_tokens > INT64_MAX - 32 || rq3 <= 0 || n_seqs <= 0 || n_seqs > INT_MAX / (H * 4)) {
        return tile::ar;
    }
    // Whitelist only architectures benchmarked for this schedule. MMA support alone does not imply
    // a speedup. Hopper (sm_90) shares the Ampere tensor-core path (MMA + LDMatrix).
    if (!ampere_mma ||
        (cc != CC_AMPERE_GA10X && cc != CC_ADA_LOVELACE && cc != CC_HOPPER &&
         cc != CC_BLACKWELL && cc != CC_GB10)) {
        return tile::ar;
    }
    if (n_tokens == 1) {
        // Decode: keep the grid dense. The value-split slice32 schedule launches H * n_seqs * 4
        // CTAs, which fills the device better than the whole-head schedule's H * n_seqs CTAs for a
        // small decode grid; prefer it whenever its shared-memory attribute is available.
        return tile::slice32_two_blocks;
    }
    // Prefill: value splitting pays off when whole heads leave at least half the SMs idle.
    if (H * n_seqs * 2 <= nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (H * n_seqs * 4 <= nsm) {
            return tile::slice32_one_block;
        }
        return tile::slice32_two_blocks;
    }
    return tile::whole_head;
}

}  // namespace gdn_mma
