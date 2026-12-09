// test-gdn-mma-dispatch.cpp
//
// Unit test for the GDN (Gated Delta Net) MMA dispatch decision
// (gdn_mma::select_tile in ggml/src/ggml-cuda/gated-delta-net-mma-dispatch.cuh), which is the single
// source of truth that select_gdn_mma_path() in gated-delta-net-mma.cu delegates its gate,
// architecture whitelist and tile-category choice to.
//
// The test is pure host code (no CUDA toolchain required) so it can validate the decode / prefill /
// Hopper decisions on any host:
//   1. exp2f(x * log2e_f) matches expf(x) within FP32 tolerance (the MUFU fast-path substitution).
//   2. The gate: decode (n_tokens == 1) is admitted, sub-chunk multi-token (2..63) is not, and
//      prefill (n_tokens >= 64) is.
//   3. The whitelist: Hopper (sm_90) is now accepted, non-whitelisted / non-Ampere-MMA devices are
//      not, and the previously accepted architectures are still accepted.
//   4. Tile-category selection for the decode and prefill regimes.

#include "gated-delta-net-mma-dispatch.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

// number of failed checks
static int g_fail = 0;

static void check(bool cond, const char * what) {
    if (!cond) {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    }
}

// 1 -----------------------------------------------------------------------
// exp2f(x * log2e_f) == expf(x). Both use the same MUFU.EX2 hardware on device; the host uses the
// libm equivalents. The shared constant must be accurate enough that the two agree to ~7 FP32 ulps,
// far better than the kernel's tolerance vs the CPU reference (max_nmse_err ~ 1e-2).
static void test_exp2f_matches_expf() {
    // a representative sweep: negative gates (decay < 1), zero, and positive (decay > 1)
    const double ref_log2e = 1.44269504088896340736;
    // FP32 cannot represent log2e more accurately than ~1e-8 relative; the exp2f vs expf sweep below
    // is the real numerical guard, so the constant check only needs to catch a wrong-order-of-magnitude value.
    check(std::fabs((double) gdn_mma::log2e_f - ref_log2e) < 1e-7, "log2e_f constant value");

    double max_rel = 0.0;
    for (int i = 0; i <= 4000; ++i) {
        const double x = -40.0 + 80.0 * (double) i / 4000.0; // [-40, 40]
        const float fexp   = std::expf((float) x);
        const float exp2f_ = std::exp2f((float) x * gdn_mma::log2e_f);
        const double denom = 1.0 + std::fabs(fexp);
        const double rel   = std::fabs((double) fexp - (double) exp2f_) / denom;
        if (rel > max_rel) {
            max_rel = rel;
        }
    }
    std::printf("  exp2f(x*log2e) vs expf(x): max rel err %.3e\n", max_rel);
    // FP32 exp is ~1-2 ulp; the extra multiply by log2e adds one more. Keep a generous bound that
    // still proves the two are numerically equivalent for our purposes.
    check(max_rel < 5e-6, "exp2f(exp) equivalence within 5e-6 relative error");

    // prefix-difference form used by the triangular solve: exp2f((prefix_r - prefix_c) * log2e)
    // must equal expf(prefix_r - prefix_c). Same sweep on the difference.
    double max_rel2 = 0.0;
    for (int r = 0; r <= 100; ++r) {
        for (int c = 0; c <= 100; ++c) {
            if (c > r) {
                continue;
            }
            const double diff = -2.0 + 0.04 * (double) (r - c); // [-2, 0]
            const float fexp  = std::expf((float) diff);
            const float exp2f_ = std::exp2f((float) diff * gdn_mma::log2e_f);
            const double denom = 1.0 + std::fabs(fexp);
            const double rel   = std::fabs((double) fexp - (double) exp2f_) / denom;
            if (rel > max_rel2) {
                max_rel2 = rel;
            }
        }
    }
    check(max_rel2 < 5e-6, "prefix-difference exp equivalence within 5e-6 relative error");
}

// helpers to probe the decision for a single (cc, nsm) device + shape
static gdn_mma::tile pick(int cc, int nsm, bool ampere_mma,
                          bool eligible, int64_t H, int64_t H_k,
                          int64_t n_tokens, int64_t n_seqs, int64_t rq3) {
    return gdn_mma::select_tile(cc, nsm, ampere_mma, eligible, H, H_k, n_tokens, n_seqs, rq3);
}

// 2 -----------------------------------------------------------------------
// The n_tokens gate. Everything else is a valid, whitelisted Hopper decode shape.
static void test_token_gate() {
    const int hopper = gdn_mma::CC_HOPPER;
    const int nsm = 78; // H100 SXM-class SM count

    // decode: n_tokens == 1 must be admitted (not AR) on a whitelisted device
    check(pick(hopper, nsm, true, true, 16, 16, 1, 1, 1) != gdn_mma::tile::ar,
          "decode (n_tokens==1) is admitted on Hopper");

    // sub-chunk multi-token: 2..63 must fall back to AR
    for (int64_t n : { 2, 8, 32, 63 }) {
        check(pick(hopper, nsm, true, true, 16, 16, n, 1, 1) == gdn_mma::tile::ar,
              "sub-chunk multi-token (2..63) falls back to AR");
    }

    // prefill: n_tokens >= 64 must be admitted
    for (int64_t n : { 64, 128, 1024 }) {
        check(pick(hopper, nsm, true, true, 16, 16, n, 1, 1) != gdn_mma::tile::ar,
              "prefill (n_tokens>=64) is admitted");
    }
}

// 3 -----------------------------------------------------------------------
// The architecture whitelist. A decode shape on a large-enough device.
static void test_arch_whitelist() {
    const int nsm = 78;
    const int64_t n_tokens = 1;

    // Hopper (sm_90) must now be accepted
    check(pick(gdn_mma::CC_HOPPER, nsm, true, true, 16, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
          "Hopper sm_90 is whitelisted");

    // previously accepted architectures must still be accepted
    check(pick(gdn_mma::CC_AMPERE_GA10X, nsm, true, true, 16, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
          "Ampere GA10x still whitelisted");
    check(pick(gdn_mma::CC_ADA_LOVELACE, nsm, true, true, 16, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
          "Ada Lovelace still whitelisted");
    check(pick(gdn_mma::CC_BLACKWELL, nsm, true, true, 16, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
          "Blackwell still whitelisted");
    check(pick(gdn_mma::CC_GB10, nsm, true, true, 16, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
          "GB10 still whitelisted");

    // a non-whitelisted but Ampere-class capability (e.g. base Ampere 800) must be rejected
    check(pick(800, nsm, true, true, 16, 16, n_tokens, 1, 1) == gdn_mma::tile::ar,
          "base Ampere 8.0 (not whitelisted) falls back to AR");

    // a device without the Ampere-MMA ISA must be rejected even if the cc is in the whitelist
    check(pick(gdn_mma::CC_HOPPER, nsm, false, true, 16, 16, n_tokens, 1, 1) == gdn_mma::tile::ar,
          "no Ampere-MMA ISA falls back to AR");
}

// 4 -----------------------------------------------------------------------
// The shape-eligibility gate (H / H_k). These are precomputed into `a.eligible` on the device side,
// but the H / H_k structural checks live here and are exercised directly.
static void test_shape_eligibility() {
    const int hopper = gdn_mma::CC_HOPPER;
    const int nsm = 78;
    const int64_t n_tokens = 1;

    // H must be one of 16/32/48/64
    for (int64_t H : { 16, 32, 48, 64 }) {
        check(pick(hopper, nsm, true, true, H, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
              "valid H accepted");
    }
    for (int64_t H : { 8, 12, 24, 96 }) {
        check(pick(hopper, nsm, true, true, H, 16, n_tokens, 1, 1) == gdn_mma::tile::ar,
              "invalid H falls back to AR");
    }

    // H_k must be 16
    check(pick(hopper, nsm, true, true, 16, 16, n_tokens, 1, 1) != gdn_mma::tile::ar,
          "H_k == 16 accepted");
    check(pick(hopper, nsm, true, true, 16, 8,  n_tokens, 1, 1) == gdn_mma::tile::ar,
          "H_k != 16 falls back to AR");

    // eligibility flag off (e.g. KDA gate / S_v != 128 / q->ne[0] != 128) must be AR
    check(pick(hopper, nsm, true, false, 16, 16, n_tokens, 1, 1) == gdn_mma::tile::ar,
          "eligible == false falls back to AR");

    // degenerate rq3 / n_seqs must be AR
    check(pick(hopper, nsm, true, true, 16, 16, n_tokens, 1, 0) == gdn_mma::tile::ar,
          "rq3 <= 0 falls back to AR");
    check(pick(hopper, nsm, true, true, 16, 16, n_tokens, 0, 1) == gdn_mma::tile::ar,
          "n_seqs <= 0 falls back to AR");
}

// 5 -----------------------------------------------------------------------
// Tile-category selection for decode and prefill regimes.
static void test_tile_selection() {
    const int hopper = gdn_mma::CC_HOPPER;

    // decode always prefers the dense value-split slice32 schedule
    for (int nsm : { 16, 78, 132, 256 }) {
        check(pick(hopper, nsm, true, true, 16, 16, 1, 1, 1) == gdn_mma::tile::slice32_two_blocks,
              "decode selects slice32_two_blocks");
    }

    // prefill with a very large device (grid fits in one wave) uses the larger-register slice32_one_block
    const int64_t n_tokens = 256;
    check(pick(hopper, 1024, true, true, 16, 16, n_tokens, 1, 1) == gdn_mma::tile::slice32_one_block,
          "prefill one-wave grid selects slice32_one_block");

    // prefill with value-splitting eligible but not one-wave uses slice32_two_blocks:
    // H*n_seqs*2 (32) <= 48 but H*n_seqs*4 (64) > 48
    check(pick(hopper, 48, true, true, 16, 16, n_tokens, 1, 1) == gdn_mma::tile::slice32_two_blocks,
          "prefill value-split selects slice32_two_blocks");

    // prefill that cannot value-split (grid fills the SMs) uses the whole-head schedule
    check(pick(hopper, 16, true, true, 64, 16, n_tokens, 4, 1) == gdn_mma::tile::whole_head,
          "prefill without value-split selects whole_head");
}

int main() {
    std::printf("test-gdn-mma-dispatch:\n");
    test_exp2f_matches_expf();
    test_token_gate();
    test_arch_whitelist();
    test_shape_eligibility();
    test_tile_selection();
    std::printf("%s (%d failures)\n", g_fail == 0 ? "all GDN MMA dispatch checks passed"
                                                  : "GDN MMA dispatch checks FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
