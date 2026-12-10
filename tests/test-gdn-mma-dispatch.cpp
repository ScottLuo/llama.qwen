// Unit test for GDN MMA dispatch logic (host-testable, no CUDA required).
// Validates:
//   - exp2f(x * log2e_f) matches expf(x)
//   - Token gate: n_tokens==0 → ar, n_tokens==1 → non-ar (decode), n_tokens==63 → ar, n_tokens==64 → non-ar
//   - Architecture whitelist: Hopper + regressions
//   - Shape eligibility
//   - Tile selection

#include "gated-delta-net-mma-dispatch.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>

static int failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__);\
            ++failures;                                                        \
        }                                                                      \
    } while (0)

static void test_exp2f_matches_expf() {
    // exp2f(x * log2e_f) should match expf(x) to single-precision precision
    // over a representative range of gate/decay values.
    // GDN gate values are typically in [-30, 0] (log-space decay).
    const float lo = -30.0f;
    const float hi =   0.0f;
    const int   steps = 1000;
    float       max_rel_err = 0.0f;

    for (int i = 0; i <= steps; ++i) {
        const float x    = lo + (hi - lo) * (float) i / (float) steps;
        const float fexp = expf(x);  // reference
        const float f2   = exp2f(x * gdn_mma::log2e_f);  // MUFU fast path
        const float diff = (fexp == 0.0f) ? 0.0f : fabsf(f2 - fexp) / fabsf(fexp);
        if (diff > max_rel_err) {
            max_rel_err = diff;
        }
    }
    // exp2f is a hardware MUFU approximation; relative error should be < 1e-5
    CHECK(max_rel_err < 1e-5f, "exp2f(x*log2e) vs expf(x): max rel error too high");
    std::printf("  exp2f(x*log2e) vs expf(x): max rel err %.3e\n", max_rel_err);
}

static void test_exp2f_positive_range() {
    // Also check positive range (should be rare in practice but valid)
    const float lo =  0.0f;
    const float hi =  10.0f;
    const int   steps = 1000;
    float       max_rel_err = 0.0f;

    for (int i = 0; i <= steps; ++i) {
        const float x    = lo + (hi - lo) * (float) i / (float) steps;
        const float fexp = expf(x);
        const float f2   = exp2f(x * gdn_mma::log2e_f);
        const float diff = fabsf(f2 - fexp) / fexp;
        if (diff > max_rel_err) {
            max_rel_err = diff;
        }
    }
    CHECK(max_rel_err < 1e-4f, "exp2f positive range: max rel error too high");
}

// Helper to create valid dispatch args
static gdn_mma::args make_valid_args(int cc, int nsm, int64_t H, int64_t n_tokens) {
    gdn_mma::args a;
    a.cc        = cc;
    a.nsm       = nsm;
    a.H         = H;
    a.H_k       = 16;
    a.n_tokens  = n_tokens;
    a.n_seqs    = 1;
    a.rq3       = 1;
    a.eligible  = true;
    return a;
}

static void test_token_gate() {
    // n_tokens == 0: should be ar (gate fails)
    auto a0 = make_valid_args(gdn_mma::CC_HOPPER, 132, 16, 0);
    CHECK(gdn_mma::select_tile(a0) == gdn_mma::tile::ar, "n_tokens=0 should be ar");

    // n_tokens == 1: decode, should be non-ar
    auto a1 = make_valid_args(gdn_mma::CC_HOPPER, 132, 16, 1);
    CHECK(gdn_mma::select_tile(a1) != gdn_mma::tile::ar, "n_tokens=1 should be non-ar (decode)");

    // n_tokens == 63: should be ar (below prefill threshold, not decode)
    auto a63 = make_valid_args(gdn_mma::CC_HOPPER, 132, 16, 63);
    CHECK(gdn_mma::select_tile(a63) == gdn_mma::tile::ar, "n_tokens=63 should be ar");

    // n_tokens == 64: prefill, should be non-ar
    auto a64 = make_valid_args(gdn_mma::CC_HOPPER, 132, 16, 64);
    CHECK(gdn_mma::select_tile(a64) != gdn_mma::tile::ar, "n_tokens=64 should be non-ar (prefill)");

    // n_tokens == 128: prefill, should be non-ar
    auto a128 = make_valid_args(gdn_mma::CC_HOPPER, 132, 16, 128);
    CHECK(gdn_mma::select_tile(a128) != gdn_mma::tile::ar, "n_tokens=128 should be non-ar");
}

static void test_architecture_whitelist() {
    int64_t n_tokens = 128;
    int     nsm      = 132;
    int64_t H        = 16;

    // All whitelisted architectures should pass (non-ar)
    const int whitelist[] = {
        gdn_mma::CC_AMPERE_GA10X,
        gdn_mma::CC_ADA_LOVELACE,
        gdn_mma::CC_HOPPER,
        gdn_mma::CC_BLACKWELL,
        gdn_mma::CC_GB10,
    };
    for (int cc : whitelist) {
        auto a = make_valid_args(cc, nsm, H, n_tokens);
        CHECK(gdn_mma::select_tile(a) != gdn_mma::tile::ar,
              "Whitelisted arch should be non-ar");
    }

    // Non-whitelisted architectures should fall back to ar
    const int non_whitelist[] = {
        750,   // Pascal
        700,   // Volta
        800,   // Ampere GA100 (A100)
        899,   // just below Ada
        910,   // just above Hopper
        1000,  // between Hopper and Blackwell
        1201,  // just above Blackwell
        1300,  // Rubin
    };
    for (int cc : non_whitelist) {
        auto a = make_valid_args(cc, nsm, H, n_tokens);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar,
              "Non-whitelisted arch should be ar");
    }
}

static void test_shape_eligibility() {
    int     cc    = gdn_mma::CC_HOPPER;
    int     nsm   = 132;
    int64_t n_tok = 128;

    // Valid H values
    const int64_t valid_H[] = {16, 32, 48, 64};
    for (int64_t H : valid_H) {
        auto a = make_valid_args(cc, nsm, H, n_tok);
        CHECK(gdn_mma::select_tile(a) != gdn_mma::tile::ar,
              "Valid H should be non-ar");
    }

    // Invalid H values
    const int64_t invalid_H[] = {8, 12, 20, 24, 40, 56, 80, 96, 128};
    for (int64_t H : invalid_H) {
        auto a = make_valid_args(cc, nsm, H, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar,
              "Invalid H should be ar");
    }

    // H_k must be 16
    {
        auto a = make_valid_args(cc, nsm, 16, n_tok);
        a.H_k = 32;
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar, "H_k=32 should be ar");
    }
    {
        auto a = make_valid_args(cc, nsm, 16, n_tok);
        a.H_k = 8;
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar, "H_k=8 should be ar");
    }

    // eligible flag
    {
        auto a = make_valid_args(cc, nsm, 16, n_tok);
        a.eligible = false;
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar, "Ineligible should be ar");
    }

    // rq3 must be positive
    {
        auto a = make_valid_args(cc, nsm, 16, n_tok);
        a.rq3 = 0;
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar, "rq3=0 should be ar");
    }

    // n_seqs must be positive
    {
        auto a = make_valid_args(cc, nsm, 16, n_tok);
        a.n_seqs = 0;
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar, "n_seqs=0 should be ar");
    }
}

static void test_tile_selection_prefill() {
    int     cc    = gdn_mma::CC_HOPPER;
    int64_t n_tok = 256;

    // H=16, nsm=132: H*n_seqs*2 = 32 <= 132, H*n_seqs*4 = 64 <= 132
    // → slice32_one_block
    {
        auto a = make_valid_args(cc, 132, 16, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::slice32_one_block,
              "H=16,nsm=132 should be slice32_one_block");
    }

    // H=32, nsm=132: H*2=64<=132, H*4=128<=132
    // → slice32_one_block
    {
        auto a = make_valid_args(cc, 132, 32, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::slice32_one_block,
              "H=32,nsm=132 should be slice32_one_block");
    }

    // H=64, nsm=132: H*2=128<=132, H*4=256>132
    // → slice32_two_blocks
    {
        auto a = make_valid_args(cc, 132, 64, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::slice32_two_blocks,
              "H=64,nsm=132 should be slice32_two_blocks");
    }

    // H=64, nsm=128: H*2=128<=128, H*4=256>128
    // → slice32_two_blocks
    {
        auto a = make_valid_args(cc, 128, 64, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::slice32_two_blocks,
              "H=64,nsm=128 should be slice32_two_blocks");
    }

    // H=64, nsm=96: H*2=128>96
    // → whole_head
    {
        auto a = make_valid_args(cc, 96, 64, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::whole_head,
              "H=64,nsm=96 should be whole_head");
    }
}

static void test_tile_selection_decode() {
    int     cc    = gdn_mma::CC_HOPPER;
    int64_t n_tok = 1;

    // Decode: H=16, nsm=132 → slice32_one_block (same heuristic as prefill)
    {
        auto a = make_valid_args(cc, 132, 16, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::slice32_one_block,
              "Decode H=16,nsm=132 should be slice32_one_block");
    }

    // Decode: H=64, nsm=96 → whole_head
    {
        auto a = make_valid_args(cc, 96, 64, n_tok);
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::whole_head,
              "Decode H=64,nsm=96 should be whole_head");
    }
}

static void test_nseqs_overflow_guard() {
    int     cc    = gdn_mma::CC_HOPPER;
    int64_t n_tok = 128;

    // H=16: INT_MAX / (16*4) = INT_MAX / 64 ≈ 33.5M
    // n_seqs = 40M should overflow
    {
        auto a = make_valid_args(cc, 132, 16, n_tok);
        a.n_seqs = 40000000;  // > INT_MAX / 64
        CHECK(gdn_mma::select_tile(a) == gdn_mma::tile::ar,
              "n_seqs overflow should be ar");
    }

    // n_seqs = 10M should be fine for H=16
    {
        auto a = make_valid_args(cc, 132, 16, n_tok);
        a.n_seqs = 10000000;
        CHECK(gdn_mma::select_tile(a) != gdn_mma::tile::ar,
              "n_seqs=10M H=16 should be non-ar");
    }
}

int main() {
    std::printf("Running GDN MMA dispatch tests...\n");

    test_exp2f_matches_expf();
    test_exp2f_positive_range();
    test_token_gate();
    test_architecture_whitelist();
    test_shape_eligibility();
    test_tile_selection_prefill();
    test_tile_selection_decode();
    test_nseqs_overflow_guard();

    if (failures == 0) {
        std::printf("All GDN MMA dispatch checks passed (0 failures)\n");
        return 0;
    } else {
        std::printf("GDN MMA dispatch: %d failure(s)\n", failures);
        return 1;
    }
}
