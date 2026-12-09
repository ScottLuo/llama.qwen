// Structural integrity test for llama-graph.cpp Phase 1 pruning fixes (Issue #8)
//
// This test verifies that the orphaned-code fragments left by the Phase 1
// pruning (commit 92f4c79) have been properly fixed. It performs static
// analysis on the source file to confirm:
//   - Bug 1/6: DFLASH swiglu_clamp condition is properly enclosed in if/else
//   - Bug 2:   weight_before_ffn variable is declared (not orphaned)
//   - Bug 3:   No orphaned selection_probs blocks from LLAMA4/GROVEMOE
//   - Bug 4:   No orphaned GROVEMOE n_expert != hparams.n_expert block
//   - Bug 5:   No orphaned DEEPSEEK41 weights_sum branch
//   - Bug 7:   No orphaned ERGO post_exp_norm else-if
//   - Bug 8:   No orphaned GROK kq_tanh/kq_scaled block
//   - General: brace balance in the file
//
// The primary compile-check is that llama-graph.cpp itself compiles cleanly
// (verified by the build system). This test provides additional structural
// verification that can run independently of the full library build.

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

// Helper: read file into string
static bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static int failures = 0;

static void check(bool condition, const std::string & desc) {
    if (condition) {
        printf("  PASS: %s\n", desc.c_str());
    } else {
        printf("  FAIL: %s\n", desc.c_str());
        failures++;
    }
}

int main(int argc, char ** argv) {
    (void) argv;

    // Determine the path to llama-graph.cpp
    std::string path;
    if (argc > 1) {
        path = argv[1];
    } else {
        const char * env = getenv("LLAMA_GRAPH_SRC");
        if (env) {
            path = env;
        }
#ifdef LLAMA_GRAPH_CPP_PATH
        else {
            path = LLAMA_GRAPH_CPP_PATH;
        }
#endif
    }

    std::string content;
    if (!read_file(path, content)) {
        fprintf(stderr, "FAIL: cannot read source file: %s\n", path.c_str());
        return 1;
    }

    printf("Checking structural integrity of: %s\n", path.c_str());
    printf("(file size: %zu bytes)\n\n", content.size());

    // --- Check 1: Brace balance ---
    {
        int open = 0, close = 0;
        for (char c : content) {
            if (c == '{') open++;
            if (c == '}') close++;
        }
        check(open == close,
              "brace balance (" + std::to_string(open) + " pairs)");
    }

    // --- Check 2: DFLASH condition encloses swiglu_clamp in build_ffn ---
    {
        size_t pos = content.find("ggml_swiglu_clamp(ctx0, cur, tmp, limit)");
        if (pos != std::string::npos) {
            size_t if_pos = content.rfind("if (arch == LLM_ARCH_DFLASH", pos);
            check(if_pos != std::string::npos && (pos - if_pos) < 200,
                  "DFLASH if-condition properly encloses swiglu_clamp in build_ffn");
        } else {
            // If swiglu_clamp not found at all, that's also OK (may have been removed entirely)
            printf("  INFO: ggml_swiglu_clamp(ctx0, cur, tmp, limit) not found (OK if removed)\n");
        }
    }

    // --- Check 3: weight_before_ffn is declared ---
    {
        check(content.find("const bool weight_before_ffn") != std::string::npos,
              "weight_before_ffn is declared in build_moe_ffn");
    }

    // --- Check 4: probs reshape exists without orphaned GROVEMOE block ---
    {
        size_t pos = content.find("probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);");
        check(pos != std::string::npos,
              "probs reshape present in build_moe_ffn");

        // The orphaned GROVEMOE pattern had a "ggml_cast(ctx0, selected_experts, GGML_TYPE_F32)"
        // followed by "ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts))"
        // This should NOT appear anymore (it was in the GROVEMOE-only path)
        size_t grovemo_pos = content.find("ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts))");
        check(grovemo_pos == std::string::npos,
              "orphaned GROVEMOE ggml_scale removed");
    }

    // --- Check 5: expert_weights_norm_eps is a simple if/else (not else-if) ---
    {
        size_t eps_pos = content.find("if (hparams.expert_weights_norm_eps > 0.0f)");
        check(eps_pos != std::string::npos,
              "expert_weights_norm_eps if condition present");
        if (eps_pos != std::string::npos) {
            // Should NOT be preceded by "} else if" (which would indicate the old bug)
            size_t before = content.rfind("} else if", eps_pos);
            bool not_else_if = (before == std::string::npos) || (eps_pos - before > 100);
            check(not_else_if,
                  "expert_weights_norm_eps is not in an else-if chain");
        }
    }

    // --- Check 6: No orphaned GROK kq_tanh block ---
    // The GROK-specific pattern used "f_attn_out_scale / f_attn_logit_softcapping"
    // in the scale before tanh, and had callbacks "kq_tanh"/"kq_scaled" without
    // the "_1"/"_2" suffixes. The surviving attn_soft_cap path uses "_1"/"_2".
    {
        size_t grok_pattern = content.find("f_attn_out_scale / hparams.f_attn_logit_softcapping");
        check(grok_pattern == std::string::npos,
              "GROK-specific f_attn_out_scale/f_attn_logit_softcapping pattern removed");
        check(content.find("\"kq_scaled\"") == std::string::npos,
              "GROK kq_scaled callback (without _1/_2 suffix) removed");
    }

    // --- Check 7: post_exp_norm is in a proper if block (no else-if) ---
    {
        size_t post_norm_pos = content.find("if (post_exp_norm)");
        check(post_norm_pos != std::string::npos,
              "post_exp_norm if condition present");
        if (post_norm_pos != std::string::npos) {
            // Verify no "else if (post_exp_norm)" follows within 500 chars
            size_t else_if_pos = content.find("} else if (post_exp_norm)", post_norm_pos);
            bool no_orphaned_else = (else_if_pos == std::string::npos) || (else_if_pos - post_norm_pos > 500);
            check(no_orphaned_else,
                  "no orphaned else-if(post_exp_norm) block");
        }
    }

    // --- Check 8: No orphaned "selection_probs = logits;" from LLAMA4 ---
    {
        // The pattern "selection_probs = logits;" was in the LLAMA4 block
        // It should still appear if it's part of the generic code, but the
        // key indicator is the comment "llama4 doesn't have exp_probs_b"
        size_t comment_pos = content.find("llama4 doesn't have exp_probs_b");
        check(comment_pos == std::string::npos,
              "LLAMA4 selection_probs comment removed");
    }

    printf("\nRESULT: %s (%d failure%s)\n",
           failures == 0 ? "all checks passed" : "FAILED",
           failures, failures == 1 ? "" : "s");

    return failures == 0 ? 0 : 1;
}
