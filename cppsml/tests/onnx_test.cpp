#include "cppsml/inference/onnx.hpp"
#include "inference/onnx_search_evaluator_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

TEST(OnnxTest, ConvertsWdlAndRejectsInvalidRuntimeInputs) {
    using namespace cppsml;
    ASSERT_TRUE(wdl_scalar({0.0F, 0.0F, 0.0F}) == 0.0F) << "uniform WDL scalar";
    const float expected = static_cast<float>(
        (std::exp(2.0) - 1.0) / (1.0 + std::exp(1.0) + std::exp(2.0)));
    ASSERT_TRUE(std::abs(wdl_scalar({0.0F, 1.0F, 2.0F}) - expected) < 1e-6F)
        << "WDL probability conversion";
    ASSERT_TRUE(std::abs(wdl_scalar({1000.0F, 1001.0F, 1002.0F}) - expected) < 1e-6F)
        << "stable WDL probability conversion";
    EXPECT_THROW(
        (void)wdl_scalar({0.0F, std::numeric_limits<float>::infinity(), 0.0F}),
        std::invalid_argument);
    EXPECT_THROW(
        EatOnnxEvaluator("missing.onnx", "missing-onnxruntime-library", EatPoolCardTokens{}),
        std::runtime_error);
}

TEST(OnnxTest, PlansLeastCostBoundedCandidateChunks) {
    // Splitting width 1 from the 100s saves 199 padded cells for one 36-cell call; the
    // equal 1000s share a call within the limit; 2000 cannot join them.
    const std::vector<std::size_t> widths{2000, 1, 100, 1000, 100, 1000};
    const cppsml::internal::EvaluationChunkPolicy policy{36, 2048};
    const std::vector<std::vector<std::size_t>> expected{
        {1},
        {2, 4},
        {3, 5},
        {0},
    };
    EXPECT_EQ(cppsml::internal::plan_evaluation_chunks(widths, policy), expected);

    // Near-equal widths pad less than a call costs, so they stay in one call.
    const std::vector<std::size_t> close{30, 28, 29};
    const std::vector<std::vector<std::size_t>> merged{{1, 2, 0}};
    EXPECT_EQ(cppsml::internal::plan_evaluation_chunks(close, policy), merged);
}
