#pragma once

#include "model/Model.hpp"

namespace splash::model {

// A smaller real startup pass for streamed two-lane models. The
// serving geometry, class boundaries and physical arenas stay unchanged.
inline constexpr uint32_t startupPrefillRows(const CommandLimits &limits, bool gpuOnly,
                                            std::string_view option) noexcept {
  constexpr uint32_t full = ExecutionLimits::prefillTokenBudget;
  return option == "1" && gpuOnly && limits.streamsWeights && limits.lanes == 2 &&
                 full == 2048 && limits.commandRows >= full
             ? 1024
             : full;
}

} // namespace splash::model
