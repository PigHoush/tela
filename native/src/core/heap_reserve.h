#pragma once

#include "core/checked.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace tela {

inline constexpr std::size_t k_vmm_host_credit_cap_bytes = std::size_t(64) << 30;
inline constexpr std::size_t k_vmm_min_va_bytes = std::size_t(128) << 30;

inline constexpr std::size_t vmm_reserve_target_bytes(std::size_t vram_total_bytes,
                                                      std::size_t host_total_bytes,
                                                      std::size_t min_bytes) noexcept {
  const std::size_t host_credit = std::min(host_total_bytes, k_vmm_host_credit_cap_bytes);
  const std::size_t sum = vram::sat_add(vram_total_bytes, host_credit);
  return std::max(std::max(sum, k_vmm_min_va_bytes), min_bytes);
}

inline constexpr std::size_t next_reserve_retry_bytes(std::size_t current_bytes, std::size_t floor_bytes,
                                                      std::size_t granularity_bytes) noexcept {
  if (granularity_bytes == 0 || current_bytes <= floor_bytes) return 0;
  const std::size_t half = current_bytes / 2;
  const std::size_t rem = half % granularity_bytes;
  const std::size_t halved =
      rem == 0 ? half
               : (half > std::numeric_limits<std::size_t>::max() - (granularity_bytes - rem)
                      ? 0
                      : half + (granularity_bytes - rem));
  const std::size_t next = halved != 0 && halved < current_bytes ? std::max(floor_bytes, halved) : floor_bytes;
  return next < current_bytes ? next : 0;
}

}  // namespace tela
