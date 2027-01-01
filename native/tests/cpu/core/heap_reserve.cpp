#include "common/test_support.h"
#include "core/heap_reserve.h"

#include <cstddef>
#include <limits>
#include <vector>

namespace {

using check::require;

void test_retry_sequence() {
  constexpr std::size_t k_mib = std::size_t{1} << 20;
  constexpr std::size_t k_gib = std::size_t{1} << 30;
  const std::size_t gran = 2 * k_mib;
  const std::size_t floor = 200 * k_mib;
  const std::vector<std::size_t> expected = {
      8 * k_gib, 4 * k_gib, 2 * k_gib, 1 * k_gib, 512 * k_mib, 256 * k_mib, floor, 0,
  };
  std::size_t cur = 16 * k_gib;
  for (const std::size_t want : expected) {
    cur = tela::next_reserve_retry_bytes(cur, floor, gran);
    require(cur == want, "unexpected VA reserve retry sequence");
  }
  require(tela::next_reserve_retry_bytes(floor, floor, gran) == 0, "floor must stop retries");
  require(tela::next_reserve_retry_bytes(16 * k_gib, floor, 0) == 0, "zero granularity must stop retries");
  require(tela::next_reserve_retry_bytes(6 * k_mib, 4 * k_mib, gran) == 4 * k_mib,
          "rounded half below the floor must clamp to the floor");
  require(tela::next_reserve_retry_bytes(4 * k_mib, 4 * k_mib, gran) == 0, "at the floor must stop retries");
}

void test_reserve_target() {
  constexpr std::size_t k_mib = std::size_t{1} << 20;
  constexpr std::size_t k_gib = std::size_t{1} << 30;
  require(tela::vmm_reserve_target_bytes(16 * k_gib, 32 * k_gib, 18504 * k_mib) == 128 * k_gib,
          "16 GiB card with a 18504 MiB heap must get the 128 GiB floor");
  require(tela::vmm_reserve_target_bytes(16 * k_gib, 32 * k_gib, 0) == 128 * k_gib,
          "small host RAM must still reach the 128 GiB floor");
  require(tela::vmm_reserve_target_bytes(16 * k_gib, 512 * k_gib, 0) == 128 * k_gib,
          "large host RAM must be capped at 64 GiB above VRAM");
  require(tela::vmm_reserve_target_bytes(24 * k_gib, 512 * k_gib, 0) == 128 * k_gib,
          "capped host RAM plus 24 GiB VRAM stays on the 128 GiB floor");
  require(tela::vmm_reserve_target_bytes(64 * k_gib, 512 * k_gib, 0) == 128 * k_gib,
          "64 GiB VRAM plus the host cap lands exactly on 128 GiB");
  require(tela::vmm_reserve_target_bytes(80 * k_gib, 512 * k_gib, 0) == 144 * k_gib,
          "VRAM plus the host cap may exceed the 128 GiB floor");
  require(tela::vmm_reserve_target_bytes(16 * k_gib, 32 * k_gib, 200 * k_gib) == 200 * k_gib,
          "explicit need above the default must be kept");
  require(tela::vmm_reserve_target_bytes(std::numeric_limits<std::size_t>::max(), 64 * k_gib, 0) ==
              std::numeric_limits<std::size_t>::max(),
          "VRAM plus host credit must saturate without overflow");
}

}  // namespace

int main() {
  return check::run("heap_reserve", [] {
    test_retry_sequence();
    test_reserve_target();
  });
}
