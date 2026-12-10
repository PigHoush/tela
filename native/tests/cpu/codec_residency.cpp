#include "check.h"
#include "models/h3/stages.h"

#include <cstddef>
#include <string_view>

namespace engine = h3::engine;
using check::require;

namespace {

constexpr std::size_t k_gib = std::size_t(1) << 30;
constexpr std::size_t k_mib = std::size_t(1) << 20;

// The residency ceiling is judged on min(budget, device total), never on the budget alone.
void test_effective_codec_vram_bytes() {
  require(engine::effective_codec_vram_bytes(0, 32 * k_gib) == 32 * k_gib, "unset budget uses the device total");
  require(engine::effective_codec_vram_bytes(0, 0) == 0, "unset budget with unknown device stays unknown");
  require(engine::effective_codec_vram_bytes(16 * k_gib, 32 * k_gib) == 16 * k_gib, "smaller budget wins");
  require(engine::effective_codec_vram_bytes(20 * k_gib, 32 * k_gib) == 20 * k_gib, "budget under capacity wins");
  require(engine::effective_codec_vram_bytes(16 * k_gib, 0) == 16 * k_gib, "unknown device keeps the budget");
  require(engine::effective_codec_vram_bytes(20 * k_gib, 16376 * k_mib) == 16376 * k_mib,
          "budget above capacity is capped by the device");
}

// #239: a 16 GiB card reports slightly less than 16 GiB, so it is refused for every budget.
void test_resident_codecs_guard() {
  require(!engine::allows_resident_codecs(false, 32 * k_gib, 32 * k_gib), "preload off is always refused");
  require(engine::allows_resident_codecs(true, 0, 32 * k_gib), "32 GiB device with no budget qualifies");
  require(engine::allows_resident_codecs(true, 20 * k_gib, 32 * k_gib), "budget inside a larger device qualifies");

  require(!engine::allows_resident_codecs(true, 16 * k_gib, 16 * k_gib), "exactly 16 GiB is not above the ceiling");
  require(engine::allows_resident_codecs(true, 16 * k_gib + 1, 16 * k_gib + 1), "one byte above qualifies");

  require(!engine::allows_resident_codecs(true, 16 * k_gib, 16376 * k_mib), "16 GiB card with a 16gb budget");
  require(!engine::allows_resident_codecs(true, 20 * k_gib, 16376 * k_mib),
          "16 GiB card stays excluded even with a larger budget (#239)");
  require(!engine::allows_resident_codecs(true, 13500 * k_mib, 16376 * k_mib), "13.5gb budget on a 16 GiB card");
  require(!engine::allows_resident_codecs(true, 13500 * k_mib, 24 * k_gib),
          "13.5gb stays below the ceiling on a larger device too");
}

}  // namespace

int main() {
  return check::run("codec_residency", [] {
    test_effective_codec_vram_bytes();
    test_resident_codecs_guard();
  });
}
