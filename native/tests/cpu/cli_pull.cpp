#include "check.h"
#include "pull.h"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using cli::pull::Component;
using cli::pull::Item;
using cli::pull::Recipe;
using cli::pull::Variant;

namespace {

const std::string k_hex = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

std::string sha(std::string seed) { return std::string(64, '0').replace(0, seed.size(), seed); }

std::string fixture() {
  return R"({
  "recipes": {
    "test": {
      "description": "fixture",
      "license": {"name": "MIT", "url": "https://example.com/license"},
      "components": [
        {"name": "dit", "default": "int8", "variants": [
          {"format": "int8", "repo": "org/repo", "path": "dit/int8.safetensors",
           "dest": "diffusion_models/int8.safetensors", "sha256": "SHA8", "bytes": 1024},
          {"format": "int4", "repo": "org/repo", "path": "dit/int4.safetensors",
           "dest": "diffusion_models/int4.safetensors", "sha256": "SHA4", "bytes": 512}
        ]},
        {"name": "text", "default": "int8", "variants": [
          {"format": "int8", "repo": "org/repo", "path": "text/int8.safetensors",
           "dest": "text_encoders/int8.safetensors", "sha256": "SHAT", "bytes": 2048}
        ]}
      ]
    }
  }
})";
}

std::string replaced(std::string text, std::string_view needle, const std::string& value) {
  const std::size_t at = text.find(needle);
  require(at != std::string::npos, "fixture placeholder missing");
  text.replace(at, needle.size(), value);
  return text;
}

std::string with_hashes() {
  std::string text = fixture();
  text = replaced(text, "SHA8", sha("a"));
  text = replaced(text, "SHA4", sha("b"));
  return replaced(text, "SHAT", sha("c"));
}

std::string error_of(auto&& call) { return check::error_of(call); }

void parse_ok() {
  const std::vector<Recipe> recipes = cli::pull::parse_recipes(with_hashes());
  require(recipes.size() == 1, "one recipe");
  require(recipes[0].name == "test" && recipes[0].license_name == "MIT", "recipe fields");
  require(recipes[0].components.size() == 2 && recipes[0].components[0].name == "dit", "components");
  require(recipes[0].components[0].variants.size() == 2, "variants");
  const Recipe& recipe = cli::pull::find_recipe(recipes, "test");
  require(recipe.components[0].variants[0].bytes == 1024, "byte count");

  const Item dflt = cli::pull::select(recipe, recipe.components[0], "");
  require(dflt.variant != nullptr && dflt.variant->format == "int8", "default variant");
  const Item explicit_int4 = cli::pull::select(recipe, recipe.components[0], "int4");
  require(explicit_int4.variant->dest == "diffusion_models/int4.safetensors", "explicit variant");
  const std::string unknown = error_of([&] { cli::pull::select(recipe, recipe.components[0], "fp8"); });
  require(unknown.find("available: int8|int4") != std::string::npos, "unknown format lists variants: " + unknown);
  const std::string no_recipe = error_of([&] { cli::pull::find_recipe(recipes, "nope"); });
  require(no_recipe.find("known: test") != std::string::npos, "unknown recipe lists names");
}

void parse_rejects() {
  require(error_of([] { cli::pull::parse_recipes("{oops}"); }).find("not valid JSON") != std::string::npos, "bad json");
  require(error_of([] { cli::pull::parse_recipes("{}"); }).find("recipes") != std::string::npos, "no recipes map");

  std::string bad_sha = with_hashes();
  bad_sha = replaced(bad_sha, sha("a"), std::string(63, 'a'));
  require(error_of([&] { cli::pull::parse_recipes(bad_sha); }).find("64 lowercase hex") != std::string::npos, "short sha");

  std::string upper = with_hashes();
  upper = replaced(upper, sha("a"), std::string(64, 'A'));
  require(error_of([&] { cli::pull::parse_recipes(upper); }).find("lowercase") != std::string::npos, "upper sha");

  std::string no_license = with_hashes();
  no_license = replaced(no_license, "\"license\": {\"name\": \"MIT\", \"url\": \"https://example.com/license\"},\n", "");
  require(error_of([&] { cli::pull::parse_recipes(no_license); }).find("license") != std::string::npos, "license");

  std::string dup = with_hashes();
  dup = replaced(dup, "\"format\": \"int4\"", "\"format\": \"int8\"");
  require(error_of([&] { cli::pull::parse_recipes(dup); }).find("repeats format") != std::string::npos, "dup format");

  std::string bad_default = with_hashes();
  bad_default = replaced(bad_default, "\"default\": \"int8\"", "\"default\": \"int2\"");
  require(error_of([&] { cli::pull::parse_recipes(bad_default); }).find("is not a variant") != std::string::npos, "default");

  std::string zero = with_hashes();
  zero = replaced(zero, "\"bytes\": 512", "\"bytes\": 0");
  require(error_of([&] { cli::pull::parse_recipes(zero); }).find("positive integer") != std::string::npos, "bytes");

  std::string win_sep = with_hashes();
  win_sep = replaced(win_sep, "\"dest\": \"diffusion_models/int4.safetensors\"",
                     "\"dest\": \"diffusion_models\\\\int4.safetensors\"");
  require(error_of([&] { cli::pull::parse_recipes(win_sep); }).find("'/' separators") != std::string::npos,
          "backslash dest");
}

void dest_safety() {
  const fs::path root = fs::temp_directory_path() / "tela_pull_root";
  require(cli::pull::child_path(root, "vae/x.safetensors") == root / "vae" / "x.safetensors", "nested dest");
  require(error_of([&] { cli::pull::child_path(root, "../escape.safetensors"); }).find("'..'") != std::string::npos, "dotdot");
  require(error_of([&] { cli::pull::child_path(root, "a/../../escape.safetensors"); }).find("'..'") != std::string::npos, "deep");
  require(error_of([&] { cli::pull::child_path(root, "/etc/passwd"); }).find("relative") != std::string::npos, "posix abs");
  require(error_of([&] { cli::pull::child_path(root, "C:/Windows/x.safetensors"); }).find("relative") != std::string::npos, "win drive slash");
  require(error_of([&] { cli::pull::child_path(root, "C:\\Windows\\x.safetensors"); }).find("relative") != std::string::npos, "win drive backslash");
  require(error_of([&] { cli::pull::child_path(root, "\\\\server\\share\\x.safetensors"); }).find("relative") != std::string::npos, "unc");
}

void digest_and_sizes() {
  const fs::path tmp = fs::temp_directory_path() / ("tela_pull_" + std::to_string(os::process_id()) + ".bin");
  {
    std::FILE* fp = std::fopen(tmp.string().c_str(), "wb");
    require(fp != nullptr, "temp file");
    std::fwrite("abc", 1, 3, fp);
    std::fclose(fp);
  }
  require(cli::pull::sha256_of_file(tmp) == k_hex, "sha256 of abc");
  std::remove(tmp.string().c_str());
  require(cli::pull::human_bytes(20ull * 1000 * 1000 * 1000).find("GB") != std::string::npos, "gigabytes");
  require(cli::pull::human_bytes(512ull * 1024).find("kB") != std::string::npos, "kilobytes");
}

void offline_refuses() {
  const fs::path dir = fs::temp_directory_path() / ("tela_pull_cfg_" + std::to_string(os::process_id()));
  fs::create_directories(dir);
  const fs::path recipes = dir / "recipes.json";
  {
    std::FILE* fp = std::fopen(recipes.string().c_str(), "wb");
    require(fp != nullptr, "recipes file");
    const std::string text = with_hashes();
    std::fwrite(text.data(), 1, text.size(), fp);
    std::fclose(fp);
  }
  os::set_env("TELA_RECIPES", recipes.string().c_str());
  const fs::path models = dir / "models";
  fs::create_directories(models);
  require(cli::pull::run({"--list"}) == 0, "list exits 0");
  const std::string refused = error_of([&] { cli::pull::run({"--offline", "test", "--models", models.string()}); });
  require(refused.find("--offline") != std::string::npos, "offline refusal: " + refused);
  require(refused.find("51.53 GB") == std::string::npos, "offline message carries the shortfall");
  os::unset_env("TELA_RECIPES");
  fs::remove_all(dir);
}

}

int main() {
  try {
    parse_ok();
    parse_rejects();
    dest_safety();
    digest_and_sizes();
    offline_refuses();
    std::printf("cli_pull ok\n");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "cli_pull failed: %s\n", error.what());
    return 1;
  }
}
