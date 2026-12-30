// Regression test for issue #629: `Tokenizer::from_vocab_merges` dropped every
// merges.txt line that starts with '#', including real merge rules such as "# #",
// "## ##" and "# if". Prompts containing "#", "##" or "###" then tokenized
// differently from the Hugging Face tokenizer (and from tela v0.6.1).
#include "common/test_support.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  check::require(in.good(), "cannot open " + path.string());
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::size_t count_hash_rules(const std::string& merges) {
  std::size_t count = 0;
  std::size_t pos = 0;
  while (pos < merges.size()) {
    const std::size_t nl = merges.find('\n', pos);
    const std::size_t end = nl == std::string::npos ? merges.size() : nl;
    if (end > pos && merges[pos] == '#') ++count;
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  return count;
}

}  // namespace

int main() {
  return check::run("merges_hash_rules", [] {
    const std::filesystem::path dir = check::repo("native/assets/qwen2-tokenizer");
    const std::string vocab = read_text_file(dir / "vocab.json");
    const std::string merges = read_text_file(dir / "merges.txt");
    const std::string cfg = read_text_file(dir / "tokenizer_config.json");

    const std::size_t hash_rules = count_hash_rules(merges);
    check::require(hash_rules >= 2,
                   "bundled merges.txt should contain '#'-leading rules, found " +
                       std::to_string(hash_rules));

    const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_vocab_merges(vocab, merges, cfg);

    // "# #" is a real merge rule in the bundled merges.txt: "##" is one token, not two.
    const std::vector<std::int32_t> pair = tok.encode("##", true);
    check::require(pair.size() == 1 && tok.decode(pair) == "##",
                   "merges.txt rules starting with '#' must not be skipped (got " +
                       std::to_string(pair.size()) + " tokens for \"##\")");

    // The prompt from the report: the "#"-prefixed variant must land on the row count
    // the Hugging Face tokenizer produces (11), while the plain prompt stays at 8.
    const std::vector<std::int32_t> hash_prefixed =
        tok.encode("## Scene\nA red tram drives along a street.", true);
    check::require(hash_prefixed.size() == 11,
                   "'##'-prefixed prompt tokenized to " + std::to_string(hash_prefixed.size()) +
                       " rows, expected 11");
    check::require(tok.encode("A red tram drives along a street.", true).size() == 8,
                   "plain prompt row count changed");

    // The optional Hugging Face header line must still be skipped instead of parsed
    // as a merge rule ("#version:" + "0.2" would fail as an unknown symbol).
    const seppia::text::Tokenizer headed = seppia::text::Tokenizer::from_vocab_merges(
        vocab, "#version: 0.2\n" + merges, cfg);
    check::require(headed.encode("##", true).size() == 1, "'#version' header handling changed");
  });
}
