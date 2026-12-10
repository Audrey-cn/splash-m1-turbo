// Fast batch capture of target [19, 23, 27, 31, 35] hidden states (raw bf16)
// for DFlash2 self-distillation. Loads target weights ONCE, prefills all .u32
// sequences in SEQ_DIR, and writes <stem>.cap.bf16 alongside each sequence.
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "ops/PageStorage.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::engine;
namespace fs = std::filesystem;

static void require(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

static std::vector<uint32_t> readTokens(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  require(static_cast<bool>(file) && bytes.size() % sizeof(uint32_t) == 0, "cannot read " + path.string());
  std::vector<uint32_t> tokens(bytes.size() / sizeof(uint32_t));
  std::memcpy(tokens.data(), bytes.data(), bytes.size());
  return tokens;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 4) {
        std::cerr << "usage: batch-capture METALLIB MODEL_ROOT SEQ_DIR\n";
        return 2;
      }
      const fs::path metallib(argv[1]);
      const fs::path root(argv[2]);
      const fs::path seqDir(argv[3]);

      std::vector<fs::path> seqFiles;
      for (const auto &entry : fs::directory_iterator(seqDir)) {
        if (entry.path().extension() == ".u32")
          seqFiles.push_back(entry.path());
      }
      std::sort(seqFiles.begin(), seqFiles.end());
      require(!seqFiles.empty(), "no .u32 files in " + seqDir.string());

      uint32_t maxLen = 0;
      std::vector<std::vector<uint32_t>> allTokens;
      allTokens.reserve(seqFiles.size());
      for (const auto &p : seqFiles) {
        auto t = readTokens(p);
        maxLen = std::max<uint32_t>(maxLen, static_cast<uint32_t>(t.size()));
        allTokens.push_back(std::move(t));
      }

      metal::MetalBackend backend(metallib.string());
      model::ModelLoadOptions loadOptions;
      tools::takeLoadOption("--weights", "auto", loadOptions);
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
      const kv::Format format = kv::Format::Nvfp4;
      const ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
      model::LoadedModel model = model::loadModel(backend, root, descriptor, loadOptions);
      ops::ExecutionPlans operators(backend.capabilities(), descriptor.activations());
      const uint32_t captureWidth = model.draft.layout.targetHiddenSize();

      const kv::Layout kvLayout = model.targetKvLayout(format);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t lanePages = (maxLen + 16 + kv::kPageTokens - 1) / kv::kPageTokens;
      const uint32_t pageCount = (lanePages * kvLayout.blockPages() + extentPages - 1) / extentPages * extentPages;
      MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0);
      const MemoryGovernor::Scope run(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extentPages);
      for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent)
        require(static_cast<bool>(pages.allocateExtent(extent)), "could not allocate KV extents");
      model::QwenStateStorage states(backend, governor.allocationAdmission(), model.stateLayout(stateFormat), nullptr);

      model::RuntimeContext context{backend, model, pages, states, operators};
      context.verifyRows = model::VerifyRows::All;
      model::Runtime executor(context);

      std::vector<uint32_t> pageTable(lanePages);
      for (uint32_t p = 0; p < lanePages; ++p) pageTable[p] = p;
      std::vector<std::vector<uint32_t>> windowTables(kvLayout.blockPages() - 1);
      for (size_t t = 0; t < windowTables.size(); ++t)
        for (uint32_t p = 0; p < lanePages; ++p)
          windowTables[t].push_back(p + static_cast<uint32_t>(t + 1) * lanePages);

      const uint32_t chunk = executor.commandLimits().commandRows;
      std::printf("Loaded target on %s | seqs=%zu | maxLen=%u | captureWidth=%u | chunk=%u\n",
                  backend.capabilities().deviceName.c_str(), seqFiles.size(), maxLen, captureWidth, chunk);
      std::fflush(stdout);

      const auto t0 = std::chrono::steady_clock::now();
      for (size_t i = 0; i < seqFiles.size(); ++i) {
        const auto &toks = allTokens[i];
        const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(toks.size()), chunk);
        const uint64_t id = static_cast<uint64_t>(i + 1);

        EngineRequest request;
        request.id = id;
        request.prompt.assign(toks.begin(), toks.begin() + count);
        request.maxNewTokens = 1;
        executor.beginColdRequest(request.modelView(), 0);

        BatchPlan plan{.kind = WorkKind::Prefill, .items = {{id, count, 0}}, .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{id, 0, count, pageTable, 1};
        item.windowTables = windowTables;
        item.inputTokens = std::span<const uint32_t>(toks.data(), count);
        const auto results = executor.prefill(plan, std::span(&item, 1));
        require(results.size() == 1 && results[0].failure.empty() && results[0].consumedPromptTokens == count,
                "prefill failed on " + seqFiles[i].string() + ": " + (results.empty() ? "" : results[0].failure));

        const std::span<const uint16_t> captured = model::RuntimeInstrumentation::lastCapturedRows(executor, 0);
        const uint64_t expected = uint64_t{count} * captureWidth;
        require(captured.size() >= expected, "captured fewer rows than expected");

        fs::path outPath = seqFiles[i];
        outPath.replace_extension(".cap.bf16");
        std::ofstream out(outPath, std::ios::binary);
        out.write(reinterpret_cast<const char *>(captured.data()),
                  static_cast<std::streamsize>(expected * sizeof(uint16_t)));
        require(static_cast<bool>(out), "write failed: " + outPath.string());

        executor.end(id);
        if ((i + 1) % 10 == 0 || i + 1 == seqFiles.size()) {
          const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          std::printf("[%zu/%zu] elapsed=%.1fs last_len=%u -> %s\n", i + 1, seqFiles.size(), el, count,
                      outPath.filename().c_str());
          std::fflush(stdout);
        }
      }
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "batch-capture error: " << e.what() << "\n";
      return 1;
    }
  }
}
