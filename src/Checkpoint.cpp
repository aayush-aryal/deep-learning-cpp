#include "Checkpoint.h"
#include "nn/TransformerLM.h"
#include "Tokenizer.h"
#include "Tensor.h"
#include <fstream>
#include <stdexcept>
#include <vector>

static const uint32_t MAGIC = 0x4D4C5431; // "MLT1"

template <typename T>
static void wr(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
static T rd(std::ifstream& f) {
    T v;
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("checkpoint: unexpected end of file");
    return v;
}

void save_checkpoint(const std::string& path, TransformerLM& model,
                     const ModelConfig& cfg, const Tokenizer& tok) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("checkpoint: cannot open " + path);

    wr<uint32_t>(f, MAGIC);
    wr<uint64_t>(f, cfg.vocab_size);
    wr<uint64_t>(f, cfg.d_model);
    wr<uint64_t>(f, cfg.num_heads);
    wr<uint64_t>(f, cfg.d_ff);
    wr<uint64_t>(f, cfg.num_layers);
    wr<uint64_t>(f, cfg.max_T);

    // vocab: chars in id order
    std::vector<int> all_ids;
    for (int i = 0; i < tok.vocab_size(); i++) all_ids.push_back(i);
    std::string vocab = tok.decode(all_ids);
    wr<uint64_t>(f, vocab.size());
    f.write(vocab.data(), vocab.size());

    auto params = model.parameters();
    wr<uint64_t>(f, params.size());
    for (auto& p : params) {
        const auto& shape = p->get_shape();
        wr<uint64_t>(f, shape.size());
        for (size_t d : shape) wr<uint64_t>(f, d);
        const auto& data = p->get_data();
        wr<uint64_t>(f, data.size());
        f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    }
    if (!f) throw std::runtime_error("checkpoint: write failed");
}

std::unique_ptr<TransformerLM> load_checkpoint(const std::string& path,
                                               ModelConfig& cfg, std::string& vocab) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("checkpoint: cannot open " + path);

    if (rd<uint32_t>(f) != MAGIC) throw std::runtime_error("checkpoint: bad magic");
    cfg.vocab_size = rd<uint64_t>(f);
    cfg.d_model    = rd<uint64_t>(f);
    cfg.num_heads  = rd<uint64_t>(f);
    cfg.d_ff       = rd<uint64_t>(f);
    cfg.num_layers = rd<uint64_t>(f);
    cfg.max_T      = rd<uint64_t>(f);

    uint64_t vlen = rd<uint64_t>(f);
    vocab.resize(vlen);
    f.read(&vocab[0], vlen);
    if (!f) throw std::runtime_error("checkpoint: truncated vocab");

    auto model = std::make_unique<TransformerLM>(cfg.vocab_size, cfg.d_model,
                     cfg.num_heads, cfg.d_ff, cfg.num_layers, cfg.max_T);
    auto params = model->parameters();

    uint64_t n = rd<uint64_t>(f);
    if (n != params.size()) throw std::runtime_error("checkpoint: parameter count mismatch");

    for (auto& p : params) {
        uint64_t rank = rd<uint64_t>(f);
        std::vector<size_t> shape;
        for (uint64_t i = 0; i < rank; i++) shape.push_back(rd<uint64_t>(f));
        if (shape != p->get_shape()) throw std::runtime_error("checkpoint: shape mismatch");

        uint64_t count = rd<uint64_t>(f);
        auto& data = p->get_data_ref();
        if (count != data.size()) throw std::runtime_error("checkpoint: size mismatch");
        f.read(reinterpret_cast<char*>(data.data()), count * sizeof(float));
        if (!f) throw std::runtime_error("checkpoint: truncated tensor data");
    }
    return model;
}