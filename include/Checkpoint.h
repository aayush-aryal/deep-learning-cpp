#pragma once
#include <string>
#include <memory>
#include <cstddef>

class TransformerLM;
class Tokenizer;

struct ModelConfig {
    size_t vocab_size, d_model, num_heads, d_ff, num_layers, max_T;
};

void save_checkpoint(const std::string& path, TransformerLM& model,
                     const ModelConfig& cfg, const Tokenizer& tok);

// returns a model built from the saved config; fills cfg and vocab
std::unique_ptr<TransformerLM> load_checkpoint(const std::string& path,
                                               ModelConfig& cfg, std::string& vocab);