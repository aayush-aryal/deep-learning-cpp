#pragma once
#include <string>
#include <cstddef>
#include <cstdint>
class TransformerLM;
class Tokenizer;
std::string generate(TransformerLM& model, const Tokenizer& tok, const std::string& prompt,
                     size_t n_new, size_t max_T, float temp,uint64_t seed=1234);