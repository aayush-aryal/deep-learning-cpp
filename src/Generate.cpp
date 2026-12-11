#include "Generate.h"
#include "nn/TransformerLM.h"
#include <random>
#include "Tokenizer.h"
#include "Tensor.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <memory>

std::string generate(TransformerLM& model, const Tokenizer& tok, const std::string& prompt, size_t n_new, size_t max_T, float temp, uint64_t seed){
    if (temp <= 0) throw std::invalid_argument("temp must be > 0");
    auto ids= tok.encode(prompt);
    std::mt19937 rng(seed);
    size_t V= tok.vocab_size();
    for (size_t i=0; i<n_new; i++){
        std::vector<int> ctx = (ids.size() > max_T)
    ? std::vector<int>(ids.end() - max_T, ids.end())
    : ids;
    // turn the ids into a tensor
    std::shared_ptr<Tensor>x= std::make_shared<Tensor>(std::vector<size_t>{1,ctx.size()});
    for (size_t j=0; j<ctx.size();j++){
        x->get_data_ref()[j]=static_cast<float>(ctx[j]);
    }
    auto logits= model.forward(x);
    // copy prob for all vocab size char into a vector
    const std::vector<float>& flat = logits->get_data();
    // offset helps get prediction for only the last one
    size_t offset = (ctx.size() - 1) * V;
    std::vector<float> last(flat.begin() + offset, flat.begin() + offset + V);
    for (size_t k=0; k<last.size();k++){
        last[k]=last[k]/temp;
        
    }
    auto m= *std::max_element(last.begin(),last.end());
    for (size_t k=0; k<last.size();k++){
       last[k] = std::exp(last[k] - m);
    }
    std::discrete_distribution<int>dist(last.begin(),last.end());
    auto next= dist(rng);
    ids.push_back(next);
    }

    return tok.decode(ids);
}