#include "capi.h"
#include "Tensor.h"
#include <vector>
#include <memory>
#include <string>
#include <cstring>
#include <stdexcept>
#include "Checkpoint.h"
#include "Tokenizer.h"
#include "TextDataset.h"
#include "Generate.h"
#include "nn/TransformerLM.h"
#include "Adam.h"
#include "utility.h"

static thread_local std::string last_error;
template<typename F, typename R>
static R guard(F&& body, R fail){
    last_error.clear();
    try{return body();}
    catch (const std::exception& e) { last_error = e.what(); }
    catch (...) { last_error = "unknown error"; }
    return fail;
}

// DLModel and others
struct DLModel{
    ModelConfig config;
    std::unique_ptr<TransformerLM> model;
    Tokenizer tok;
};


struct DLTrainer{
    TextDataset data;
    ModelConfig config;
    TransformerLM model;
    Adam opt;


    DLTrainer(const std::string& text, size_t d_model, size_t num_heads, size_t d_ff, 
    size_t layers, size_t max_T, float lr)
    : data(text),
    config{static_cast<size_t>(data.tokenizer().vocab_size()), d_model,  num_heads, d_ff, layers, max_T},
    model(config.vocab_size, config.d_model, config.num_heads, config.d_ff, config.num_layers, config.max_T),
    opt(model.parameters(), lr) {}
};

extern "C"{
    TensorHandle tensor_create(const size_t* shape, size_t shape_len){
        // create vector of appropriate size
        std::vector<size_t> shape_vec(shape, shape+shape_len);
        // create a shared tensor object and store it as t
        auto t= std::make_shared<Tensor>(shape_vec);
        // we need a pointer to this obj that is last beyonf this func so 
        auto* handle= new std::shared_ptr<Tensor>(t);
        // static cast and return the tensor since c does not understand other types
        return static_cast<void*>(handle);
    }

    void tensor_set_data(TensorHandle t, const float* data, size_t len){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        auto& data_ref= (*tensor_ptr)->get_data_ref();
        for (size_t i = 0; i < len; i++) data_ref[i] = data[i];
    }

    void tensor_set_elem(TensorHandle t, size_t* idx, size_t idx_len, float value){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        std::vector<size_t>idx_vec(idx, idx+idx_len);
        (*tensor_ptr)->set(idx_vec,value);
    }

    void tensor_get_data(TensorHandle t, float* out_buffer, size_t len){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        const auto& data= (*tensor_ptr)->get_data();
        for(size_t i=0; i<len; i++) out_buffer[i]= data[i];
    }

    void tensor_get_shape(TensorHandle t, size_t* out_shape, size_t out_len){
        auto* tensor_ptr=static_cast<std::shared_ptr<Tensor>*>(t);
        auto shape= (*tensor_ptr)->get_shape();
        for (int i=0; i<out_len;i++)out_shape[i]=shape[i];
    }

    size_t tensor_ndim(TensorHandle t){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        return (*tensor_ptr)->get_shape().size();
    }

    size_t tensor_size(TensorHandle t){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        return (*tensor_ptr)->get_data().size();  
    }

    TensorHandle tensor_relu(TensorHandle t){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        auto result= (*tensor_ptr)->relu();
        auto* handle= new std::shared_ptr<Tensor>(result);
        return static_cast<void*>(handle);
    }

    void tensor_free(TensorHandle t){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        delete tensor_ptr;
    }

    TensorHandle tensor_matmul(TensorHandle a, TensorHandle b){
        auto* a_ptr= static_cast<std::shared_ptr<Tensor>*>(a);
        auto* b_ptr= static_cast<std::shared_ptr<Tensor>*>(b);
        auto result =(*a_ptr)->matmul(*b_ptr);
        auto* handle= new std::shared_ptr<Tensor>(result);
        return static_cast<void*>(handle);
    }

    TensorHandle tensor_addition(TensorHandle a, TensorHandle b){
        auto* a_ptr= static_cast<std::shared_ptr<Tensor>*>(a);
        auto* b_ptr= static_cast<std::shared_ptr<Tensor>*>(b);
        auto result=(*a_ptr)->add(*b_ptr);
        auto* handle= new std::shared_ptr<Tensor>(result);
        return static_cast<void*>(handle);
    }

    void tensor_backward(TensorHandle t){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        (*tensor_ptr)->backward();
    }

    void tensor_set_requires_grad(TensorHandle t, bool requires){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        (*tensor_ptr)->set_requires_grad(requires);
    }

    void tensor_get_grad(TensorHandle t, float* out_buffer, size_t out_len){
        auto* tensor_ptr= static_cast<std::shared_ptr<Tensor>*>(t);
        std::vector<float>& grad= (*tensor_ptr)->get_grad();
        for (int i=0; i<out_len;i++){out_buffer[i]=grad[i];}
    }

    const char* dl_last_error(void) { return last_error.c_str(); }
    void dl_string_free(char* s) { delete[] s; }

    DLModel* dl_model_load(const char* path){
        return guard([&]()-> DLModel* {
            if (!path) throw std::invalid_argument("dl_model_load: null path");
            ModelConfig cfg;
            std::string vocab;
            auto m= load_checkpoint(path, cfg, vocab);
            return new DLModel{cfg, std::move(m), Tokenizer(vocab)};
        }, static_cast<DLModel*>(nullptr));
    }

    char* dl_model_generate(DLModel* m, const char* prompt, size_t n_new, float temp, uint64_t seed) {
        return guard([&]() -> char* {
            if (!m || !prompt) throw std::invalid_argument("dl_model_generate: null argument");
            std::string s = generate(*m->model, m->tok, prompt, n_new, m->config.max_T, temp, seed);
            char* out = new char[s.size() + 1];
            std::memcpy(out, s.c_str(), s.size() + 1);
            return out;
        }, static_cast<char*>(nullptr));
    }

    void dl_model_free(DLModel* m) { delete m; }


    // trainer

    DLTrainer* dl_trainer_create(const char* text_path, size_t d_model, size_t heads, size_t d_ff,
    size_t layers, size_t max_T, float lr){
        return guard([&]() -> DLTrainer* {
            if (!text_path) throw std::invalid_argument("dl_trainer_create: null path");
            return new DLTrainer(read_file(text_path), d_model, heads, d_ff, layers, max_T, lr);
        }, static_cast<DLTrainer*>(nullptr));
    }

    int dl_trainer_step( DLTrainer* t, size_t B, size_t T, float* out_loss){
        return guard([&]() -> int {
        if (!t) throw std::invalid_argument("dl_trainer_step: null trainer");
        auto [x, y] = t->data.get_batch(B, T, true);
        auto loss = cross_entropy(t->model.forward(x), y);
        loss->backward();
        t->opt.step();
        t->opt.zero_grad();
        if (out_loss) *out_loss = loss->get_data()[0];
        return 0;
    }, -1);
    }

    int dl_trainer_val_loss(DLTrainer* t, size_t B, size_t T, size_t n_batches, float* out_loss) {
    return guard([&]() -> int {
        if (!t || n_batches == 0) throw std::invalid_argument("dl_trainer_val_loss: bad argument");
        double sum = 0.0;
        for (size_t i = 0; i < n_batches; i++) {
            auto [x, y] = t->data.get_batch(B, T, false);
            sum += cross_entropy(t->model.forward(x), y)->get_data()[0];
        }
        if (out_loss) *out_loss = static_cast<float>(sum / n_batches);
        return 0;
    }, -1);
}

int dl_trainer_set_lr(DLTrainer* t, float lr) {
    return guard([&]() -> int {
        if (!t) throw std::invalid_argument("dl_trainer_set_lr: null trainer");
        t->opt.set_lr(lr);
        return 0;
    }, -1);
}

size_t dl_trainer_num_params(DLTrainer* t) {
    return guard([&]() -> size_t {
        if (!t) throw std::invalid_argument("dl_trainer_num_params: null trainer");
        size_t n = 0;
        for (auto& p : t->model.parameters()) n += p->get_data().size();
        return n;
    }, static_cast<size_t>(0));
}

int dl_trainer_save(DLTrainer* t, const char* path) {
    return guard([&]() -> int {
        if (!t || !path) throw std::invalid_argument("dl_trainer_save: null argument");
        save_checkpoint(path, t->model, t->config, t->data.tokenizer());
        return 0;
    }, -1);
}

void dl_trainer_free(DLTrainer* t) { delete t; }



}