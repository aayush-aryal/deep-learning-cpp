#pragma once 
#include <cstddef>
#include <stdbool.h>
#include <stdint.h>

extern "C"{
    typedef void* TensorHandle;
    typedef struct DLTrainer DLTrainer;
    typedef struct DLModel DLModel;

    TensorHandle tensor_create(const size_t* shape, size_t shape_len);
    void tensor_set_data(TensorHandle t, const float* data, size_t len);
    void tensor_get_data(TensorHandle t, float* out_buffer, size_t len);
    size_t tensor_size(TensorHandle t);
    void tensor_get_shape(TensorHandle t, size_t* out_shape, size_t out_len);
    size_t tensor_ndim(TensorHandle t);
    void tensor_set_elem(TensorHandle t, size_t* idx, size_t idx_len, float value);

    void tensor_backward(TensorHandle t);
    void tensor_get_grad(TensorHandle t, float* out_buffer, size_t out_len);
    void tensor_set_requires_grad(TensorHandle t, bool requires);
    

    // tensor operations
    TensorHandle tensor_relu(TensorHandle t);
    TensorHandle tensor_matmul(TensorHandle a, TensorHandle b);
    TensorHandle tensor_addition(TensorHandle a, TensorHandle b);
    void tensor_free(TensorHandle t);


    // transformer specific

    DLTrainer* dl_trainer_create(const char* text_path, size_t d_model, size_t heads, size_t d_ff, size_t layers, size_t max_T, float lr);
    int dl_trainer_step(DLTrainer* trainer,size_t B, size_t T, float* out_loss);
    int dl_trainer_val_loss(DLTrainer* trainer, size_t B, size_t T, size_t n_batches, float* out_loss);
    int dl_trainer_set_lr(DLTrainer* trainer, float lr);
    size_t dl_trainer_num_params(DLTrainer* trainer);
    int dl_trainer_save(DLTrainer* trainer, const char* path);
    void dl_trainer_free(DLTrainer* trainer);
    
    DLModel* dl_model_load(const char* path);
    char* dl_model_generate(DLModel* model, const char* prompt, size_t n_new, float temp, uint64_t seed);
    void dl_model_free(DLModel* model);

    // errors
    const char* dl_last_error(void);
    void dl_string_free(char* s);
    
}