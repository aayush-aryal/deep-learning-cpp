use std::os::raw::{c_char, c_int, c_void};

// lays the struct out in memory the same way as c 
// so it doesnt break down accross boundaries
#[repr(C)]
pub struct DLTrainer {_private:[u8;0]}

#[repr(C)]
pub struct DLModel { _private: [u8; 0] }

unsafe extern "C"{
    pub fn tensor_create(shape:*const usize, shape_len:usize)->*mut c_void;
    pub fn tensor_free(t: *mut c_void);
    pub fn tensor_set_data(t: *mut c_void, data: *const f32, len:usize);
    pub fn tensor_get_data(t: *mut c_void, out_buffer:*mut f32, len:usize);
    pub fn tensor_ndim(t: *mut c_void)->usize;
    pub fn tensor_get_shape(t: *mut c_void, out_shape: *mut usize, out_len:usize); 
    pub fn tensor_set_elem(t: *mut c_void, idx: *const usize, idx_len:usize, value:f32);
    pub fn tensor_size(t: *mut c_void)->usize;
    pub fn tensor_backward(t:*mut c_void);
    pub fn tensor_set_requires_grad(t: *mut c_void, requires:bool);
    pub fn tensor_get_grad(t: *mut c_void, out_buffer:*mut f32, out_len:usize);



    pub fn tensor_matmul(a: *mut c_void , b: *mut c_void)->*mut c_void;
    pub fn tensor_addition(a: *mut c_void , b: *mut c_void)->*mut c_void;

    pub fn dl_last_error() -> * const c_char; 
    pub fn dl_string_free(s: *mut c_char);

    pub fn dl_model_load(path: *const c_char) -> *mut DLModel;
    pub fn dl_model_generate(m: *mut DLModel, prompt: *const c_char, n_new: usize, temp: f32, seed:u64) -> *mut c_char;

    pub fn dl_model_free(m: *mut DLModel);
    pub fn dl_trainer_set_lr(t: *mut DLTrainer, lr: f32) -> c_int;
    pub fn dl_trainer_create(text_path: *const c_char, d_model: usize, heads:usize, d_ff: usize, layers:usize, max_t: usize, lr:f32)-> *mut DLTrainer;
    pub fn dl_trainer_step(t:*mut DLTrainer, b:usize, seq:usize, out_loss:*mut f32) ->c_int;
    pub fn dl_trainer_val_loss(t:*mut DLTrainer, b:usize, seq:usize, n_batches:usize, out_loss: *mut f32)->c_int;
    pub fn dl_trainer_num_params(t: *mut DLTrainer) -> usize;
    pub fn dl_trainer_save(t: *mut DLTrainer, path: *const c_char) -> c_int;
    pub fn dl_trainer_free(t: *mut DLTrainer);



}