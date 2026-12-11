use crate::ffi::*;
use std::ffi::{CStr, CString};


fn last_error()->String{
    unsafe{
        let p= dl_last_error();
        if p.is_null(){"unknown error".into()}
        else{CStr::from_ptr(p).to_string_lossy().into_owned()}
    }
}


fn cstr(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| "string contains a NUL byte".to_string())
}


fn check(code: i32) -> Result<(), String> {
    if code == 0 { Ok(()) } else { Err(last_error()) }
}

pub struct Model {ptr: *mut DLModel}



impl Model {
    pub fn load(path: &str)-> Result<Self,String> {
        let p= cstr(path)?;
        let ptr= unsafe {dl_model_load(p.as_ptr())};
        if ptr.is_null() {Err(last_error())} else {Ok(Model{ptr})}
    }

    pub fn generate(&mut self, prompt: &str, n_new: usize, temp:f32, seed:u64)->Result<String,String>{
        let p=cstr(prompt)?;
        unsafe{
            let out= dl_model_generate(self.ptr,p.as_ptr(),n_new, temp, seed);
            if out.is_null() {return Err(last_error());}
            let s= CStr::from_ptr(out).to_string_lossy().into_owned();
            dl_string_free(out);
            Ok(s)
        }

    }
}

impl Drop for Model {
    fn drop(&mut self) { unsafe { dl_model_free(self.ptr) } }
}


pub struct TrainConfig {
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub layers: usize,
    pub max_t: usize,
    pub lr: f32,
}


pub struct Trainer {ptr: *mut DLTrainer}


impl Trainer {
    pub fn new(text_path: &str, c: &TrainConfig)->Result<Self,String>{
        let p= cstr(text_path)?;
        let ptr= unsafe{
            dl_trainer_create(p.as_ptr(), c.d_model, c.heads, c.d_ff, c.layers, c.max_t, c.lr)

        };
        if ptr.is_null() {Err(last_error())} else {Ok(Trainer{ptr})}

    }

    pub fn step (&mut self, b:usize, seq:usize)->Result<f32,String>{
        let mut loss= 0.0f32;
         check(unsafe { dl_trainer_step(self.ptr, b, seq, &mut loss) })?;
         Ok(loss)
    }

    pub fn val_loss(&mut self, b:usize, seq:usize, n_batches:usize)->Result<f32,String>{
        let mut loss= 0.0f32;
        check(unsafe { dl_trainer_val_loss(self.ptr, b, seq, n_batches, &mut loss)})?;
        Ok(loss)
    }

    pub fn set_lr(&mut self, lr:f32)->Result<(), String> {
        check(unsafe {dl_trainer_set_lr(self.ptr, lr)})
    }

    pub fn num_params(&self)->usize{
        unsafe {dl_trainer_num_params(self.ptr)}
    }

    pub fn save(&mut self, path:&str)-> Result<(),String>{
        let p= cstr(path)?;
        check(unsafe{dl_trainer_save(self.ptr, p.as_ptr())})
    }
}

impl Drop for Trainer {
        fn drop(&mut self) { unsafe { dl_trainer_free(self.ptr) } }
    }





