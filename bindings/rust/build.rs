fn main() {
    println!("cargo:rustc-link-search=native=../../build-release");
    println!("cargo:rustc-link-lib=static=dl_capi");
    println!("cargo:rustc-link-lib=dylib=c++");
    println!("cargo:rerun-if-changed=../../build-release/libdl_capi.a");
    println!("cargo:rerun-if-changed=../../include/capi.h");
}