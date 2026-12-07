//! Builds the optional foreign parts: the C++ bridge to Eigen (`eigen`) and the
//! `bindgen` bindings to LAPACK's Fortran ABI (`lapack`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=WEYL_EIGEN_INCLUDE");
    println!("cargo:rerun-if-env-changed=WEYL_LAPACK_LIB_DIR");

    #[cfg(feature = "eigen")]
    {
        let include = std::env::var("WEYL_EIGEN_INCLUDE")
            .unwrap_or_else(|_| "/usr/include/eigen3".to_string());
        assert!(
            std::path::Path::new(&include).join("Eigen/Dense").is_file(),
            "feature `eigen`: no Eigen headers at {include}; set WEYL_EIGEN_INCLUDE"
        );
        cxx_build::bridge("src/eigen.rs")
            .file("cxx/eigen_bridge.cc")
            .include(&include)
            .include(".")
            .std("c++17")
            .flag_if_supported("-Wno-unused-parameter")
            .compile("weyl_eigen_bridge");
        println!("cargo:rerun-if-changed=src/eigen.rs");
        println!("cargo:rerun-if-changed=cxx/eigen_bridge.cc");
        println!("cargo:rerun-if-changed=cxx/eigen_bridge.h");
    }

    #[cfg(feature = "lapack")]
    {
        let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("set by cargo"));
        bindgen::Builder::default()
            .header("cabi/lapack_abi.h")
            .allowlist_function("dsyev_")
            .generate()
            .expect("bindgen on cabi/lapack_abi.h")
            .write_to_file(out.join("lapack_abi.rs"))
            .expect("write the bindings");
        if let Ok(dirs) = std::env::var("WEYL_LAPACK_LIB_DIR") {
            // DT_RPATH rather than DT_RUNPATH: the loader searches a DT_RPATH for the
            // dependencies of everything this library loads, so liblapack finds its own
            // libblas and libgfortran in the same directories.
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
            for dir in dirs.split(':').filter(|d| !d.is_empty()) {
                println!("cargo:rustc-link-search=native={dir}");
                println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
            }
        }
        println!("cargo:rustc-link-lib=dylib=lapack");
        println!("cargo:rustc-link-lib=dylib=blas");
        println!("cargo:rerun-if-changed=cabi/lapack_abi.h");
    }
}
