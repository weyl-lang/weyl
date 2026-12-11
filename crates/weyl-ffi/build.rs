fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=WEYL_EIGEN_INCLUDE");
    println!("cargo:rerun-if-env-changed=WEYL_LAPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=WEYL_ARPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=WEYL_ITENSOR_DIR");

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

    #[cfg(feature = "itensor")]
    {
        let dir = std::env::var("WEYL_ITENSOR_DIR")
            .expect("feature `itensor`: set WEYL_ITENSOR_DIR to a built ITensor v3 tree");
        let root = std::path::Path::new(&dir);
        assert!(
            root.join("itensor/all.h").is_file() && root.join("lib/libitensor.a").is_file(),
            "feature `itensor`: {dir} has no itensor/all.h and lib/libitensor.a"
        );
        cxx_build::bridge("src/itensor.rs")
            .file("cxx/itensor_bridge.cc")
            // A system include: ITensor's own headers do not build warning-free.
            .flag("-isystem")
            .flag(root)
            .include(".")
            .std("c++17")
            .flag_if_supported("-fconcepts")
            .flag_if_supported("-Wno-unused-parameter")
            .flag_if_supported("-Wno-unused-variable")
            .compile("weyl_itensor_bridge");
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("lib").display()
        );
        println!("cargo:rustc-link-lib=static=itensor");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rerun-if-changed=src/itensor.rs");
        println!("cargo:rerun-if-changed=cxx/itensor_bridge.cc");
        println!("cargo:rerun-if-changed=cxx/itensor_bridge.h");
    }

    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple")
        && std::env::var_os("WEYL_LAPACK_LIB_DIR").is_none()
    {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    } else {
        link_dirs("WEYL_LAPACK_LIB_DIR");
        println!("cargo:rustc-link-lib=dylib=lapack");
        println!("cargo:rustc-link-lib=dylib=blas");
    }

    #[cfg(feature = "arpack")]
    {
        link_dirs("WEYL_ARPACK_LIB_DIR");
        println!("cargo:rustc-link-lib=dylib=arpack");
    }
}

fn link_dirs(variable: &str) {
    let Some(dirs) = std::env::var_os(variable) else {
        return;
    };
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
    }
    for dir in std::env::split_paths(&dirs).filter(|d| !d.as_os_str().is_empty()) {
        println!("cargo:rustc-link-search=native={}", dir.display());
        if std::env::var_os("CARGO_CFG_UNIX").is_some() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
    }
}
