//! Builds the optional C++ bridges to Eigen (`eigen`) and ITensor (`itensor`) and
//! configures the linking of LAPACK (`lapack`), ARPACK (`arpack`) and HDF5 (`hdf5`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=WEYL_EIGEN_INCLUDE");
    println!("cargo:rerun-if-env-changed=WEYL_LAPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=WEYL_ARPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=WEYL_HDF5_LIB_DIR");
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
        println!("cargo:rustc-link-lib=dylib=lapack");
        println!("cargo:rustc-link-lib=dylib=blas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rerun-if-changed=src/itensor.rs");
        println!("cargo:rerun-if-changed=cxx/itensor_bridge.cc");
        println!("cargo:rerun-if-changed=cxx/itensor_bridge.h");
    }

    #[cfg(feature = "lapack")]
    {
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
    }

    #[cfg(feature = "arpack")]
    {
        link_dirs("WEYL_ARPACK_LIB_DIR", None);
        println!("cargo:rustc-link-lib=dylib=arpack");
    }

    #[cfg(feature = "hdf5")]
    {
        // Debian and Ubuntu install the serial build outside the default search path.
        link_dirs(
            "WEYL_HDF5_LIB_DIR",
            Some("/usr/lib/x86_64-linux-gnu/hdf5/serial"),
        );
        println!("cargo:rustc-link-lib=dylib=hdf5");
    }
}

/// Link search directories from `variable` (`:`-separated), else `default` when it
/// exists, each also on the run-time search path.
#[allow(dead_code)]
fn link_dirs(variable: &str, default: Option<&str>) {
    let dirs = match std::env::var(variable) {
        Ok(dirs) => dirs,
        Err(_) => match default {
            Some(dir) if std::path::Path::new(dir).is_dir() => dir.to_string(),
            _ => return,
        },
    };
    for dir in dirs.split(':').filter(|d| !d.is_empty()) {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
