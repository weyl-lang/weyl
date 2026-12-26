//! Compile the declaration index from the same module list Lake builds.
use std::{env, fmt::Write, fs, path::PathBuf};

fn main() {
    let root = "../../lean/WeylLib.lean";
    println!("cargo:rerun-if-changed={root}");
    let library = fs::read_to_string(root).expect("read WeylLib.lean");
    let mut index = String::from("&[\n");
    for line in library.lines() {
        let Some(module) = line.trim().strip_prefix("import WeylLib.") else {
            continue;
        };
        assert!(
            module.split('.').all(|part| !part.is_empty()
                && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')),
            "expected a single WeylLib module per import: {line}"
        );
        let path = module.replace('.', "/");
        writeln!(
            index,
            r#"({module:?}, include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../lean/WeylLib/{path}.lean"))),"#
        )
        .unwrap();
    }
    index.push_str("]\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo build directory"));
    fs::write(out.join("modules.rs"), index).expect("write WeylLib module index");
}
