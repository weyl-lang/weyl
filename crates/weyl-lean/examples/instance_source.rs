//! Print the Lean file that decides one claim of a shipped theorem on a finite group, for
//! review of the translation:
//!
//!     cargo run -p weyl-lean --example instance_source -- ssb_boundary idempotent D4

use weyl_lean::{eval, library, translate};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [theorem, claim, group] = args.as_slice() else {
        return Err("usage: instance_source <theorem> <claim> <group>".to_string());
    };
    let theorem = library::find(theorem).ok_or_else(|| format!("no theorem named `{theorem}`"))?;
    let claim = theorem
        .claims
        .iter()
        .find(|c| c.name == *claim)
        .ok_or_else(|| format!("no claim named `{claim}`"))?;
    let group =
        library::instance(group).ok_or_else(|| format!("`{group}` is not a known finite group"))?;
    let cases = eval::evaluate_claim(&theorem, claim, &group)?;
    print!(
        "{}",
        translate::instance_source(&theorem, claim, &group, &cases)?.0
    );
    Ok(())
}
