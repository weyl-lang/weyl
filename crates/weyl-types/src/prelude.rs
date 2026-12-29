//! Declarations shared by the type checker and the derivation passes.
//! Estimate outputs are labels of a method. Charges and state names are defaults
//! looked up only after resolving local declarations.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DlogQuantity {
    CriticalPoint,
    CriticalExponent,
}

const DLOG_OUTPUTS: &[(&str, DlogQuantity)] = &[
    ("x_c", DlogQuantity::CriticalPoint),
    ("zν", DlogQuantity::CriticalExponent),
];

/// Resolve a nonempty selection in the order requested. Each physical quantity
/// may be requested once, even if the library adds aliases in the future.
pub fn dlog_outputs(names: &[impl AsRef<str>]) -> Option<Vec<(&str, DlogQuantity)>> {
    let mut outputs = Vec::new();
    for name in names {
        let name = name.as_ref();
        let quantity = lookup(DLOG_OUTPUTS, name)?;
        if outputs.iter().any(|(_, q)| *q == quantity) {
            return None;
        }
        outputs.push((name, quantity));
    }
    (!outputs.is_empty()).then_some(outputs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandCharge {
    ParticleNumber,
    SpinZ,
}

const BAND_CHARGES: &[(&str, BandCharge)] =
    &[("N", BandCharge::ParticleNumber), ("Sᶻ", BandCharge::SpinZ)];

pub fn band_charge(name: &str) -> Option<BandCharge> {
    lookup(BAND_CHARGES, name)
}

/// All of these label the reference state of a vacuum energy series. Only
/// the equilibrium declaration invokes model symmetry selection rules; the
/// ribbon algebra has its own distinguished vacuum element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceState {
    Equilibrium,
    Ground,
    RibbonVacuum,
}

const REFERENCE_STATES: &[(&str, ReferenceState)] = &[
    ("vac", ReferenceState::Equilibrium),
    ("0", ReferenceState::Ground),
    ("GS", ReferenceState::Ground),
    ("Ω", ReferenceState::RibbonVacuum),
];

pub fn reference_state(name: &str) -> Option<ReferenceState> {
    lookup(REFERENCE_STATES, name)
}

fn lookup<T: Copy>(declarations: &[(&str, T)], name: &str) -> Option<T> {
    declarations
        .iter()
        .find_map(|(label, value)| (*label == name).then_some(*value))
}
