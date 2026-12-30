use super::{gauge::root, intertwiner, matrix, monomial, packed};
use crate::modular::ModularCategory;
use std::fmt::Write;
use weyl_topo::{
    lift::{Matrix, Monomial, Presentation},
    twisted_double::TwistedCharacters,
};

pub(in crate::modular) struct DualEncoding {
    pub entries: String,
    pub lookup: &'static str,
    pub args: &'static str,
    pub constructor: String,
    pub action_checks: String,
}
pub(in crate::modular) trait Emit: Presentation {
    const KIND: &'static str;
    const EXTRA: &'static str;
    const GAUGE: &'static str;
    const DUALITY: &'static str;
    const STABILIZER: &'static str;
    const OBSTRUCTION: &'static str;
    fn realize(
        source: &mut String,
        d: &TwistedCharacters,
        symmetry_only: bool,
    ) -> super::RealizationForm;
    fn phase(category: &ModularCategory, i: usize, j: usize) -> Result<String, String>;
    fn gauge(
        source: &mut String,
        d: &TwistedCharacters,
        step: u64,
        action: Self::GaugeAction,
    ) -> &'static str;
    fn duality(action: Self::DualityAction, n: u32, modulus: u64, rank: usize) -> DualEncoding;
}

impl Emit for Monomial {
    const KIND: &'static str = "MonomialData";
    const EXTRA: &'static str = "";
    const GAUGE: &'static str = "import WeylLib.TwistedDoubleLift\n";
    const DUALITY: &'static str = "import WeylLib.TwistedDoubleDualityCertificate\n";
    const STABILIZER: &'static str = "import WeylLib.TwistedDoubleStabilizerCheck\n";
    const OBSTRUCTION: &'static str = "import WeylLib.TwistedMonomialObstruction\n";
    fn realize(
        source: &mut String,
        d: &TwistedCharacters,
        symmetry_only: bool,
    ) -> super::RealizationForm {
        let n = d.n;
        monomial::check_rows(source, d.n_anyons(), n, !symmetry_only);
        super::valid(
            source,
            n,
            "constructor <;> first | exact linkRows | decide +kernel",
        );
        if symmetry_only {
            source.insert_str(0, "import WeylLib.TwistedMonomialSpectrum\n");
            super::RealizationForm::MonomialIntrinsic(n)
        } else {
            super::RealizationForm::FullFusion
        }
    }
    fn phase(_: &ModularCategory, i: usize, j: usize) -> Result<String, String> {
        Ok(format!(
            "realized.not_occurs_of_phase candidate{i} {j} (by decide +kernel) valid primitive relation pos (by decide +kernel)"
        ))
    }
    fn gauge(
        source: &mut String,
        d: &TwistedCharacters,
        step: u64,
        (perm, inv_perm, scale): Self::GaugeAction,
    ) -> &'static str {
        let (size, n) = (d.group.order, d.n);
        let root_def = root(n, step);
        writeln!(
            source,
            r#"def permTable := {}
def invPermTable := {}
def scaleTable := {}
def liftData : data.GaugeLift {n} {step} where
  e := aut
  eta a b := etaTable (a.id.val * {size} + b.id.val)
  image := image
  dimEq := by decide +kernel
  perm i k := permTable (offsets i.val + k)
  invPerm i k := invPermTable (offsets (image i).val + k)
  scale i k := scaleTable (offsets i.val + k)
theorem liftValid : liftData.Valid := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
{root_def}
def auto := liftData.gaugeAuto valid primitive prim extension liftValid"#,
            packed(&perm),
            packed(&inv_perm),
            packed(&scale)
        )
        .unwrap();
        "liftData.onSimples valid primitive prim extension liftValid i"
    }
    fn duality(
        transformations: Self::DualityAction,
        n: u32,
        modulus: u64,
        _: usize,
    ) -> DualEncoding {
        let mut offsets = Vec::new();
        let mut entries: Vec<u64> = Vec::new();
        for block in transformations {
            offsets.push(entries.len());
            entries.extend(block);
        }
        DualEncoding {
            entries: format!(
                "def entryOffsets := {}\ndef entryTable := {}",
                packed(&offsets),
                packed(&entries)
            ),
            lookup: "entryTable (entryOffsets i.val + (k.id.val * dims i.val + a) * dims (image i).val + b)",
            args: "prim extension",
            constructor: format!("{n} {}", modulus / u64::from(n)),
            action_checks: "theorem acts : ∀ i, table.Acts i := by decide +kernel".into(),
        }
    }
}
impl Emit for Matrix {
    const KIND: &'static str = "MatrixData";
    const EXTRA: &'static str = " relation pos";
    const GAUGE: &'static str = "import WeylLib.TwistedMatrixLift\n";
    const DUALITY: &'static str = "import WeylLib.TwistedMatrixDuality\n";
    // Matrix gauge-lift and stabilizer-exclusion theorems both live in TwistedMatrixLift.
    const STABILIZER: &'static str = "import WeylLib.TwistedMatrixLift\n";
    const OBSTRUCTION: &'static str = "import WeylLib.TwistedMatrixObstruction\n";
    fn realize(
        source: &mut String,
        d: &TwistedCharacters,
        symmetry_only: bool,
    ) -> super::RealizationForm {
        let (size, n, rank) = (d.group.order, d.n, d.n_anyons());
        source.insert_str(0, "import WeylLib.TwistedMatrix\n");
        matrix::check_rows(source, rank, size, n, !symmetry_only);
        let checks = "⟨by decide, by decide +kernel, cocycleAll, objRows, distinctRows, linkRows⟩";
        writeln!(
            source,
            r#"theorem valid : data.Valid labelEquiv {n} phi := {checks}
def zeta := Units.mk0 z (Complex.exp_ne_zero _)
theorem primitive : IsPrimitiveRoot (zeta:ℂ) {n} := Complex.isPrimitiveRoot_exp {n} (by decide)
theorem pos : 0 < phi.length := by decide +kernel
abbrev w := valid.twist primitive
abbrev X : I → TwistedDouble w := valid.X primitive relation pos
"#
        )
        .unwrap();
        if symmetry_only {
            source.insert_str(0, Self::GAUGE);
            super::RealizationForm::MatrixSpectrum
        } else {
            super::RealizationForm::FullFusion
        }
    }
    fn phase(category: &ModularCategory, i: usize, j: usize) -> Result<String, String> {
        let k = (1..category.n)
            .find(|&k| weyl_num::Cyclotomic::root(category.n, k.into()) == category.t[j])
            .ok_or("spin is not a root of unity in the specified field")?;
        Ok(format!(
            "realized.not_occurs_of_phase candidate{i} {j} (by decide +kernel) primitive relation pos {k} (by decide +kernel) (by decide +kernel) (by decide +kernel)"
        ))
    }
    fn gauge(
        source: &mut String,
        d: &TwistedCharacters,
        _: u64,
        blocks: Self::GaugeAction,
    ) -> &'static str {
        let (size, n, rank) = (d.group.order, d.n, d.n_anyons());
        writeln!(
            source,
            r#"{}
def liftData : data.GaugeLift {n} where
  e := aut
  eta a b := etaTable (a.id.val * {size} + b.id.val)
  image := image
  mat i a b := entryTable[entryOffsets i.val + a.val * dims (image i).val + b.val]!
theorem liftValid : liftData.Valid := by decide +kernel
{checks}
def auto := liftData.gaugeAuto valid primitive liftValid"#,
            intertwiner::encode(&blocks),
            checks = intertwiner::acts("liftData", rank)
        )
        .unwrap();
        "liftData.onSimples relation pos valid primitive liftValid i (acts i)"
    }
    fn duality(blocks: Self::DualityAction, n: u32, _: u64, rank: usize) -> DualEncoding {
        DualEncoding {
            entries: intertwiner::encode(&blocks),
            lookup: "entryTable[entryOffsets i.val + (k.id.val * dims i.val + a.val) * dims (image i).val + b.val]!",
            args: "",
            constructor: n.to_string(),
            action_checks: intertwiner::acts("table", rank),
        }
    }
}
