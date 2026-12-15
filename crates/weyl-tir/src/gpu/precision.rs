use super::GpuPlan;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use weyl_types::{EpiKind, EpiMethod, EpiSource, Err};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Compute {
    FP32,
    FP64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum LowPrecision {
    FP16,
    BF16,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum PrecisionPolicy {
    #[default]
    Strict,
    Bounded {
        compute: Compute,
        max_abs_error: f64,
    },
    Mixed {
        input: LowPrecision,
        accumulator: Compute,
        max_abs_error: f64,
    },
}

impl PrecisionPolicy {
    pub fn limit(self) -> Option<f64> {
        match self {
            Self::Strict => None,
            Self::Bounded { max_abs_error, .. } | Self::Mixed { max_abs_error, .. } => {
                Some(max_abs_error)
            }
        }
    }
    pub fn compute(self) -> Compute {
        match self {
            Self::Strict => Compute::FP64,
            Self::Bounded { compute, .. } => compute,
            Self::Mixed { accumulator, .. } => accumulator,
        }
    }
    pub fn input(self) -> Option<LowPrecision> {
        match self {
            Self::Mixed { input, .. } => Some(input),
            _ => None,
        }
    }
    pub fn validate(self) -> Result<(), String> {
        if self.limit().is_some_and(|v| !v.is_finite() || v < 0.) {
            return Err("max_abs_error must be finite and nonnegative".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Magnitude {
    ideal: f64,
    error: f64,
}

fn add(a: f64, b: f64) -> f64 {
    (a + b).next_up()
}
fn mul(a: f64, b: f64) -> f64 {
    (a * b).next_up()
}

impl Compute {
    fn rounding(self) -> (f64, f64, f64) {
        match self {
            Self::FP32 => (2f64.powi(-24), f32::from_bits(1) as f64, f32::MAX as f64),
            Self::FP64 => (2f64.powi(-53), f64::from_bits(1), f64::MAX),
        }
    }
}

impl Magnitude {
    fn input(ideal: f64, policy: PrecisionPolicy) -> Result<Self, String> {
        if !ideal.is_finite() || ideal < 0. {
            return Err("finite input magnitude required".into());
        }
        let mut error = 0.;
        if policy.compute() == Compute::FP32 || policy.input().is_some() {
            let (unit, floor, maximum) = Compute::FP32.rounding();
            if ideal > maximum {
                return Err("input exceeds FP32 range".into());
            }
            error = add(mul(ideal, unit), floor);
        }
        if let Some(dtype) = policy.input() {
            let (unit, floor, maximum) = match dtype {
                LowPrecision::FP16 => (2f64.powi(-11), 2f64.powi(-24), 65504.),
                LowPrecision::BF16 => (
                    2f64.powi(-8),
                    2f64.powi(-133),
                    f32::from_bits(0x7f7f0000) as f64,
                ),
            };
            if ideal > maximum {
                return Err(format!("input exceeds {dtype:?} range"));
            }
            error = add(error, add(mul(add(ideal, error), unit), floor));
        }
        Ok(Self { ideal, error })
    }

    fn dot(self, rhs: Self, n: f64, compute: Compute) -> Result<Self, String> {
        let (unit, floor, maximum) = compute.rounding();
        let nu = mul(n, unit);
        if nu >= 1. {
            return Err("reduction too long for a finite roundoff bound".into());
        }
        let product = mul(self.ideal, rhs.ideal);
        let propagated = add(
            mul(self.error, add(rhs.ideal, rhs.error)),
            mul(self.ideal, rhs.error),
        );
        let roundoff = add(mul(add(product, propagated), unit), floor);
        let term = add(propagated, roundoff);
        let sum = mul(n, add(product, term));
        let gamma = (nu / (1. - nu).next_down()).next_up();
        let accumulation = add(mul(gamma, sum), mul(mul(n, floor), add(1., gamma)));
        if !sum.is_finite() || add(sum, accumulation) > maximum {
            return Err(format!("contraction may overflow {compute:?}"));
        }
        Ok(Self {
            ideal: mul(n, product),
            error: add(mul(n, term), accumulation),
        })
    }
}

impl GpuPlan {
    pub fn source(&self) -> &crate::tensor::TensorProgram {
        self.reference.as_ref().unwrap_or(&self.program)
    }
    pub fn output_error(&self) -> Err {
        let mut err = self.program.err.clone();
        if self.precision != PrecisionPolicy::Strict {
            let accumulation = format!("{:?}", self.precision.compute());
            let input = self
                .precision
                .input()
                .map_or_else(|| accumulation.clone(), |v| format!("{v:?}"));
            err.epi = err.epi.join(&EpiKind::from_source(
                EpiSource::FloatingPoint {
                    input,
                    accumulation,
                },
                EpiMethod::ConservativeBound,
            ));
        }
        err
    }

    pub fn error_bound(&self, maxima: &[f64]) -> Result<f64, String> {
        self.precision
            .bound_against(&self.program, self.source(), maxima)
    }
}
impl PrecisionPolicy {
    pub fn error_bound(
        self,
        program: &crate::tensor::TensorProgram,
        maxima: &[f64],
    ) -> Result<f64, String> {
        self.bound_against(program, program, maxima)
    }
    fn bound_against(
        self,
        program: &crate::tensor::TensorProgram,
        source: &crate::tensor::TensorProgram,
        maxima: &[f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let Some(limit) = self.limit() else {
            return Ok(0.);
        };
        if maxima.len() != program.inputs.len() {
            return Err("one magnitude per input required".into());
        }
        let propagate = |program: &crate::tensor::TensorProgram,
                         policy: PrecisionPolicy|
         -> Result<f64, String> {
            let shapes = program.shapes()?;
            let mut values = maxima
                .iter()
                .map(|&v| Magnitude::input(v, policy))
                .collect::<Result<Vec<_>, _>>()?;
            for (step, shape) in program.steps.iter().zip(&shapes) {
                values.push(values[step.left].dot(
                    values[step.right],
                    shape.reduction_len as f64,
                    policy.compute(),
                )?);
            }
            Ok(values.last().unwrap().error)
        };
        let actual = propagate(program, self)?;
        let bound = if self.compute() == Compute::FP64
            && self.input().is_none()
            && program.steps == source.steps
        {
            0.
        } else {
            add(actual, propagate(source, PrecisionPolicy::Strict)?)
        };
        if bound > limit {
            return Err(format!(
                "absolute roundoff bound {bound:e} exceeds max_abs_error {limit:e}"
            ));
        }
        Ok(bound)
    }
}
