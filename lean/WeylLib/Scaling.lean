/-
The proposition checked for a Weyl `scaling_limit of M by theorem T` citation.

A lattice family cited from Weyl as `given M : lattice model from P.F` is the
declaration `WeylLib.P.F : WeylLib.ScalingFamily` in module `WeylLib.P`. This module is
deliberately not re-exported by `WeylLib`: only checks that cite a scaling limit pay for
the analysis imports.
-/
import Mathlib.Analysis.Complex.Norm

/-- Correlators at successive lattice refinements and their proposed continuum
values, indexed by the same configurations of observable insertions. -/
structure WeylLib.ScalingFamily where
  Configuration : Type
  lattice : ℕ → Configuration → ℂ
  continuum : Configuration → ℂ

/-- Every lattice correlator converges to its continuum value. -/
def WeylLib.ScalingFamily.Converges (m : WeylLib.ScalingFamily) : Prop :=
  ∀ x, Filter.Tendsto (fun n => m.lattice n x) Filter.atTop (nhds (m.continuum x))
