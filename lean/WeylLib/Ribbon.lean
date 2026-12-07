/-
The ribbon operator algebra of a finite group, re-exporting `WeylLib.RibbonDefs` together
with the standard tactic and concrete-group environment for interactive proofs.
-/
import WeylLib.RibbonDefs
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.GroupTheory.SpecificGroups.Dihedral
import Mathlib.GroupTheory.SpecificGroups.Quaternion
import Mathlib.Tactic.DeriveFintype
import Mathlib.Tactic.Group
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Abel
