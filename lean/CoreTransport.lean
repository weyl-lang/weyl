/- Substitution at the leaves of a free linear diagram. A table entry is a
   generator image at the particular indices used by this derivation, or a
   structural morphism at its mapped object. Functoriality of the table is a
   separate obligation. -/
namespace WeylCore

inductive Term where
  | atom : Nat → Term
  | comp : Term → Term → Term
  | tensor : Term → Term → Term
  | add : Term → Term → Term
  | scale : Nat → Term → Term
  | close : Term → Term → Term
  | adj : Term → Term

def substitute (images : Nat → Term) : Term → Term
  | .atom i => images i
  | .comp f g => .comp (substitute images f) (substitute images g)
  | .tensor f g => .tensor (substitute images f) (substitute images g)
  | .add f g => .add (substitute images f) (substitute images g)
  | .scale k f => .scale k (substitute images f)
  | .close t f => .close (substitute images t) (substitute images f)
  | .adj f => .adj (substitute images f)

end WeylCore
