/- A presentation of Core's strict, linear diagram calculus. Object words make
   composition type-check in the kernel. Each generated theorem quantifies over
   every interpretation satisfying the displayed equations of the source theory. -/
namespace WeylCore

abbrev Word := List Nat

/-- A wire label in the free presentation. A symbolic shift stays formal
    until a binder is instantiated by the Core normalizer. -/
inductive Index where
  | literal (value : Int)
  | symbol (name : List Nat)
  | shift (name : List Nat) (offset : Int)
  deriving DecidableEq

structure Diagram where
  Hom : Word → Word → Type
  ident : (a : Word) → Hom a a
  comp : ∀ {a b c}, Hom a b → Hom b c → Hom a c
  tensor : ∀ {a b c d}, Hom a b → Hom c d → Hom (a ++ c) (b ++ d)
  adj : ∀ {a b}, Hom a b → Hom b a
  scale : ∀ {a b}, Nat → Hom a b → Hom a b
  add : ∀ {a b}, Hom a b → Hom a b → Hom a b
  zero : (a b : Word) → Hom a b
  braid : (a b : Word) → Bool → Hom (a ++ b) (b ++ a)
  close : ∀ a b t, Hom (a ++ t) (b ++ t) → Hom a b
  closeZero : ∀ a b t, close a b t (zero (a ++ t) (b ++ t)) = zero a b
  closeAdd : ∀ a b t (f g : Hom (a ++ t) (b ++ t)),
    close a b t (add f g) = add (close a b t f) (close a b t g)
  closeScale : ∀ a b t k (f : Hom (a ++ t) (b ++ t)),
    close a b t (scale k f) = scale k (close a b t f)
  leftId : ∀ {a b} (f : Hom a b), comp (ident a) f = f
  rightId : ∀ {a b} (f : Hom a b), comp f (ident b) = f
  assoc : ∀ {a b c d} (f : Hom a b) (g : Hom b c) (h : Hom c d),
    comp (comp f g) h = comp f (comp g h)
  tensorLeft : ∀ {a b} (f : Hom a b), tensor (ident []) f = f
  tensorRight : ∀ {a b} (f : Hom a b), HEq (tensor f (ident [])) f
  tensorAssoc : ∀ {a b c d e f} (x : Hom a b) (y : Hom c d) (z : Hom e f),
    HEq (tensor (tensor x y) z) (tensor x (tensor y z))
  tensorId : ∀ a b, tensor (ident a) (ident b) = ident (a ++ b)
  interchange : ∀ {a b c d e f} (x : Hom a b) (y : Hom b c) (z : Hom d e) (w : Hom e f),
    comp (tensor x z) (tensor y w) = tensor (comp x y) (comp z w)
  zeroComp : ∀ {a b c} (f : Hom b c), comp (zero a b) f = zero a c
  compZero : ∀ {a b c} (f : Hom a b), comp f (zero b c) = zero a c
  zeroAdd : ∀ {a b} (f : Hom a b), add (zero a b) f = f
  addZero : ∀ {a b} (f : Hom a b), add f (zero a b) = f
  addAssoc : ∀ {a b} (f g h : Hom a b), add (add f g) h = add f (add g h)
  scaleAdd : ∀ {a b} k (f g : Hom a b), scale k (add f g) = add (scale k f) (scale k g)
  addTensor : ∀ {a b c d} (f g : Hom a b) (h : Hom c d),
    tensor (add f g) h = add (tensor f h) (tensor g h)
  tensorAdd : ∀ {a b c d} (f : Hom a b) (g h : Hom c d),
    tensor f (add g h) = add (tensor f g) (tensor f h)
  adjAdd : ∀ {a b} (f g : Hom a b), adj (add f g) = add (adj f) (adj g)
  adjZero : ∀ a b, adj (zero a b) = zero b a
  adjAdj : ∀ {a b} (f : Hom a b), adj (adj f) = f
  adjId : ∀ a, adj (ident a) = ident a
  adjComp : ∀ {a b c} (f : Hom a b) (g : Hom b c),
    adj (comp f g) = comp (adj g) (adj f)
  adjTensor : ∀ {a b c d} (f : Hom a b) (g : Hom c d),
    adj (tensor f g) = tensor (adj f) (adj g)
  adjBraid : ∀ a b i, adj (braid a b i) = braid b a (!i)
  cancel : ∀ a b i, comp (braid a b i) (braid b a (!i)) = ident (a ++ b)
  scaleComp : ∀ {a b c} k (f : Hom a b) (g : Hom b c), comp (scale k f) g = scale k (comp f g)
  compScale : ∀ {a b c} k (f : Hom a b) (g : Hom b c), comp f (scale k g) = scale k (comp f g)
  scaleTensor : ∀ {a b c d} k (f : Hom a b) (g : Hom c d),
    tensor (scale k f) g = scale k (tensor f g)
  tensorScale : ∀ {a b c d} k (f : Hom a b) (g : Hom c d),
    tensor f (scale k g) = scale k (tensor f g)
  swapScale : ∀ {a b} j k (f : Hom a b), scale j (scale k f) = scale k (scale j f)
  compAdd : ∀ {a b c} (f : Hom a b) (g h : Hom b c),
    comp f (add g h) = add (comp f g) (comp f h)
  addComp : ∀ {a b c} (f g : Hom a b) (h : Hom b c),
    comp (add f g) h = add (comp f h) (comp g h)
  swapAdd : ∀ {a b} (f g : Hom a b), add f g = add g f

/-- Strict unit crossings disappear under an object map which sends a
    letter to the tensor unit. All nonempty crossings use the given braid. -/
def Diagram.cross (D : Diagram) : (a b : Word) → Bool → D.Hom (a ++ b) (b ++ a)
  | [], b, _ => cast (by simp) (D.ident b)
  | a, [], _ => cast (by simp) (D.ident a)
  | x :: a, y :: b, i => D.braid (x :: a) (y :: b) i

-- Specialize the orientations so that simp can match a fully reduced
-- Boolean even when the adjacent braid involves distinct object words.
theorem Diagram.cancelLeft (D : Diagram) (a b : Word) :
    D.comp (D.braid a b false) (D.braid b a true) = D.ident (a ++ b) := D.cancel a b false

theorem Diagram.cancelRight (D : Diagram) (a b : Word) :
    D.comp (D.braid a b true) (D.braid b a false) = D.ident (a ++ b) := D.cancel a b true

theorem Diagram.cancelTail (D : Diagram) (a b : Word) (i : Bool) {c} (f : D.Hom (a ++ b) c) :
    D.comp (D.braid a b i) (D.comp (D.braid b a (!i)) f) = f := by
  rw [← D.assoc, D.cancel, D.leftId]

theorem Diagram.square (D : Diagram) {a} {f : D.Hom a a} (h : D.adj f = f)
    (u : D.comp (D.adj f) f = D.ident a) : D.comp f f = D.ident a := by
  rwa [h] at u

end WeylCore

/-! A strict presentation is interpreted in every linear dagger diagram satisfying its
    equations. Only words of generating objects are used as objects. The arrows form
    the quotient of typed expressions by equality in all these models. -/
namespace WeylCore.Presentation

structure Signature where
  Gen : Type
  dom : Gen → Word
  cod : Gen → Word

variable {S : Signature}

structure Model (S : Signature) where
  D : Diagram
  obj : Nat → Word
  gen : ∀ i : S.Gen, D.Hom ((S.dom i).flatMap obj) ((S.cod i).flatMap obj)

def Model.word (M : Model S) (a : Word) := a.flatMap M.obj

theorem Model.unit (M : Model S) : M.word [] = [] := rfl

theorem Model.append (M : Model S) (a b : Word) :
    M.word (a ++ b) = M.word a ++ M.word b := List.flatMap_append

abbrev Model.Hom (M : Model S) (a b : Word) := M.D.Hom (M.word a) (M.word b)

def Model.tensor (M : Model S) {a b c d} (f : M.Hom a b) (g : M.Hom c d) :
    M.Hom (a ++ c) (b ++ d) :=
  cast (by simp only [Model.Hom, Model.append]) (M.D.tensor f g)

def Model.braid (M : Model S) (a b : Word) (i : Bool) :
    M.Hom (a ++ b) (b ++ a) :=
  cast (by simp only [Model.Hom, Model.append]) (M.D.cross (M.word a) (M.word b) i)

def Model.close (M : Model S) (a b t : Word) (f : M.Hom (a ++ t) (b ++ t)) :
    M.Hom a b :=
  M.D.close (M.word a) (M.word b) (M.word t) (cast (by simp only [Model.Hom, Model.append]) f)

inductive Expr (S : Signature) : Word → Word → Type
  | gen (g : S.Gen) : Expr S (S.dom g) (S.cod g)
  | close (a b t : Word) : Expr S (a ++ t) (b ++ t) → Expr S a b
  | braid (a b : Word) (i : Bool) : Expr S (a ++ b) (b ++ a)
  | ident (a : Word) : Expr S a a
  | comp {a b c} : Expr S a b → Expr S b c → Expr S a c
  | tensor {a b c d} : Expr S a b → Expr S c d → Expr S (a ++ c) (b ++ d)
  | add {a b} : Expr S a b → Expr S a b → Expr S a b
  | scale {a b} : Nat → Expr S a b → Expr S a b
  | zero (a b : Word) : Expr S a b
  | adj {a b} : Expr S a b → Expr S b a

def eval (M : Model S) : ∀ {a b}, Expr S a b → M.Hom a b
  | _, _, .gen g => M.gen g
  | _, _, .close a b t f => M.close a b t (eval M f)
  | _, _, .braid a b i => M.braid a b i
  | _, _, .ident a => M.D.ident (M.word a)
  | _, _, .comp f g => M.D.comp (eval M f) (eval M g)
  | _, _, .tensor f g => M.tensor (eval M f) (eval M g)
  | _, _, .add f g => M.D.add (eval M f) (eval M g)
  | _, _, .scale k f => M.D.scale k (eval M f)
  | _, _, .zero a b => M.D.zero (M.word a) (M.word b)
  | _, _, .adj f => M.D.adj (eval M f)

variable (L : Model S → Prop) {a b c d : Word}

def equivalent (a b : Word) : Setoid (Expr S a b) where
  r f g := ∀ M, L M → eval M f = eval M g
  iseqv := {
    refl := fun _ _ _ => rfl
    symm := fun h M hM => (h M hM).symm
    trans := fun h k M hM => (h M hM).trans (k M hM)
  }

abbrev Hom (a b : Word) := Quotient (equivalent L a b)

def classOf (e : Expr S a b) : Hom L a b := Quotient.mk _ e

theorem sound {f g : Expr S a b} (h : ∀ M, L M → eval M f = eval M g) :
    classOf L f = classOf L g := Quotient.sound h

def gen (i : S.Gen) : Hom L (S.dom i) (S.cod i) := classOf L (Expr.gen i)
def braid (a b : Word) (i : Bool) : Hom L (a ++ b) (b ++ a) := classOf L (Expr.braid a b i)
def ident (a : Word) : Hom L a a := classOf L (Expr.ident a)
def zero (a b : Word) : Hom L a b := classOf L (Expr.zero a b)

variable {L}

private theorem congruent {α β γ : Type} (op : α → β → γ) {a b c d}
    (h : a = b) (k : c = d) : op a c = op b d := by rw [h, k]

def comp : Hom L a b → Hom L b c → Hom L a c :=
  Quotient.lift₂ (fun f g => classOf L (Expr.comp f g)) fun _ _ _ _ hf hg =>
    sound L fun M h => congruent M.D.comp (hf M h) (hg M h)
def tensor : Hom L a b → Hom L c d → Hom L (a ++ c) (b ++ d) :=
  Quotient.lift₂ (fun f g => classOf L (Expr.tensor f g)) fun _ _ _ _ hf hg =>
    sound L fun M h => congruent M.tensor (hf M h) (hg M h)
def add : Hom L a b → Hom L a b → Hom L a b :=
  Quotient.lift₂ (fun f g => classOf L (Expr.add f g)) fun _ _ _ _ hf hg =>
    sound L fun M h => congruent M.D.add (hf M h) (hg M h)
def scale (k : Nat) : Hom L a b → Hom L a b :=
  Quotient.lift (fun f => classOf L (Expr.scale k f)) fun _ _ hf =>
    sound L fun M h => congrArg (M.D.scale k) (hf M h)
def close (a b t : Word) : Hom L (a ++ t) (b ++ t) → Hom L a b :=
  Quotient.lift (fun f => classOf L (Expr.close a b t f)) fun _ _ hf =>
    sound L fun M h => congrArg (M.close a b t) (hf M h)
def adj : Hom L a b → Hom L b a :=
  Quotient.lift (fun f => classOf L (Expr.adj f)) fun _ _ hf =>
    sound L fun M h => congrArg M.D.adj (hf M h)

theorem leftId (f : Hom L a b) : comp (ident L a) f = f := by
  induction f using Quotient.inductionOn with
  | _ f => exact sound L fun M _ => M.D.leftId (eval M f)

theorem rightId (f : Hom L a b) : comp f (ident L b) = f := by
  induction f using Quotient.inductionOn with
  | _ f => exact sound L fun M _ => M.D.rightId (eval M f)

theorem assoc (f : Hom L a b) (g : Hom L b c) (h : Hom L c d) :
    comp (comp f g) h = comp f (comp g h) := by
  induction f using Quotient.inductionOn with | _ f =>
  induction g using Quotient.inductionOn with | _ g =>
  induction h using Quotient.inductionOn with | _ h =>
  exact sound L fun M _ => M.D.assoc (eval M f) (eval M g) (eval M h)

/-- Descent is required on the entire hom set, including arbitrary composites of
    generators, modulo all consequences of the equations of the presentation. -/
structure StrictFunctor (L : Model S → Prop) (M : Model S) where
  map : ∀ {a b}, Hom L a b → M.Hom a b
  map_unit : M.word [] = []
  map_tensor_obj : ∀ a b, M.word (a ++ b) = M.word a ++ M.word b
  map_gen : ∀ i, map (gen L i) = M.gen i
  map_braid : ∀ a b i, map (braid L a b i) = M.braid a b i
  map_id : ∀ a, map (ident L a) = M.D.ident (M.word a)
  map_comp : ∀ {a b c} (f : Hom L a b) (g : Hom L b c), map (comp f g) = M.D.comp (map f) (map g)
  map_tensor : ∀ {a b c d} (f : Hom L a b) (g : Hom L c d),
    map (tensor f g) = M.tensor (map f) (map g)
  map_zero : ∀ a b, map (zero L a b) = M.D.zero (M.word a) (M.word b)
  map_add : ∀ {a b} (f g : Hom L a b), map (add f g) = M.D.add (map f) (map g)
  map_scale : ∀ {a b} k (f : Hom L a b), map (scale k f) = M.D.scale k (map f)
  map_close : ∀ a b t (f : Hom L (a ++ t) (b ++ t)),
    map (close a b t f) = M.close a b t (map f)
  map_adj : ∀ {a b} (f : Hom L a b), map (adj f) = M.D.adj (map f)

def descend {M : Model S} (h : L M) : StrictFunctor L M where
  map := Quotient.lift (eval M) (fun _ _ eq => eq M h)
  map_unit := M.unit
  map_tensor_obj := M.append
  map_gen _ := rfl
  map_braid _ _ _ := rfl
  map_id _ := rfl
  map_comp f g := Quotient.inductionOn₂ f g (fun _ _ => rfl)
  map_tensor f g := Quotient.inductionOn₂ f g (fun _ _ => rfl)
  map_zero _ _ := rfl
  map_add f g := Quotient.inductionOn₂ f g (fun _ _ => rfl)
  map_scale _ f := Quotient.inductionOn f (fun _ => rfl)
  map_close _ _ _ f := Quotient.inductionOn f (fun _ => rfl)
  map_adj f := Quotient.inductionOn f (fun _ => rfl)

theorem StrictFunctor.onExpression {M : Model S} (F : StrictFunctor L M)
    (e : Expr S a b) : F.map (classOf L e) = eval M e := by
  induction e with
  | gen g => exact F.map_gen g
  | braid a b i => exact F.map_braid a b i
  | ident a => exact F.map_id a
  | zero a b => exact F.map_zero a b
  | comp f g hf hg =>
    exact (F.map_comp (classOf L f) (classOf L g)).trans (congruent M.D.comp hf hg)
  | tensor f g hf hg =>
    exact (F.map_tensor (classOf L f) (classOf L g)).trans (congruent M.tensor hf hg)
  | add f g hf hg =>
    exact (F.map_add (classOf L f) (classOf L g)).trans (congruent M.D.add hf hg)
  | scale k f hf =>
    exact (F.map_scale k (classOf L f)).trans (congrArg (M.D.scale k) hf)
  | close a b t f hf =>
    exact (F.map_close a b t (classOf L f)).trans (congrArg (M.close a b t) hf)
  | adj f hf => exact (F.map_adj (classOf L f)).trans (congrArg M.D.adj hf)

theorem StrictFunctor.unique {M : Model S} (F G : StrictFunctor L M) (f : Hom L a b) :
    F.map f = G.map f := by
  induction f using Quotient.inductionOn with
  | _ e => exact (F.onExpression e).trans (G.onExpression e).symm

theorem ext {x y : Hom L a b} (h : ∀ M (p : L M), (descend p).map x = (descend p).map y) :
    x = y := by
  induction x using Quotient.inductionOn with | _ x =>
  induction y using Quotient.inductionOn with | _ y =>
  exact sound L h

theorem hext {x : Hom L a b} {y : Hom L c d} (ha : a = c) (hb : b = d)
    (h : ∀ M (p : L M), HEq ((descend p).map x) ((descend p).map y)) : HEq x y := by
  subst c d
  exact heq_of_eq (ext fun M p => eq_of_heq (h M p))

theorem Model.tensor_heq (M : Model S) (x : M.Hom a b) (y : M.Hom c d) :
    HEq (M.tensor x y) (M.D.tensor x y) := cast_heq _ _

private theorem tensorCongr (D : Diagram) {a b c d e f g h : Word}
    {x : D.Hom a b} {y : D.Hom c d} {z : D.Hom e f} {w : D.Hom g h}
    (ha : a = e) (hb : b = f) (hc : c = g) (hd : d = h)
    (hx : HEq x z) (hy : HEq y w) : HEq (D.tensor x y) (D.tensor z w) := by
  subst e f g h
  rw [eq_of_heq hx, eq_of_heq hy]

theorem tensorLeft (x : Hom L a b) : tensor (ident L []) x = x := by
  apply ext
  intro M p
  rw [StrictFunctor.map_tensor, StrictFunctor.map_id]
  exact eq_of_heq ((M.tensor_heq _ _).trans (heq_of_eq (M.D.tensorLeft _)))

theorem tensorRight (x : Hom L a b) : HEq (tensor x (ident L [])) x := by
  apply hext (List.append_nil a) (List.append_nil b)
  intro M p
  rw [StrictFunctor.map_tensor, StrictFunctor.map_id]
  exact (M.tensor_heq _ _).trans (M.D.tensorRight _)

theorem tensorAssoc {e f} (x : Hom L a b) (y : Hom L c d) (z : Hom L e f) :
    HEq (tensor (tensor x y) z) (tensor x (tensor y z)) := by
  apply hext (List.append_assoc _ _ _) (List.append_assoc _ _ _)
  intro M p
  simp only [StrictFunctor.map_tensor]
  refine (M.tensor_heq _ _).trans (HEq.trans ?_ (M.tensor_heq _ _).symm)
  refine HEq.trans (tensorCongr M.D (M.append a c) (M.append b d) rfl rfl
    (M.tensor_heq _ _) HEq.rfl) ?_
  exact (M.D.tensorAssoc _ _ _).trans (tensorCongr M.D rfl rfl
    (M.append c e).symm (M.append d f).symm HEq.rfl (M.tensor_heq _ _).symm)

private theorem compCongr (D : Diagram) {a b c d e f : Word}
    {x : D.Hom a b} {y : D.Hom b c} {z : D.Hom d e} {w : D.Hom e f}
    (ha : a = d) (hb : b = e) (hc : c = f)
    (hx : HEq x z) (hy : HEq y w) : HEq (D.comp x y) (D.comp z w) := by
  subst d e f
  rw [eq_of_heq hx, eq_of_heq hy]

theorem interchange {e f} (x : Hom L a b) (y : Hom L b c) (z : Hom L d e) (w : Hom L e f) :
    comp (tensor x z) (tensor y w) = tensor (comp x y) (comp z w) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_tensor, StrictFunctor.map_comp]
  apply eq_of_heq
  refine HEq.trans (compCongr M.D (M.append a d) (M.append b e) (M.append c f)
    (M.tensor_heq _ _) (M.tensor_heq _ _)) ?_
  exact (heq_of_eq (M.D.interchange _ _ _ _)).trans (M.tensor_heq _ _).symm

theorem tensorId (L : Model S → Prop) (a b : Word) :
    tensor (ident L a) (ident L b) = ident L (a ++ b) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_tensor, StrictFunctor.map_id]
  apply eq_of_heq
  refine HEq.trans (M.tensor_heq _ _) ?_
  rw [M.D.tensorId]
  have congr : ∀ u v, u = v → HEq (M.D.ident u) (M.D.ident v) := by
    intro u v h
    subst v
    rfl
  exact congr _ _ (M.append a b).symm

theorem adjComp (x : Hom L a b) (y : Hom L b c) :
    adj (comp x y) = comp (adj y) (adj x) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_adj, StrictFunctor.map_comp, M.D.adjComp]

theorem adjAdj (x : Hom L a b) : adj (adj x) = x := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_adj, M.D.adjAdj]

theorem addComp (x y : Hom L a b) (z : Hom L b c) :
    comp (add x y) z = add (comp x z) (comp y z) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_add, StrictFunctor.map_comp, M.D.addComp]

theorem compAdd (x : Hom L a b) (y z : Hom L b c) :
    comp x (add y z) = add (comp x y) (comp x z) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_add, StrictFunctor.map_comp, M.D.compAdd]

theorem adjTensor (x : Hom L a b) (y : Hom L c d) :
    adj (tensor x y) = tensor (adj x) (adj y) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_adj, StrictFunctor.map_tensor]
  have congr {a b c d} {x : M.D.Hom a b} {y : M.D.Hom c d}
      (ha : a = c) (hb : b = d) (h : HEq x y) : HEq (M.D.adj x) (M.D.adj y) := by
    subst c d
    rw [eq_of_heq h]
  apply eq_of_heq
  refine HEq.trans (congr (M.append a c) (M.append b d) (M.tensor_heq _ _)) ?_
  exact (heq_of_eq (M.D.adjTensor _ _)).trans (M.tensor_heq _ _).symm

theorem scaleComp (k : Nat) (x : Hom L a b) (y : Hom L b c) :
    comp (scale k x) y = scale k (comp x y) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_scale, StrictFunctor.map_comp, M.D.scaleComp]

theorem compScale (k : Nat) (x : Hom L a b) (y : Hom L b c) :
    comp x (scale k y) = scale k (comp x y) := by
  apply ext
  intro M p
  simp only [StrictFunctor.map_scale, StrictFunctor.map_comp, M.D.compScale]

end WeylCore.Presentation
