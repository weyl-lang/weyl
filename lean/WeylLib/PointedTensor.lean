import WeylLib.PointedRelative

/-! Coherence of the relative tensor comparison. Each equality is
between maps on the original graded spaces before taking quotients. -/
namespace WeylLib.Pointed.Orbit
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded GroupAlgebra
noncomputable section
variable {A Q : Type} [CommGroup A] [CommGroup Q] {R : Pairing A}
  (D : Orbit R Q) [Fintype D.H] [DecidableEq D.H]
  (X Y Z : Graded D.twist)

theorem actExtend {V W : Graded D.twist} {f : V ⟶ W} {e : V.I → W.I} {c : V.I → ℂ}
    (h : Acts f e c) :
    Acts (extendMap (D:=D) f) (fun p => (e p.1,p.2)) (fun p => c p.1) := by
  rintro ⟨i,a⟩ ⟨j,b⟩
  by_cases t : a=b <;> simp [extendMap,h _ _,t]

/-- Identification of the algebra with the extension of the tensor unit. -/
def unit : carrier D.H ≅ D.extension (𝟙_ (Graded D.twist)) :=
  permIso (Equiv.punitProd D.H).symm (fun h => by
    change (h:D.H).val = D.s 1 * h.val
    rw [D.normal,one_mul]) (fun _ => 1)

theorem actUnit : Acts D.unit.hom (fun h => ((),h)) (fun _ => 1) := fun _ _ => rfl

theorem equivariance :
    D.projection X Y ▷ carrier D.H ≫ D.translateMap (X ⊗ Y) =
      (α_ (D.extension X) (D.extension Y) (carrier D.H)).hom ≫
        D.extension X ◁ D.translateMap Y ≫ D.projection X Y := by
  have l := ((D.actProjection X Y).tensor (actId (carrier D.H))).comp
    (D.actTranslate (X ⊗ Y))
  have r := (actAssoc (D.extension X) (D.extension Y) (carrier D.H)).comp
    (((actId (D.extension X)).tensor (D.actTranslate Y)).comp (D.actProjection X Y))
  apply Map.ext
  rintro ⟨⟨⟨i,h⟩,j,k⟩,t⟩ z
  erw [l _ _,r _ _]
  simp [Topo.DoubleRep.CenterModel.trivial,mul_assoc]

theorem associativity :
    D.projection X Y ▷ D.extension Z ≫ D.projection (X ⊗ Y) Z ≫ extendMap (α_ X Y Z).hom =
    (α_ (D.extension X) (D.extension Y) (D.extension Z)).hom ≫
      D.extension X ◁ D.projection Y Z ≫ D.projection X (Y ⊗ Z) := by
  have l := ((D.actProjection X Y).tensor (actId (D.extension Z))).comp
    ((D.actProjection (X ⊗ Y) Z).comp (D.actExtend (actAssoc X Y Z)))
  have r := (actAssoc (D.extension X) (D.extension Y) (D.extension Z)).comp
    (((actId (D.extension X)).tensor (D.actProjection Y Z)).comp (D.actProjection X (Y ⊗ Z)))
  apply Map.ext
  rintro ⟨⟨⟨i,h⟩,j,k⟩,u,t⟩ z
  erw [l _ _,r _ _]
  have carry (x y w : Q) :
      D.carry (x*y) w * (D.carry x y * h * k) * t =
        D.carry x (y*w) * h * (D.carry y w * k * t) := by
    calc
      _ = (D.carry x y * D.carry (x*y) w) * h * k * t := by ac_rfl
      _ = _ := by rw [D.carry_mul]; ac_rfl
  have a := congrArg (fun c : ℂˣ => (c:ℂ)) (D.balanced_associator (X.deg i) (Y.deg j) (Z.deg u) h k)
  simp only [Units.val_mul] at a
  rw [mul_assoc] at a
  simp only [Topo.DoubleRep.CenterModel.trivial,Units.val_one,one_mul,mul_one,id_eq]
  congr 1
  · exact congrArg (fun m => ((i,j,u),m) = z) (carry (X.deg i) (Y.deg j) (Z.deg u))

theorem left_unit :
    D.unit.hom ▷ D.extension X ≫ D.projection (𝟙_ _) X ≫ extendMap (λ_ X).hom = D.left X := by
  have t : Acts (λ_ X).hom (fun p : Unit × X.I => p.2) (fun _ => 1) := fun _ _ => rfl
  have l := ((D.actUnit).tensor (actId (D.extension X))).comp
    ((D.actProjection _ X).comp (D.actExtend t))
  apply Map.ext
  rintro ⟨h,i,k⟩ z
  erw [l _ _,D.actLeft _ _ _]
  change (if (i,D.carry 1 (X.deg i) * h * k) = z then (1:ℂ)*1 *
    (↑(D.phase h (X.deg i)) * 1) else 0) = _
  simp [mul_comm]

theorem right_unit :
    D.extension X ◁ D.unit.hom ≫ D.projection X (𝟙_ _) ≫ extendMap (ρ_ X).hom =
    D.translateMap X := by
  have t : Acts (ρ_ X).hom (fun p : X.I × Unit => p.1) (fun _ => 1) := fun _ _ => rfl
  have l := ((actId (D.extension X)).tensor D.actUnit).comp
    ((D.actProjection X _).comp (D.actExtend t))
  apply Map.ext
  rintro ⟨⟨i,h⟩,k⟩ z
  erw [l _ _,D.actTranslate _ _ _]
  change (if (i,D.carry (X.deg i) 1 * h * k) = z then (1:ℂ)*1 *
    (↑(D.phase h 1) * 1) else 0) = _
  simp

theorem natural {U V W T : Graded D.twist} (f : U ⟶ V) (g : W ⟶ T) :
    (extendMap (D:=D) f ⊗ₘ extendMap g) ≫ D.projection V T =
      D.projection U W ≫ extendMap (f ⊗ₘ g) := by
  apply Map.ext
  rintro ⟨⟨i,h⟩,j,k⟩ ⟨⟨r,s⟩,l⟩
  erw [applied (D.actProjection _ _) _ _ _]
  change (∑ p : (V.I × D.H) × (T.I × D.H),
    ((if h=p.1.2 then f.mat i p.1.1 else 0) * (if k=p.2.2 then g.mat j p.2.1 else 0)) *
    (if ((p.1.1,p.2.1),D.carry (V.deg p.1.1) (T.deg p.2.1) * p.1.2 * p.2.2) = ((r,s),l)
      then (D.phase p.1.2 (T.deg p.2.1):ℂ) else 0)) =
      ↑(D.phase h (W.deg j)) * (if D.carry (U.deg i) (W.deg j) * h * k = l then
        f.mat i r * g.mat j s else 0)
  rw [Fintype.sum_eq_single ((r,h),(s,k))]
  · by_cases a : f.mat i r = 0
    · simp [a]
    by_cases b : g.mat j s = 0
    · simp [b]
    simp [f.preserves _ _ a,g.preserves _ _ b,mul_ite,mul_comm]
  · rintro ⟨⟨u,a⟩,v,b⟩ ne
    by_cases p : h=a <;> by_cases t : k=b <;> simp [p,t] at *
    exact fun x y _ => (ne x y).elim

/-- A presentation of the tensor equivalence by a universal arrow in the
ambient category, natural in both arguments. The objects, bimodule action
and diagrams are fixed here so an instance checks the same data throughout. -/
structure TensorModel : Prop where
  equivalent : D.extensionFunctor.IsEquivalence
  linear : D.extensionFunctor.Linear ℂ
  balanced : ∀ X Y, D.balanced X Y (D.projection X Y)
  universal : ∀ X Y (T : Vec A) (f : D.extension X ⊗ D.extension Y ⟶ T),
    D.balanced X Y f → ∃! g : D.extension (X ⊗ Y) ⟶ T, D.projection X Y ≫ g = f
  equivariant : ∀ X Y, D.projection X Y ▷ carrier D.H ≫ D.translateMap (X ⊗ Y) =
    (α_ (D.extension X) (D.extension Y) (carrier D.H)).hom ≫
      D.extension X ◁ D.translateMap Y ≫ D.projection X Y
  natural : ∀ {U V W T : Graded D.twist} (f : U ⟶ V) (g : W ⟶ T),
    (extendMap (D:=D) f ⊗ₘ extendMap g) ≫ D.projection V T =
      D.projection U W ≫ extendMap (f ⊗ₘ g)
  assoc : ∀ X Y Z,
    D.projection X Y ▷ D.extension Z ≫ D.projection (X ⊗ Y) Z ≫ extendMap (α_ X Y Z).hom =
    (α_ (D.extension X) (D.extension Y) (D.extension Z)).hom ≫
      D.extension X ◁ D.projection Y Z ≫ D.projection X (Y ⊗ Z)
  left : ∀ X, D.unit.hom ▷ D.extension X ≫ D.projection (𝟙_ _) X ≫
    extendMap (λ_ X).hom = D.left X
  right : ∀ X, D.extension X ◁ D.unit.hom ≫ D.projection X (𝟙_ _) ≫
    extendMap (ρ_ X).hom = D.translateMap X

theorem tensorModel : D.TensorModel where
  equivalent := inferInstance
  linear := inferInstance
  balanced := D.projection_balanced
  universal := D.universal
  equivariant := D.equivariance
  natural := D.natural
  assoc := D.associativity
  left := D.left_unit
  right := D.right_unit

end
end WeylLib.Pointed.Orbit
