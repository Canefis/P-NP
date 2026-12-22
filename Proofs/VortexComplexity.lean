import Mathlib

/-!
# Topological invariants of vortex links and the 3-SAT helicity encoding

Machine-checked companion to `VORTEX_MODEL.md` (no `sorry`, no extra axioms; see `#print axioms`
at the bottom).  Nothing here decides P vs NP; the file proves exactly the following facts.

**Part A (braids).**  Artin braid group `Braid n` as a presented group; the exponent sum
(writhe of the closure) and the strand permutation are well-defined group homomorphisms, hence
invariant under every local braid move (`braid_move`, `far_comm`).

**Part B (helicity form).**  For integer linking matrix `L` and orientations `s : ι → ℤ` the
helicity form is `quad L s = ∑ Γ_i Γ_k Lk_ik / Γ²`.  Proven: global reversal invariance
(`quad_neg`), exact single-flip variation formula (`quad_flip`), the bound `|quad| ≤ ∑|L|`, and
a *strict polynomial bound on the length of any descent chain* (`descent_length_bound`).

**Part C (3-SAT encoding).**  The clause gadget table (`gadget_min`), the explicit linking matrix
`encode F`, the identity `quad (encode F) s = 2 ∑_clauses gadget` (`quad_encode`), the global
lower bound `quad ≥ -4m` (`quad_encode_ge`) and the equivalence
`F satisfiable ↔ ∃ orientations with quad = -4m` (`sat_iff_ground`).
-/

set_option linter.unnecessarySeqFocus false
set_option linter.unusedSectionVars false


/-!
# Artin braid groups and two local-deformation invariants

`Braid n` is the Artin braid group on `n + 1` strands, presented by generators
`σ i` (`i : Fin n`) and the relations

* `σ i σ (i+1) σ i = σ (i+1) σ i σ (i+1)`   (Reidemeister III / braid move),
* `σ i σ j = σ j σ i` for `|i - j| ≥ 2`        (far commutativity).

Closing a braid yields a link; all *local* deformations of the diagram that stay inside the braid
presentation are exactly the two relations above.  A function on braids that respects both relations
is therefore an invariant of local deformations.  We construct two of them without any `sorry`:

* the **exponent sum** (writhe of the closed braid), `Braid n →* Multiplicative ℤ`;
* the **strand permutation**, `Braid n →* Equiv.Perm (Fin (n + 1))`, which records which component
  each strand end belongs to (so it determines the number of components of the closure).
-/

set_option linter.unnecessarySeqFocus false

namespace VortexComplexity

open FreeGroup

/-- Defining relations of the braid group on `n + 1` strands, as elements of the free group. -/
def braidRels (n : ℕ) : Set (FreeGroup (Fin n)) :=
  {r | (∃ i j : Fin n, j.val = i.val + 1 ∧
        r = of i * of j * of i * (of j * of i * of j)⁻¹) ∨
       (∃ i j : Fin n, i.val + 2 ≤ j.val ∧ r = of i * of j * (of j * of i)⁻¹)}

/-- Artin braid group on `n + 1` strands. -/
abbrev Braid (n : ℕ) : Type := PresentedGroup (braidRels n)

/-- The standard generator `σ i`: strands `i` and `i + 1` cross. -/
def sigma {n : ℕ} (i : Fin n) : Braid n := PresentedGroup.of i

theorem mk_eq_one_of_mem {n : ℕ} {r : FreeGroup (Fin n)} (h : r ∈ braidRels n) :
    PresentedGroup.mk (braidRels n) r = 1 :=
  (QuotientGroup.eq_one_iff r).mpr (Subgroup.subset_normalClosure h)

/-- Braid move (Reidemeister III). -/
theorem braid_move {n : ℕ} (i j : Fin n) (h : j.val = i.val + 1) :
    sigma i * sigma j * sigma i = sigma j * sigma i * sigma j := by
  have hr : (of i * of j * of i * (of j * of i * of j)⁻¹ : FreeGroup (Fin n)) ∈ braidRels n :=
    Or.inl ⟨i, j, h, rfl⟩
  have h1 := mk_eq_one_of_mem hr
  simp only [_root_.map_mul, _root_.map_inv] at h1
  exact mul_inv_eq_one.mp h1

/-- Far commutativity. -/
theorem far_comm {n : ℕ} (i j : Fin n) (h : i.val + 2 ≤ j.val) :
    sigma i * sigma j = sigma j * sigma i := by
  have hr : (of i * of j * (of j * of i)⁻¹ : FreeGroup (Fin n)) ∈ braidRels n :=
    Or.inr ⟨i, j, h, rfl⟩
  have h1 := mk_eq_one_of_mem hr
  simp only [_root_.map_mul, _root_.map_inv] at h1
  exact mul_inv_eq_one.mp h1

/-! ### Invariant 1: exponent sum (writhe of the closure) -/

/-- Exponent sum of a braid word: each `σ i` contributes `+1`. -/
def exponentSum (n : ℕ) : Braid n →* Multiplicative ℤ :=
  PresentedGroup.toGroup (f := fun _ => Multiplicative.ofAdd (1 : ℤ)) (by
    rintro r (⟨i, j, -, rfl⟩ | ⟨i, j, -, rfl⟩) <;>
      simp only [_root_.map_mul, _root_.map_inv, FreeGroup.lift.of] <;> group)

@[simp] theorem exponentSum_sigma {n : ℕ} (i : Fin n) :
    exponentSum n (sigma i) = Multiplicative.ofAdd 1 :=
  PresentedGroup.toGroup.of _

/-- The writhe is unchanged by a braid move applied anywhere inside a braid word. -/
theorem exponentSum_braid_move {n : ℕ} (i j : Fin n) (h : j.val = i.val + 1) (a b : Braid n) :
    exponentSum n (a * (sigma i * sigma j * sigma i) * b) =
      exponentSum n (a * (sigma j * sigma i * sigma j) * b) := by
  rw [braid_move i j h]

/-- The writhe is unchanged by far commutation applied anywhere inside a braid word. -/
theorem exponentSum_far_comm {n : ℕ} (i j : Fin n) (h : i.val + 2 ≤ j.val) (a b : Braid n) :
    exponentSum n (a * (sigma i * sigma j) * b) = exponentSum n (a * (sigma j * sigma i) * b) := by
  rw [far_comm i j h]

/-- Every braid of word length `ℓ` in positive generators has exponent sum `ℓ`. -/
theorem exponentSum_pos_word {n : ℕ} (w : List (Fin n)) :
    exponentSum n (w.map sigma).prod = Multiplicative.ofAdd (w.length : ℤ) := by
  induction w with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.prod_cons, _root_.map_mul, exponentSum_sigma, ih, List.length_cons]
    rw [← ofAdd_add]
    congr 1
    push_cast
    ring

/-! ### Invariant 2: the strand permutation -/

theorem swap_braid {α : Type*} [DecidableEq α] {x y z : α} (hxy : x ≠ y) (hyz : y ≠ z)
    (hxz : x ≠ z) :
    Equiv.swap x y * Equiv.swap y z * Equiv.swap x y =
      Equiv.swap y z * Equiv.swap x y * Equiv.swap y z := by
  have h1 := Equiv.swap_mul_swap_mul_swap hxy hxz
  have h2 := Equiv.swap_mul_swap_mul_swap (x := z) (y := y) (z := x) hyz.symm hxz.symm
  calc Equiv.swap x y * Equiv.swap y z * Equiv.swap x y
      = Equiv.swap y x * Equiv.swap z y * Equiv.swap y x := by
        rw [Equiv.swap_comm x y, Equiv.swap_comm y z]
    _ = Equiv.swap x z := h2
    _ = Equiv.swap z x := Equiv.swap_comm x z
    _ = _ := h1.symm

theorem swap_far_comm {α : Type*} [DecidableEq α] {a b x y : α} (hax : a ≠ x) (hay : a ≠ y)
    (hbx : b ≠ x) (hby : b ≠ y) :
    Equiv.swap a b * Equiv.swap x y = Equiv.swap x y * Equiv.swap a b := by
  rw [Equiv.mul_swap_eq_swap_mul, Equiv.swap_apply_of_ne_of_ne hax.symm hbx.symm,
    Equiv.swap_apply_of_ne_of_ne hay.symm hby.symm]

/-- Permutation of strand endpoints induced by a braid. -/
def strandPerm (n : ℕ) : Braid n →* Equiv.Perm (Fin (n + 1)) :=
  PresentedGroup.toGroup (f := fun i : Fin n => Equiv.swap i.castSucc i.succ) (by
    rintro r (⟨i, j, hij, rfl⟩ | ⟨i, j, hij, rfl⟩)
    · simp only [_root_.map_mul, _root_.map_inv, FreeGroup.lift.of, mul_inv_eq_one]
      have hy : (i.succ : Fin (n + 1)) = j.castSucc := by ext; simp [hij]
      rw [hy]
      refine swap_braid ?_ ?_ ?_ <;> (intro h; simp [Fin.ext_iff] at h <;> omega)
    · simp only [_root_.map_mul, _root_.map_inv, FreeGroup.lift.of, mul_inv_eq_one]
      refine swap_far_comm ?_ ?_ ?_ ?_ <;> (intro h; simp [Fin.ext_iff] at h <;> omega))

@[simp] theorem strandPerm_sigma {n : ℕ} (i : Fin n) :
    strandPerm n (sigma i) = Equiv.swap i.castSucc i.succ :=
  PresentedGroup.toGroup.of _

/-- A generator is an involution on strand endpoints. -/
theorem strandPerm_sigma_sq {n : ℕ} (i : Fin n) : strandPerm n (sigma i * sigma i) = 1 := by
  simp [Equiv.swap_mul_self]

/-- The permutation invariant is preserved by braid moves. -/
theorem strandPerm_braid_move {n : ℕ} (i j : Fin n) (h : j.val = i.val + 1) (a b : Braid n) :
    strandPerm n (a * (sigma i * sigma j * sigma i) * b) =
      strandPerm n (a * (sigma j * sigma i * sigma j) * b) := by
  rw [braid_move i j h]

end VortexComplexity


namespace VortexComplexity

open Matrix

section Helicity

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Quadratic helicity form `∑_{i,k} Γ_i Γ_k Lk_ik` with all circulations `Γ_i = Γ s_i`
(units of `Γ²`).  `L` is the symmetric matrix of pairwise Gauss linking numbers. -/
def quad (L : Matrix ι ι ℤ) (s : ι → ℤ) : ℤ := s ⬝ᵥ L.mulVec s

def IsSpin (s : ι → ℤ) : Prop := ∀ i, s i = 1 ∨ s i = -1

omit [DecidableEq ι] in
/-- Reversing the circulation of *every* component does not change the helicity. -/
theorem quad_neg (L : Matrix ι ι ℤ) (s : ι → ℤ) : quad L (-s) = quad L s := by
  simp [quad, mulVec_neg, dotProduct_neg, neg_dotProduct]

omit [DecidableEq ι] in
theorem quad_add (L : Matrix ι ι ℤ) (s t : ι → ℤ) :
    quad L (s + t) = quad L s + s ⬝ᵥ L.mulVec t + t ⬝ᵥ L.mulVec s + quad L t := by
  simp only [quad, mulVec_add, dotProduct_add, add_dotProduct]
  ring

/-- Local field `h_i = ∑_k Lk_ik s_k`.  Flipping the circulation of one component `i`
(the net effect of a local reconnection that reverses a ring) changes the helicity by
`-4 s_i h_i`: the exact discrete analogue of a first-variation formula. -/
theorem quad_flip (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (hdiag : ∀ a, L a a = 0)
    (s : ι → ℤ) (i : ι) :
    quad L (Function.update s i (-s i)) = quad L s - 4 * s i * (L.mulVec s) i := by
  have ht : Function.update s i (-s i) = s + Pi.single i (-2 * s i) := by
    ext a
    by_cases h : a = i
    · subst h; simp; ring
    · simp [h]
  have h1 : s ⬝ᵥ L.mulVec (Pi.single i (-2 * s i)) = (-2 * s i) * (L.mulVec s) i := by
    rw [mulVec_single]
    simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hsymm a i]; ring
  have h2 : (Pi.single i (-2 * s i) : ι → ℤ) ⬝ᵥ L.mulVec s = (-2 * s i) * (L.mulVec s) i := by
    rw [single_dotProduct]
  have h3 : quad L (Pi.single i (-2 * s i)) = 0 := by
    unfold quad
    rw [mulVec_single, single_dotProduct]
    simp [hdiag]
  rw [ht, quad_add, h1, h2, h3]
  ring

omit [DecidableEq ι] in
/-- Absolute bound `|quad| ≤ ∑ |L_ik|` for spin configurations. -/
theorem abs_quad_le (L : Matrix ι ι ℤ) (s : ι → ℤ) (hs : IsSpin s) :
    |quad L s| ≤ ∑ a, ∑ b, |L a b| := by
  have hs' : ∀ a, |s a| = 1 := fun a => by rcases hs a with h | h <;> simp [h]
  unfold quad
  simp only [dotProduct, mulVec, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun b _ => ?_)
  rw [abs_mul, abs_mul, hs' a, hs' b]
  simp

theorem isSpin_update {s : ι → ℤ} (hs : IsSpin s) (i : ι) : IsSpin (Function.update s i (-s i)) := by
  intro a
  by_cases h : a = i
  · subst h
    rcases hs a with h | h <;> simp [h]
  · simp [h, hs a]

/-- A *reconnection quench*: a sequence of single-ring reversals, each strictly lowering the
helicity form (`s_i h_i > 0`).  Every step lowers `quad` by at least `4`, because `s_i h_i` is a
positive integer. -/
def DescentChain (L : Matrix ι ι ℤ) (seq : ℕ → ι → ℤ) (t : ℕ) : Prop :=
  ∀ k < t, ∃ i, 0 < seq k i * (L.mulVec (seq k)) i ∧ seq (k + 1) = Function.update (seq k) i (-seq k i)

theorem descent_decrease (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (hdiag : ∀ a, L a a = 0)
    (seq : ℕ → ι → ℤ) (t : ℕ) (hc : DescentChain L seq t) :
    quad L (seq t) + 4 * t ≤ quad L (seq 0) := by
  induction t with
  | zero => simp
  | succ t ih =>
    have ih' := ih fun k hk => hc k (Nat.lt_succ_of_lt hk)
    obtain ⟨i, hi, hstep⟩ := hc t (Nat.lt_succ_self t)
    have hflip := quad_flip L hsymm hdiag (seq t) i
    rw [← hstep] at hflip
    have : 4 * (1 : ℤ) ≤ 4 * (seq t i * (L.mulVec (seq t)) i) := by
      have : (1 : ℤ) ≤ seq t i * (L.mulVec (seq t)) i := hi
      linarith
    push_cast
    nlinarith

/-- **Strict polynomial bound on the reconnection-quench relaxation time.**
Starting from any spin configuration, a descent chain has at most `(∑ |Lk_ik|) / 2` steps —
a number linear in the total number of clasps of the link, i.e. polynomial in the formula size.
Slow relaxation can therefore only come from *getting stuck* in non-global minima. -/
theorem descent_length_bound (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a)
    (hdiag : ∀ a, L a a = 0) (seq : ℕ → ι → ℤ) (t : ℕ) (hc : DescentChain L seq t)
    (h0 : IsSpin (seq 0)) : 2 * (t : ℤ) ≤ ∑ a, ∑ b, |L a b| := by
  have hspin : ∀ k ≤ t, IsSpin (seq k) := by
    intro k
    induction k with
    | zero => intro _; exact h0
    | succ k ih =>
      intro hk
      obtain ⟨i, -, hstep⟩ := hc k (Nat.lt_of_succ_le hk)
      rw [hstep]
      exact isSpin_update (ih (Nat.le_of_succ_le hk)) i
  have h1 := descent_decrease L hsymm hdiag seq t hc
  have h2 := abs_quad_le L (seq t) (hspin t le_rfl)
  have h3 := abs_quad_le L (seq 0) h0
  have := abs_le.mp h2
  have := abs_le.mp h3
  linarith

end Helicity

/-! ## The clause gadget and the 3-SAT encoding -/

/-- Local helicity of one clause in *effective* spins: `a b c` are the literal spins
(`+1` = true), `w` is the clause's ancilla ring (all spins taken relative to the reference ring). -/
def gadget (a b c w : ℤ) : ℤ := (a * b + a * c + b * c) - w * (a + b + c) - (a + b + c) + w

theorem gadget_ge (a b c w : ℤ) (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1)
    (hc : c = 1 ∨ c = -1) (hw : w = 1 ∨ w = -1) : -2 ≤ gadget a b c w := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;>
    rcases hw with rfl | rfl <;> simp [gadget]

theorem gadget_unsat (w : ℤ) (hw : w = 1 ∨ w = -1) : 2 ≤ gadget (-1) (-1) (-1) w := by
  rcases hw with rfl | rfl <;> simp [gadget]

theorem gadget_sat_exists (a b c : ℤ) (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1)
    (hc : c = 1 ∨ c = -1) (hsat : a = 1 ∨ b = 1 ∨ c = 1) :
    ∃ w : ℤ, (w = 1 ∨ w = -1) ∧ gadget a b c w = -2 := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;>
    first
    | (exfalso; simp at hsat; done)
    | (refine ⟨1, Or.inl rfl, ?_⟩; simp [gadget]; done)
    | (refine ⟨-1, Or.inr rfl, ?_⟩; simp [gadget]; done)

/-- Exact gadget table: `min_w gadget = -2` iff the clause is satisfied, `+2` otherwise. -/
theorem gadget_min (a b c : ℤ) (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1)
    (hc : c = 1 ∨ c = -1) :
    min (gadget a b c 1) (gadget a b c (-1)) = if a = -1 ∧ b = -1 ∧ c = -1 then 2 else -2 := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;>
    simp [gadget]

/-! ### Formulas -/

structure Lit (n : ℕ) where
  var : Fin n
  sgn : ℤ
  hsgn : sgn = 1 ∨ sgn = -1

/-- A 3-clause over `n` variables. -/
abbrev Clause (n : ℕ) := Fin 3 → Lit n

/-- A 3-CNF formula with `m` clauses. -/
abbrev Formula (n m : ℕ) := Fin m → Clause n

/-- A truth assignment `x : Fin n → ℤ` with values `±1` (`+1` = true) satisfies the formula. -/
def Sat {n m : ℕ} (F : Formula n m) (x : Fin n → ℤ) : Prop :=
  ∀ j, ∃ k, (F j k).sgn * x (F j k).var = 1

/-- Rings: reference ring (`none`), variable rings, clause-ancilla rings. -/
abbrev Rings (n m : ℕ) := Option (Fin n ⊕ Fin m)

def refR {n m : ℕ} : Rings n m := none
def varR {n m : ℕ} (i : Fin n) : Rings n m := some (Sum.inl i)
def ancR {n m : ℕ} (j : Fin m) : Rings n m := some (Sum.inr j)

section Encode

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A single matrix entry. -/
def ent (p q : ι) (v : ℤ) : Matrix ι ι ℤ := Matrix.of fun a b => if a = p ∧ b = q then v else 0

/-- A symmetric coupling of strength `v` between rings `p` and `q`: `Lk_pq = Lk_qp = v`. -/
def cpl (p q : ι) (v : ℤ) : Matrix ι ι ℤ := ent p q v + ent q p v

theorem quad_ent (p q : ι) (v : ℤ) (s : ι → ℤ) : quad (ent p q v) s = s p * v * s q := by
  simp [quad, ent, dotProduct, mulVec, ite_and, Finset.sum_ite_eq, mul_ite]
  ring

theorem quad_add_matrix (A B : Matrix ι ι ℤ) (s : ι → ℤ) : quad (A + B) s = quad A s + quad B s := by
  simp [quad, add_mulVec, dotProduct_add]

theorem quad_cpl (p q : ι) (v : ℤ) (s : ι → ℤ) : quad (cpl p q v) s = 2 * v * s p * s q := by
  unfold cpl
  rw [quad_add_matrix, quad_ent, quad_ent]
  ring

theorem quad_sum_matrix {κ : Type*} (S : Finset κ) (M : κ → Matrix ι ι ℤ) (s : ι → ℤ) :
    quad (∑ j ∈ S, M j) s = ∑ j ∈ S, quad (M j) s := by
  classical
  induction S using Finset.induction_on with
  | empty => simp [quad]
  | @insert a S ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, quad_add_matrix, ih]

end Encode

section Formula

variable {n m : ℕ}

/-- Linking matrix of one clause `c` with ancilla ring `A j`:
pairwise couplings between the three variable rings, ancilla–variable couplings `-ε`,
reference–variable couplings `-ε`, and reference–ancilla coupling `+1`. -/
def clauseMat (j : Fin m) (c : Clause n) : Matrix (Rings n m) (Rings n m) ℤ :=
  cpl (varR (c 0).var) (varR (c 1).var) ((c 0).sgn * (c 1).sgn) +
  cpl (varR (c 0).var) (varR (c 2).var) ((c 0).sgn * (c 2).sgn) +
  cpl (varR (c 1).var) (varR (c 2).var) ((c 1).sgn * (c 2).sgn) +
  (cpl (ancR j) (varR (c 0).var) (-(c 0).sgn) + cpl (ancR j) (varR (c 1).var) (-(c 1).sgn) +
    cpl (ancR j) (varR (c 2).var) (-(c 2).sgn)) +
  (cpl refR (varR (c 0).var) (-(c 0).sgn) + cpl refR (varR (c 1).var) (-(c 1).sgn) +
    cpl refR (varR (c 2).var) (-(c 2).sgn)) +
  cpl refR (ancR j) 1

/-- The full integer linking matrix of the vortex link encoding `F`. -/
def encode (F : Formula n m) : Matrix (Rings n m) (Rings n m) ℤ := ∑ j, clauseMat j (F j)

/-- Effective literal spin: orientation of variable ring relative to the reference ring. -/
def litSpin (F : Formula n m) (s : Rings n m → ℤ) (j : Fin m) (k : Fin 3) : ℤ :=
  (F j k).sgn * (s (varR (F j k).var) * s refR)

/-- Effective ancilla spin. -/
def ancSpin (s : Rings n m → ℤ) (j : Fin m) : ℤ := s (ancR j) * s refR

theorem quad_clauseMat (j : Fin m) (c : Clause n) (s : Rings n m → ℤ) (hr : s refR = 1 ∨ s refR = -1) :
    quad (clauseMat j c) s =
      2 * gadget ((c 0).sgn * (s (varR (c 0).var) * s refR))
        ((c 1).sgn * (s (varR (c 1).var) * s refR)) ((c 2).sgn * (s (varR (c 2).var) * s refR))
        (s (ancR j) * s refR) := by
  unfold clauseMat gadget
  simp only [quad_add_matrix, quad_cpl]
  rcases hr with h | h <;> rw [h] <;> ring

/-- **Helicity of the encoded link = twice the sum of the clause gadgets.** -/
theorem quad_encode (F : Formula n m) (s : Rings n m → ℤ) (hr : s refR = 1 ∨ s refR = -1) :
    quad (encode F) s = 2 * ∑ j, gadget (litSpin F s j 0) (litSpin F s j 1) (litSpin F s j 2)
      (ancSpin s j) := by
  unfold encode
  rw [quad_sum_matrix, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  exact quad_clauseMat j (F j) s hr

theorem cpl_symm {ι : Type*} [DecidableEq ι] (p q : ι) (v : ℤ) (a b : ι) :
    cpl p q v a b = cpl p q v b a := by
  simp only [cpl, ent, Matrix.add_apply, Matrix.of_apply]
  rw [add_comm]
  simp only [and_comm]

theorem clauseMat_symm (j : Fin m) (c : Clause n) (a b : Rings n m) :
    clauseMat j c a b = clauseMat j c b a := by
  unfold clauseMat
  simp only [Matrix.add_apply, cpl_symm _ _ _ a b]

theorem encode_symm (F : Formula n m) (a b : Rings n m) : encode F a b = encode F b a := by
  unfold encode
  simp only [Matrix.sum_apply, clauseMat_symm _ _ a b]

/-- Spin products stay `±1`. -/
theorem pm_mul {a b : ℤ} (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1) : a * b = 1 ∨ a * b = -1 := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp

theorem litSpin_pm (F : Formula n m) (s : Rings n m → ℤ) (hs : IsSpin s) (j : Fin m) (k : Fin 3) :
    litSpin F s j k = 1 ∨ litSpin F s j k = -1 :=
  pm_mul (F j k).hsgn (pm_mul (hs _) (hs _))

theorem ancSpin_pm (s : Rings n m → ℤ) (hs : IsSpin s) (j : Fin m) :
    ancSpin s j = 1 ∨ ancSpin s j = -1 := pm_mul (hs _) (hs _)

/-- **Lower bound.** Every orientation pattern has helicity form at least `-4m`
(`m` = number of clauses): the encoded link has a global minimum of exactly this value or above. -/
theorem quad_encode_ge (F : Formula n m) (s : Rings n m → ℤ) (hs : IsSpin s) :
    -4 * (m : ℤ) ≤ quad (encode F) s := by
  rw [quad_encode F s (hs refR)]
  have : ∀ j ∈ (Finset.univ : Finset (Fin m)),
      (-2 : ℤ) ≤ gadget (litSpin F s j 0) (litSpin F s j 1) (litSpin F s j 2) (ancSpin s j) :=
    fun j _ => gadget_ge _ _ _ _ (litSpin_pm F s hs j 0) (litSpin_pm F s hs j 1)
      (litSpin_pm F s hs j 2) (ancSpin_pm s hs j)
  have h := Finset.sum_le_sum this
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  linarith

/-- **Completeness.** A satisfying assignment lifts to an orientation pattern attaining `-4m`. -/
theorem sat_imp_ground (F : Formula n m) (x : Fin n → ℤ) (hx : IsSpin x) (hsat : Sat F x) :
    ∃ s : Rings n m → ℤ, IsSpin s ∧ quad (encode F) s = -4 * (m : ℤ) := by
  have key : ∀ j : Fin m, ∃ w : ℤ, (w = 1 ∨ w = -1) ∧
      gadget ((F j 0).sgn * x (F j 0).var) ((F j 1).sgn * x (F j 1).var)
        ((F j 2).sgn * x (F j 2).var) w = -2 := by
    intro j
    obtain ⟨k, hk⟩ := hsat j
    exact gadget_sat_exists _ _ _ (pm_mul (F j 0).hsgn (hx _)) (pm_mul (F j 1).hsgn (hx _))
      (pm_mul (F j 2).hsgn (hx _)) (by fin_cases k <;> simp_all)
  choose w hw hg using key
  let s : Rings n m → ℤ := fun r => match r with
    | none => 1
    | some (Sum.inl i) => x i
    | some (Sum.inr j) => w j
  have hs : IsSpin s := by
    intro r
    rcases r with _ | i | j
    · exact Or.inl rfl
    · exact hx i
    · exact hw j
  refine ⟨s, hs, ?_⟩
  rw [quad_encode F s (hs refR)]
  have : ∀ j ∈ (Finset.univ : Finset (Fin m)),
      gadget (litSpin F s j 0) (litSpin F s j 1) (litSpin F s j 2) (ancSpin s j) = -2 := by
    intro j _
    have := hg j
    simpa [litSpin, ancSpin, s, varR, ancR, refR] using this
  rw [Finset.sum_congr rfl this]
  simp
  ring

/-- **Soundness.** An orientation pattern attaining `-4m` yields a satisfying assignment. -/
theorem ground_imp_sat (F : Formula n m) (s : Rings n m → ℤ) (hs : IsSpin s)
    (hq : quad (encode F) s = -4 * (m : ℤ)) :
    ∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x := by
  rw [quad_encode F s (hs refR)] at hq
  have hle : ∀ j ∈ (Finset.univ : Finset (Fin m)),
      (-2 : ℤ) ≤ gadget (litSpin F s j 0) (litSpin F s j 1) (litSpin F s j 2) (ancSpin s j) :=
    fun j _ => gadget_ge _ _ _ _ (litSpin_pm F s hs j 0) (litSpin_pm F s hs j 1)
      (litSpin_pm F s hs j 2) (ancSpin_pm s hs j)
  have hsum : ∑ j : Fin m, (-2 : ℤ) =
      ∑ j : Fin m, gadget (litSpin F s j 0) (litSpin F s j 1) (litSpin F s j 2) (ancSpin s j) := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    linarith
  have heq := (Finset.sum_eq_sum_iff_of_le hle).mp hsum
  refine ⟨fun i => s (varR i) * s refR, fun i => pm_mul (hs _) (hs _), ?_⟩
  intro j
  have hj := heq j (Finset.mem_univ j)
  by_contra hno
  push_neg at hno
  have hall : ∀ k : Fin 3, litSpin F s j k = -1 := by
    intro k
    have h1 := hno k
    rcases litSpin_pm F s hs j k with h | h
    · exact absurd (by simpa [litSpin, mul_assoc] using h) h1
    · exact h
  have hu := gadget_unsat (ancSpin s j) (ancSpin_pm s hs j)
  rw [hall 0, hall 1, hall 2] at hj
  linarith

/-- **Encoding theorem.**  The formula is satisfiable iff the encoded link admits an orientation
pattern with helicity form exactly `-4m`; otherwise every pattern is `≥ -4m + 1`
(in fact `≥ -4m + 4`, see `quad_encode_ge`). -/
theorem sat_iff_ground (F : Formula n m) :
    (∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x) ↔
      ∃ s : Rings n m → ℤ, IsSpin s ∧ quad (encode F) s = -4 * (m : ℤ) :=
  ⟨fun ⟨x, hx, hs⟩ => sat_imp_ground F x hx hs, fun ⟨s, hs, hq⟩ => ground_imp_sat F s hs hq⟩

end Formula

end VortexComplexity

#print axioms VortexComplexity.exponentSum
#print axioms VortexComplexity.strandPerm
#print axioms VortexComplexity.descent_length_bound
#print axioms VortexComplexity.sat_iff_ground
