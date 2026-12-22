import Proofs.VortexReconnection

/-!
# Chain reconnection: the helicity change is a boundary term

Companion to `experiments/chain_reconnection.py`.  A *chain* is a path of rings
`v_0 — C_1 — v_1 — … — C_k — v_k`: pieces `P_0, …, P_k` (a variable ring with the ancilla rings
that are flipped together with it) that are reversed simultaneously.  We prove (no `sorry`):

* `deltaQ_eq_neg_cut`: `ΔQ(S) = −4 · cut(S)`, with `cut(S) = ∑_{a∈S, b∉S} s_a L_ab s_b` — only the
  couplings *crossing the boundary of the flipped set* matter, all internal couplings cancel;
* `deltaQ_union_cross`: for disjoint `S, T`: `ΔQ(S ∪ T) = ΔQ(S) + ΔQ(T) + 8 ∑_{a∈S,b∈T} s_a L_ab s_b`
  (generalises `delta_union_of_decoupled`, the case of no cross couplings);
* `chain_deltaQ`: `ΔQ(⋃ P_j) = −4 ∑_j bnd_j`, with the per-piece boundary term `bnd_j`;
* **`chain_telescoping`**: if every intermediate piece is *neutral* (`bnd_j = 0`, `0<j<k`) then
  `ΔQ = −4 (bnd_0 + bnd_k)` — only the two ends of the chain contribute;
* `chain_improves`, `chain_escape`: an end-term condition `bnd_0 + bnd_k > 0` makes the reconnected
  configuration a spin configuration with `Q` lower by at least `4`;
* `deltaQ_sum`, `gadget_chain_telescoping`, `encode_deltaQ`: the same statement at the level of
  clause gadgets `L = ∑_c M_c`: a gadget whose energy is unchanged (`ΔQ_{M_c}(S) = 0`), in
  particular one entirely inside `S` or entirely outside `S`, drops out, and `ΔQ(S)` is the sum
  over the remaining (boundary) gadgets.
-/

set_option linter.unusedSectionVars false

namespace VortexComplexity

open Matrix

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Boundary form: couplings between the flipped set `S` and its complement. -/
def cutQ (L : Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) : ℤ :=
  ∑ a ∈ S, ∑ b ∈ Sᶜ, s a * L a b * s b

/-- **`ΔQ` is `−4` times the boundary form**: internal couplings of the flipped set cancel. -/
theorem deltaQ_eq_neg_cut (L : Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) :
    deltaQ L S s = -4 * cutQ L S s := by
  unfold deltaQ cutQ
  rw [quad_maskS]
  have key : ∀ i, s i * (L.mulVec s) i
      = ∑ b ∈ S, s i * L i b * s b + ∑ b ∈ Sᶜ, s i * L i b * s b := by
    intro i
    simp only [mulVec, dotProduct, Finset.mul_sum]
    rw [← Finset.sum_add_sum_compl S]
    congr 1 <;> exact Finset.sum_congr rfl fun b _ => by ring
  simp only [key, Finset.sum_add_distrib]
  ring

theorem cutQ_sum {γ : Type*} (T : Finset γ) (M : γ → Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) :
    cutQ (∑ c ∈ T, M c) S s = ∑ c ∈ T, cutQ (M c) S s := by
  unfold cutQ
  have h : ∀ a b, s a * (∑ c ∈ T, M c) a b * s b = ∑ c ∈ T, s a * M c a b * s b := by
    intro a b
    rw [Matrix.sum_apply, Finset.mul_sum, Finset.sum_mul]
  simp only [h]
  exact (Finset.sum_congr rfl fun a _ => Finset.sum_comm).trans Finset.sum_comm

/-- `ΔQ` is additive over a decomposition `L = ∑_c M_c` (e.g. into clause gadgets). -/
theorem deltaQ_sum {γ : Type*} (T : Finset γ) (M : γ → Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) :
    deltaQ (∑ c ∈ T, M c) S s = ∑ c ∈ T, deltaQ (M c) S s := by
  simp only [deltaQ_eq_neg_cut, cutQ_sum, Finset.mul_sum]

/-- A matrix supported on the ring set `P`. -/
def SuppIn (M : Matrix ι ι ℤ) (P : Finset ι) : Prop := ∀ a b, M a b ≠ 0 → a ∈ P ∧ b ∈ P

/-- A gadget lying entirely inside the flipped set keeps its internal energy. -/
theorem deltaQ_zero_of_inside {M : Matrix ι ι ℤ} {P S : Finset ι} (hM : SuppIn M P) (hPS : P ⊆ S)
    (s : ι → ℤ) : deltaQ M S s = 0 := by
  rw [deltaQ_eq_neg_cut]
  have : cutQ M S s = 0 := by
    refine Finset.sum_eq_zero fun a _ => Finset.sum_eq_zero fun b hb => ?_
    by_cases h : M a b = 0
    · simp [h]
    · exact absurd (hPS (hM a b h).2) (Finset.mem_compl.mp hb)
  rw [this]; simp

/-- A gadget that does not meet the flipped set is untouched. -/
theorem deltaQ_zero_of_disjoint {M : Matrix ι ι ℤ} {P S : Finset ι} (hM : SuppIn M P)
    (hPS : Disjoint P S) (s : ι → ℤ) : deltaQ M S s = 0 := by
  rw [deltaQ_eq_neg_cut]
  have : cutQ M S s = 0 := by
    refine Finset.sum_eq_zero fun a ha => Finset.sum_eq_zero fun b _ => ?_
    by_cases h : M a b = 0
    · simp [h]
    · exact absurd ha (Finset.disjoint_left.mp hPS (hM a b h).1)
  rw [this]; simp

/-- **Gadget-level telescoping.**  If the gadgets of the chain interior `J` keep their energy
(`ΔQ_{M_c}(S) = 0`), the total change is the sum over all other gadgets. -/
theorem gadget_chain_telescoping {γ : Type*} [DecidableEq γ] (T J : Finset γ) (hJ : J ⊆ T)
    (M : γ → Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) (hpres : ∀ c ∈ J, deltaQ (M c) S s = 0) :
    deltaQ (∑ c ∈ T, M c) S s = ∑ c ∈ T \ J, deltaQ (M c) S s := by
  rw [deltaQ_sum, ← Finset.sum_sdiff hJ]
  rw [Finset.sum_eq_zero hpres, add_zero]

/-- The encoding matrix is the sum of its clause gadgets; so is `ΔQ`. -/
theorem encode_deltaQ {n m : ℕ} (F : Formula n m) (S : Finset (Rings n m)) (s : Rings n m → ℤ) :
    deltaQ (encode F) S s = ∑ j, deltaQ (clauseMat j (F j)) S s := by
  unfold encode
  exact deltaQ_sum Finset.univ _ S s

/-- Cross terms of a union of two disjoint clusters. -/
theorem deltaQ_union_cross (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) {S T : Finset ι}
    (hdisj : Disjoint S T) (s : ι → ℤ) :
    deltaQ L (S ∪ T) s =
      deltaQ L S s + deltaQ L T s + 8 * ∑ a ∈ S, ∑ b ∈ T, s a * L a b * s b := by
  have hc : (S ∪ T)ᶜ = Sᶜ \ T := by
    ext x; simp [Finset.mem_sdiff]
  have hTS : T ⊆ Sᶜ := fun x hx => Finset.mem_compl.mpr (Finset.disjoint_right.mp hdisj hx)
  have hS' : S ⊆ Tᶜ := fun x hx => Finset.mem_compl.mpr (Finset.disjoint_left.mp hdisj hx)
  have hcT : (S ∪ T)ᶜ = Tᶜ \ S := by
    ext x; simp [Finset.mem_sdiff]; tauto
  have eS : ∀ a, ∑ b ∈ (S ∪ T)ᶜ, s a * L a b * s b
      = ∑ b ∈ Sᶜ, s a * L a b * s b - ∑ b ∈ T, s a * L a b * s b := by
    intro a
    rw [hc, Finset.sum_sdiff_eq_sub hTS]
  have eT : ∀ a, ∑ b ∈ (S ∪ T)ᶜ, s a * L a b * s b
      = ∑ b ∈ Tᶜ, s a * L a b * s b - ∑ b ∈ S, s a * L a b * s b := by
    intro a
    rw [hcT, Finset.sum_sdiff_eq_sub hS']
  have hsw : ∑ a ∈ T, ∑ b ∈ S, s a * L a b * s b = ∑ a ∈ S, ∑ b ∈ T, s a * L a b * s b := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    rw [hsymm a b]; ring
  simp only [deltaQ_eq_neg_cut, cutQ]
  rw [Finset.sum_union hdisj, Finset.sum_congr rfl fun a _ => eS a,
    Finset.sum_congr rfl fun a _ => eT a, Finset.sum_sub_distrib, Finset.sum_sub_distrib, hsw]
  ring

/-! ### Chains of pieces -/

/-- Boundary term of the `j`-th piece of a chain `P`, flipped together with all pieces in `J`. -/
def bnd {κ : Type*} [DecidableEq κ] (L : Matrix ι ι ℤ) (P : κ → Finset ι) (J : Finset κ)
    (s : ι → ℤ) (j : κ) : ℤ :=
  ∑ a ∈ P j, ∑ b ∈ (J.biUnion P)ᶜ, s a * L a b * s b

/-- `ΔQ` of the simultaneous reconnection of all pieces of a chain is `−4 ∑_j bnd_j`. -/
theorem chain_deltaQ {κ : Type*} [DecidableEq κ] (L : Matrix ι ι ℤ) (J : Finset κ) (P : κ → Finset ι)
    (hdisj : (J : Set κ).PairwiseDisjoint P) (s : ι → ℤ) :
    deltaQ L (J.biUnion P) s = -4 * ∑ j ∈ J, bnd L P J s j := by
  rw [deltaQ_eq_neg_cut]
  unfold cutQ bnd
  rw [Finset.sum_biUnion hdisj]

/-- **Telescoping along a chain.**  Pieces `P_0, …, P_k` (`k ≥ 1`); if every intermediate piece is
neutral (`bnd_j = 0` for `0 < j < k`, e.g. the intermediate gadgets keep their energy under the
coordinated flip), the total change is determined by the two ends only. -/
theorem chain_telescoping (L : Matrix ι ι ℤ) (P : ℕ → Finset ι) (k : ℕ)
    (hk : 0 < k) (hdisj : ((Finset.range (k + 1) : Finset ℕ) : Set ℕ).PairwiseDisjoint P)
    (s : ι → ℤ) (hmid : ∀ j, 0 < j → j < k → bnd L P (Finset.range (k + 1)) s j = 0) :
    deltaQ L ((Finset.range (k + 1)).biUnion P) s =
      -4 * (bnd L P (Finset.range (k + 1)) s 0 + bnd L P (Finset.range (k + 1)) s k) := by
  rw [chain_deltaQ L _ P hdisj]
  congr 1
  refine Finset.sum_eq_add 0 k (by omega) ?_ ?_ ?_
  · intro c hc hne
    have hlt := Finset.mem_range.mp hc
    exact hmid c (Nat.pos_of_ne_zero hne.1) (lt_of_le_of_ne (by omega) hne.2)
  · intro h; exact absurd (Finset.mem_range.mpr (by omega)) h
  · intro h; exact absurd (Finset.mem_range.mpr (by omega)) h

/-- A positive end term makes the chain reconnection strictly improving, by at least `4`. -/
theorem chain_improves (L : Matrix ι ι ℤ) (P : ℕ → Finset ι) (k : ℕ)
    (hk : 0 < k) (hdisj : ((Finset.range (k + 1) : Finset ℕ) : Set ℕ).PairwiseDisjoint P)
    (s : ι → ℤ) (hmid : ∀ j, 0 < j → j < k → bnd L P (Finset.range (k + 1)) s j = 0)
    (hend : 0 < bnd L P (Finset.range (k + 1)) s 0 + bnd L P (Finset.range (k + 1)) s k) :
    deltaQ L ((Finset.range (k + 1)).biUnion P) s ≤ -4 := by
  rw [chain_telescoping L P k hk hdisj s hmid]
  omega

/-- Escape from a 1-optimum along a chain (uses `quad_reconnect`). -/
theorem chain_escape (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a)
    (P : ℕ → Finset ι) (k : ℕ) (hk : 0 < k)
    (hdisj : ((Finset.range (k + 1) : Finset ℕ) : Set ℕ).PairwiseDisjoint P) {s : ι → ℤ}
    (hs : IsSpin s) (hmid : ∀ j, 0 < j → j < k → bnd L P (Finset.range (k + 1)) s j = 0)
    (hend : 0 < bnd L P (Finset.range (k + 1)) s 0 + bnd L P (Finset.range (k + 1)) s k) :
    IsSpin (reconnect ((Finset.range (k + 1)).biUnion P) s) ∧
      quad L (reconnect ((Finset.range (k + 1)).biUnion P) s) + 4 ≤ quad L s := by
  refine ⟨isSpin_reconnect hs _, ?_⟩
  have h1 := chain_improves L P k hk hdisj s hmid hend
  have h2 := quad_reconnect L hsymm ((Finset.range (k + 1)).biUnion P) s
  linarith

#print axioms deltaQ_eq_neg_cut
#print axioms chain_telescoping
#print axioms deltaQ_union_cross
#print axioms gadget_chain_telescoping

end VortexComplexity
