import Proofs.VortexComplexity

/-!
# Cluster reconnection of vortex rings: exact helicity change and escape conditions

Companion to `VORTEX_RECONNECTION.md`.  Reconnecting a cluster `S` of rings reverses the
circulation of every ring in `S`.  With `L` the (symmetric, zero-diagonal) integer linking matrix
and `quad L s = ∑ Γ_i Γ_k Lk_ik / Γ²`, we prove (no `sorry`):

* `quad_reconnect`: `Q(R_S s) = Q(s) + 4 [ Q(s|_S) − ∑_{i∈S} s_i h_i ]`, `h = L s`;
* `delta_pair`: the two-ring special case;
* `improving_cluster_card_ge_two`, `escape_one_opt`: at a *1-optimum* (no single ring can be
  reversed with a decrease) an improving reconnection must involve at least two rings and an
  internally frustrated cluster `Q(s|_S) < ∑_{i∈S} s_i h_i ≤ 0`; conversely that inequality
  guarantees a strict decrease and hence an escape from the 1-optimum;
* `delta_union_of_decoupled`: reconnections of decoupled clusters are additive (synchronous
  reconnection);
* `cluster_descent_length_bound`: any chain of *improving* cluster reconnections has length at
  most `(∑ |L_ab|)/2`, exactly as for single flips.
-/

set_option linter.unusedSectionVars false

namespace VortexComplexity

open Matrix

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Reconnection of the cluster `S`: reverse the circulation of every ring in `S`. -/
def reconnect (S : Finset ι) (s : ι → ℤ) : ι → ℤ := fun i => if i ∈ S then -s i else s i

/-- The restriction `s|_S` (zero outside `S`). -/
def maskS (S : Finset ι) (s : ι → ℤ) : ι → ℤ := fun i => if i ∈ S then s i else 0

/-- Exact helicity change of the reconnection `R_S` (see `quad_reconnect`). -/
def deltaQ (L : Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) : ℤ :=
  4 * (quad L (maskS S s) - ∑ i ∈ S, s i * (L.mulVec s) i)

/-- A 1-optimum: reversing any single ring does not lower the helicity form. -/
def OneOpt (L : Matrix ι ι ℤ) (s : ι → ℤ) : Prop := IsSpin s ∧ ∀ i, s i * (L.mulVec s) i ≤ 0

theorem reconnect_eq (S : Finset ι) (s : ι → ℤ) : reconnect S s = s + (-2 : ℤ) • maskS S s := by
  ext i
  by_cases h : i ∈ S <;> simp [reconnect, maskS, h] <;> ring

theorem reconnect_reconnect (S : Finset ι) (s : ι → ℤ) : reconnect S (reconnect S s) = s := by
  ext i
  by_cases h : i ∈ S <;> simp [reconnect, h]

theorem reconnect_empty (s : ι → ℤ) : reconnect ∅ s = s := by
  ext i; simp [reconnect]

theorem reconnect_singleton (s : ι → ℤ) (i : ι) :
    reconnect {i} s = Function.update s i (-s i) := by
  ext a
  by_cases h : a = i
  · subst h; simp [reconnect]
  · simp [reconnect, h]

theorem isSpin_reconnect {s : ι → ℤ} (hs : IsSpin s) (S : Finset ι) : IsSpin (reconnect S s) := by
  intro i
  by_cases h : i ∈ S
  · rcases hs i with h' | h' <;> simp [reconnect, h, h']
  · simpa [reconnect, h] using hs i

theorem dot_mulVec_comm (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (v w : ι → ℤ) :
    v ⬝ᵥ L.mulVec w = w ⬝ᵥ L.mulVec v := by
  simp only [dotProduct, mulVec, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  rw [hsymm a b]; ring

theorem maskS_dot (S : Finset ι) (s u : ι → ℤ) : maskS S s ⬝ᵥ u = ∑ i ∈ S, s i * u i := by
  simp [dotProduct, maskS, ite_mul, Finset.sum_ite_mem]

/-- **Exact change of the helicity form under cluster reconnection.** -/
theorem quad_reconnect (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (S : Finset ι)
    (s : ι → ℤ) : quad L (reconnect S s) = quad L s + deltaQ L S s := by
  rw [reconnect_eq, quad_add]
  have h1 : s ⬝ᵥ L.mulVec ((-2 : ℤ) • maskS S s) = -2 * (maskS S s ⬝ᵥ L.mulVec s) := by
    rw [mulVec_smul, dotProduct_smul, dot_mulVec_comm L hsymm s (maskS S s)]
    simp
  have h2 : ((-2 : ℤ) • maskS S s) ⬝ᵥ L.mulVec s = -2 * (maskS S s ⬝ᵥ L.mulVec s) := by
    rw [smul_dotProduct]; simp
  have h3 : quad L ((-2 : ℤ) • maskS S s) = 4 * quad L (maskS S s) := by
    unfold quad
    rw [mulVec_smul, dotProduct_smul, smul_dotProduct]
    simp; ring
  rw [h1, h2, h3, maskS_dot, deltaQ]
  ring

/-- `ΔQ` is a multiple of `4`, so every strict decrease is a decrease by at least `4`. -/
theorem deltaQ_lt_iff (L : Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) :
    deltaQ L S s < 0 ↔ quad L (maskS S s) < ∑ i ∈ S, s i * (L.mulVec s) i := by
  unfold deltaQ
  constructor <;> intro h <;> omega

theorem deltaQ_le_neg_four (L : Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) (h : deltaQ L S s < 0) :
    deltaQ L S s ≤ -4 := by
  unfold deltaQ at *
  omega

/-- `quad` of the restriction to a set is the double sum over the set. -/
theorem quad_maskS (L : Matrix ι ι ℤ) (S : Finset ι) (s : ι → ℤ) :
    quad L (maskS S s) = ∑ a ∈ S, ∑ b ∈ S, s a * L a b * s b := by
  unfold quad
  simp only [dotProduct, mulVec, maskS]
  simp [ite_mul, mul_ite, Finset.sum_ite_mem, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  ring

/-- Single ring: `ΔQ = −4 s_i h_i` (zero diagonal), the `quad_flip` formula. -/
theorem deltaQ_singleton (L : Matrix ι ι ℤ) (hdiag : ∀ a, L a a = 0) (s : ι → ℤ) (i : ι) :
    deltaQ L {i} s = -4 * (s i * (L.mulVec s) i) := by
  unfold deltaQ
  rw [quad_maskS]
  simp [hdiag]

/-- Two rings: `ΔQ = −4 (e_i + e_k) + 8 L_ik s_i s_k`. -/
theorem delta_pair (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (hdiag : ∀ a, L a a = 0)
    (s : ι → ℤ) {i k : ι} (hik : i ≠ k) :
    deltaQ L {i, k} s =
      -4 * (s i * (L.mulVec s) i + s k * (L.mulVec s) k) + 8 * (L i k * s i * s k) := by
  unfold deltaQ
  rw [quad_maskS, Finset.sum_pair hik, Finset.sum_pair hik, Finset.sum_pair hik,
    Finset.sum_pair hik, hdiag, hdiag, hsymm k i]
  ring

/-- At a 1-optimum, a single ring never improves. -/
theorem singleton_not_improving (L : Matrix ι ι ℤ) (hdiag : ∀ a, L a a = 0) {s : ι → ℤ}
    (h : OneOpt L s) (i : ι) : 0 ≤ deltaQ L {i} s := by
  rw [deltaQ_singleton L hdiag]
  have := h.2 i
  linarith

/-- **Reconnection must be nonlocal.** At a 1-optimum an improving cluster has at least two
rings. -/
theorem improving_cluster_card_ge_two (L : Matrix ι ι ℤ) (hdiag : ∀ a, L a a = 0) {s : ι → ℤ}
    (h : OneOpt L s) {S : Finset ι} (hS : deltaQ L S s < 0) : 2 ≤ S.card := by
  by_contra hlt
  push_neg at hlt
  have hc : S.card = 0 ∨ S.card = 1 := by omega
  rcases hc with hc | hc
  · rw [Finset.card_eq_zero] at hc
    subst hc
    have h0 : maskS (∅ : Finset ι) s = 0 := by ext i; simp [maskS]
    simp [deltaQ, quad, h0] at hS
  · obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp hc
    exact absurd hS (not_lt.mpr (singleton_not_improving L hdiag h i))

/-- **Escape condition.** At a 1-optimum, an improving reconnection requires an internally
frustrated cluster, `Q(s|_S) < ∑_{i∈S} s_i h_i ≤ 0`; conversely, this inequality makes the
reconnected configuration a spin configuration with strictly lower (by ≥ 4) helicity form, so
the 1-optimum is left. -/
theorem escape_one_opt (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) {s : ι → ℤ}
    (h : OneOpt L s) (S : Finset ι) :
    (quad L (maskS S s) < ∑ i ∈ S, s i * (L.mulVec s) i →
        IsSpin (reconnect S s) ∧ quad L (reconnect S s) + 4 ≤ quad L s) ∧
      (quad L (reconnect S s) < quad L s → quad L (maskS S s) < 0) := by
  have hsum : ∑ i ∈ S, s i * (L.mulVec s) i ≤ 0 :=
    Finset.sum_nonpos fun i _ => h.2 i
  refine ⟨fun hlt => ⟨isSpin_reconnect h.1 S, ?_⟩, fun hlt => ?_⟩
  · have := deltaQ_le_neg_four L S s ((deltaQ_lt_iff L S s).mpr hlt)
    have := quad_reconnect L hsymm S s
    linarith
  · have h1 := quad_reconnect L hsymm S s
    have h2 : deltaQ L S s < 0 := by linarith
    have := (deltaQ_lt_iff L S s).mp h2
    linarith

/-- Decoupled clusters reconnect independently: `ΔQ(S ∪ T) = ΔQ(S) + ΔQ(T)`. -/
theorem delta_union_of_decoupled (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a)
    {S T : Finset ι} (hdisj : Disjoint S T) (hdec : ∀ a ∈ S, ∀ b ∈ T, L a b = 0) (s : ι → ℤ) :
    deltaQ L (S ∪ T) s = deltaQ L S s + deltaQ L T s := by
  unfold deltaQ
  rw [quad_maskS, quad_maskS, quad_maskS]
  simp only [Finset.sum_union hdisj]
  have c1 : ∑ a ∈ S, ∑ b ∈ T, s a * L a b * s b = 0 :=
    Finset.sum_eq_zero fun a ha => Finset.sum_eq_zero fun b hb => by rw [hdec a ha b hb]; simp
  have c2 : ∑ a ∈ T, ∑ b ∈ S, s a * L a b * s b = 0 :=
    Finset.sum_eq_zero fun a ha => Finset.sum_eq_zero fun b hb => by
      rw [hsymm a b, hdec b hb a ha]; simp
  simp only [Finset.sum_add_distrib, c1, c2]
  ring

/-- Chain of improving cluster reconnections. -/
def ClusterChain (L : Matrix ι ι ℤ) (seq : ℕ → ι → ℤ) (t : ℕ) : Prop :=
  ∀ k < t, ∃ S : Finset ι, deltaQ L S (seq k) < 0 ∧ seq (k + 1) = reconnect S (seq k)

theorem cluster_descent_decrease (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a)
    (seq : ℕ → ι → ℤ) (t : ℕ) (hc : ClusterChain L seq t) :
    quad L (seq t) + 4 * t ≤ quad L (seq 0) := by
  induction t with
  | zero => simp
  | succ t ih =>
    have ih' := ih fun k hk => hc k (Nat.lt_succ_of_lt hk)
    obtain ⟨S, hS, hstep⟩ := hc t (Nat.lt_succ_self t)
    have h1 := quad_reconnect L hsymm S (seq t)
    have h2 := deltaQ_le_neg_four L S (seq t) hS
    rw [← hstep] at h1
    push_cast
    linarith

/-- **Polynomial bound for nonlocal reconnection dynamics.**  Any chain of improving cluster
reconnections starting from a spin configuration has at most `(∑|L_ab|)/2` steps. -/
theorem cluster_descent_length_bound (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a)
    (seq : ℕ → ι → ℤ) (t : ℕ) (hc : ClusterChain L seq t) (h0 : IsSpin (seq 0)) :
    2 * (t : ℤ) ≤ ∑ a, ∑ b, |L a b| := by
  have hspin : ∀ k ≤ t, IsSpin (seq k) := by
    intro k
    induction k with
    | zero => intro _; exact h0
    | succ k ih =>
      intro hk
      obtain ⟨S, -, hstep⟩ := hc k (Nat.lt_of_succ_le hk)
      rw [hstep]
      exact isSpin_reconnect (ih (Nat.le_of_succ_le hk)) S
  have h1 := cluster_descent_decrease L hsymm seq t hc
  have h2 := abs_quad_le L (seq t) (hspin t le_rfl)
  have h3 := abs_quad_le L (seq 0) h0
  have := abs_le.mp h2
  have := abs_le.mp h3
  linarith

#print axioms quad_reconnect
#print axioms escape_one_opt
#print axioms delta_union_of_decoupled
#print axioms cluster_descent_length_bound

end VortexComplexity
