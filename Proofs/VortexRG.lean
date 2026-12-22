import Proofs.VortexReconnection

/-!
# Coarse-graining (renormalization) of the linking matrix

A partition of the rings into rigid blocks `B_a = blk⁻¹(a)` with frozen internal orientation `s`
gives the effective linking matrix
`Lk_eff[a,b] = ∑_{i∈B_a, k∈B_b} s_i Lk_ik s_k`
(its diagonal is the constant internal block energy).  A coarse spin vector `σ` lifts to the ring
configuration `σ_{blk i} · s_i`.  We prove (no `sorry`):

* `coarseMat_symm`, `lift_isSpin`;
* `quad_lift`: `Q(lift σ) = Q_eff(σ)`;
* `lift_reconnect`: reversing a set `C` of blocks is the reconnection of `⋃_{a∈C} B_a`;
* **`coarse_delta`**: `ΔQ_eff(C; σ) = ΔQ(⋃_{a∈C} B_a; lift σ)` — the energy change of a coarse
  surgery equals that of the simultaneous reconnection of all the rings it contains;
* `coarse_delta_frozen`: same for the frozen reference state `σ ≡ 1`, whose lift is `s`;
* `coarse_escape`: a coarse improving move gives a fine improving move;
* `coarse_chain_lift`: improving coarse reconnection chains lift to improving fine chains.
-/

set_option linter.unusedSectionVars false

namespace VortexComplexity

open Matrix

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

/-- The block `B_a`. -/
def block (blk : ι → κ) (a : κ) : Finset ι := Finset.univ.filter fun i => blk i = a

/-- The set of rings contained in the blocks of `C`. -/
def preimg (blk : ι → κ) (C : Finset κ) : Finset ι := Finset.univ.filter fun i => blk i ∈ C

/-- Effective linking matrix of the rigid blocks with frozen orientation `s`. -/
def coarseMat (L : Matrix ι ι ℤ) (blk : ι → κ) (s : ι → ℤ) : Matrix κ κ ℤ :=
  fun a b => ∑ i ∈ block blk a, ∑ k ∈ block blk b, s i * L i k * s k

/-- A coarse configuration lifted to rings: block orientation times the frozen ring orientation. -/
def lift (blk : ι → κ) (s : ι → ℤ) (σ : κ → ℤ) : ι → ℤ := fun i => σ (blk i) * s i

theorem quad_eq_sum {α : Type*} [Fintype α] (L : Matrix α α ℤ) (v : α → ℤ) :
    quad L v = ∑ i, ∑ k, v i * L i k * v k := by
  unfold quad
  simp only [dotProduct, mulVec, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
  ring

theorem coarseMat_symm (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (blk : ι → κ)
    (s : ι → ℤ) (a b : κ) : coarseMat L blk s a b = coarseMat L blk s b a := by
  unfold coarseMat
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => ?_
  rw [hsymm k i]; ring

theorem lift_isSpin {blk : ι → κ} {s : ι → ℤ} {σ : κ → ℤ} (hs : IsSpin s) (hσ : IsSpin σ) :
    IsSpin (lift blk s σ) := by
  intro i
  rcases hs i with h | h <;> rcases hσ (blk i) with h' | h' <;> simp [lift, h, h']

theorem lift_one (blk : ι → κ) (s : ι → ℤ) : lift blk s (fun _ => 1) = s := by
  ext i; simp [lift]

/-- Fiberwise decomposition of a sum over rings. -/
theorem sum_blocks (blk : ι → κ) (f : ι → ℤ) : ∑ i, f i = ∑ a, ∑ i ∈ block blk a, f i := by
  unfold block
  exact (Finset.sum_fiberwise Finset.univ blk f).symm

/-- **The coarse form equals the fine form on lifted configurations.** -/
theorem quad_lift (L : Matrix ι ι ℤ) (blk : ι → κ) (s : ι → ℤ) (σ : κ → ℤ) :
    quad L (lift blk s σ) = quad (coarseMat L blk s) σ := by
  rw [quad_eq_sum, quad_eq_sum, sum_blocks blk]
  refine Finset.sum_congr rfl fun a _ => ?_
  have h1 : ∀ i ∈ block blk a,
      ∑ k, lift blk s σ i * L i k * lift blk s σ k
        = ∑ b, ∑ k ∈ block blk b, σ a * (s i * L i k * s k) * σ b := by
    intro i hi
    rw [sum_blocks blk]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun k hk => ?_
    have hia : blk i = a := by simpa [block] using hi
    have hkb : blk k = b := by simpa [block] using hk
    simp only [lift, hia, hkb]
    ring
  rw [Finset.sum_congr rfl h1]
  unfold coarseMat
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]

theorem lift_reconnect (blk : ι → κ) (s : ι → ℤ) (σ : κ → ℤ) (C : Finset κ) :
    lift blk s (reconnect C σ) = reconnect (preimg blk C) (lift blk s σ) := by
  ext i
  by_cases h : blk i ∈ C <;> simp [lift, reconnect, preimg, h]

/-- **Invariance of the helicity increment under coarse-graining.**  Reversing the blocks of `C`
on the coarse graph changes the helicity by exactly the amount produced by the simultaneous
reconnection of all the rings contained in those blocks. -/
theorem coarse_delta (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (blk : ι → κ)
    (s : ι → ℤ) (σ : κ → ℤ) (C : Finset κ) :
    deltaQ (coarseMat L blk s) C σ = deltaQ L (preimg blk C) (lift blk s σ) := by
  have hc := coarseMat_symm L hsymm blk s
  have e1 := quad_reconnect (coarseMat L blk s) hc C σ
  have e2 := quad_reconnect L hsymm (preimg blk C) (lift blk s σ)
  rw [← lift_reconnect, quad_lift] at e2
  rw [quad_lift] at e2
  linarith

/-- Frozen reference state (`σ ≡ 1`, whose lift is the current ring configuration `s`). -/
theorem coarse_delta_frozen (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (blk : ι → κ)
    (s : ι → ℤ) (C : Finset κ) :
    deltaQ (coarseMat L blk s) C (fun _ => 1) = deltaQ L (preimg blk C) s := by
  rw [coarse_delta L hsymm blk s, lift_one]

/-- The reconnected ring configuration for the frozen state has `Q` shifted by the coarse `ΔQ`. -/
theorem quad_reconnect_preimg (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (blk : ι → κ)
    (s : ι → ℤ) (C : Finset κ) :
    quad L (reconnect (preimg blk C) s) = quad L s + deltaQ (coarseMat L blk s) C (fun _ => 1) := by
  rw [coarse_delta_frozen L hsymm]
  exact quad_reconnect L hsymm _ s

/-- A coarse improving move is a fine improving move (by at least `4`), and the result is a
spin configuration. -/
theorem coarse_escape (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (blk : ι → κ)
    {s : ι → ℤ} (hs : IsSpin s) (C : Finset κ)
    (h : deltaQ (coarseMat L blk s) C (fun _ => 1) < 0) :
    IsSpin (reconnect (preimg blk C) s) ∧ quad L (reconnect (preimg blk C) s) + 4 ≤ quad L s := by
  refine ⟨isSpin_reconnect hs _, ?_⟩
  have := deltaQ_le_neg_four _ C _ h
  have := quad_reconnect_preimg L hsymm blk s C
  linarith

/-- Improving chains of coarse reconnections lift to improving chains of ring reconnections. -/
theorem coarse_chain_lift (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (blk : ι → κ)
    (s : ι → ℤ) (seq : ℕ → κ → ℤ) (t : ℕ) (hc : ClusterChain (coarseMat L blk s) seq t) :
    ClusterChain L (fun k => lift blk s (seq k)) t := by
  intro k hk
  obtain ⟨C, hC, hstep⟩ := hc k hk
  refine ⟨preimg blk C, ?_, ?_⟩
  · rw [← coarse_delta L hsymm]; exact hC
  · simp only [hstep, lift_reconnect]

/-- Length bound for a coarse improving chain started from a spin configuration: it is bounded by
the `ℓ¹`-norm of `Lk_eff`. -/
theorem coarse_chain_length_bound (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a)
    (blk : ι → κ) (s : ι → ℤ) (seq : ℕ → κ → ℤ) (t : ℕ)
    (hc : ClusterChain (coarseMat L blk s) seq t) (h0 : IsSpin (seq 0)) :
    2 * (t : ℤ) ≤ ∑ a, ∑ b, |coarseMat L blk s a b| :=
  cluster_descent_length_bound _ (coarseMat_symm L hsymm blk s) seq t hc h0

#print axioms quad_lift
#print axioms coarse_delta
#print axioms coarse_chain_lift

end VortexComplexity
