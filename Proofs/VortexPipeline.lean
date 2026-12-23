import Proofs.VortexComplexity
import Proofs.VortexReconnection
import Proofs.VortexChain
import Proofs.VortexEuler

/-!
# The hybrid pipeline: start + micro-M1 + chains (+ GNN) — what is guaranteed

Companion to `experiments/hybrid_vortex_solver.py`.  The solver is
`start (random | spectral | polw)  →  M1 (cluster surgery)  →  chain_LN / nc_first / nc_guided`.

Every stage after the start is an *accepted improving reconnection*: some finite set `S` of rings with
exact `ΔQ(S) < 0` is reversed (a single ring for `descent`, a cluster for `M1`, a union of pieces for a chain;
which `S` is tried — greedily, by a neural network, by a spectral mixture — is irrelevant for validity).
We therefore model the whole pipeline by one relation, `PipelineStep`, and prove, with no `sorry`:

* **`pipeline_poly_steps`** — every run has at most `10 m` steps (`m` = number of clauses), starting from any
  spin state (so also from a spectral / `polw` start): the pipeline can only be slow by getting *stuck*, never by
  running long.
* **`pipeline_sound`** — if a run ends with `Q = −4m`, the decoded assignment `x_i = s_i s_0` satisfies the formula.
* **`pipeline_sound_and_complete`** — for every spin start, `F` is satisfiable **iff** some pipeline run from that
  start ends with `Q = −4m` (`exists_run_to_ground` gives such a run with a single cluster step).
* The completeness is only for the **unrestricted** class of clusters (`stuck_iff_ground`: a state with no
  improving reconnection of any finite set is a ground state when `F` is satisfiable).  The restricted classes used
  in practice (micro-clusters `|S| ≤ 8`, greedy chains, network-guided chains) *can* stop in a non-ground state;
  this is exactly the failure probability `1 − P(N)` measured in `RESULTS.md`.  There is no theorem that the
  restricted pipeline succeeds, and none is claimed.
* Stage embeddings: `flip_step`, `chain_step`, `guided_step`, `accept_step` (oracle-independent validity),
  `signStart_isSpin` (any real vector — Lanczos eigenvector mixture, polarity, Brockett output — rounds to a legal start),
  `brockett_start_invariants` (the Euler/Brockett flow that can generate the spectral start conserves `tr H`, `tr H²`).
-/

set_option linter.unusedSectionVars false

namespace VortexComplexity

open Matrix

section Pipeline

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- One accepted pipeline move: reverse a finite set of rings `S` with exact `ΔQ < 0`. -/
def PipelineStep (L : Matrix ι ι ℤ) (s s' : ι → ℤ) : Prop :=
  ∃ S : Finset ι, deltaQ L S s < 0 ∧ s' = reconnect S s

/-- A pipeline run of `t` steps. -/
def PipelineRun (L : Matrix ι ι ℤ) (seq : ℕ → ι → ℤ) (t : ℕ) : Prop :=
  ∀ k < t, PipelineStep L (seq k) (seq (k + 1))

theorem pipelineRun_iff_clusterChain (L : Matrix ι ι ℤ) (seq : ℕ → ι → ℤ) (t : ℕ) :
    PipelineRun L seq t ↔ ClusterChain L seq t := Iff.rfl

/-! ### The stages are special cases -/

/-- `descent` (single ring with positive local helicity `s_i h_i > 0`) is a pipeline step. -/
theorem flip_step (L : Matrix ι ι ℤ) (hdiag : ∀ a, L a a = 0) (s : ι → ℤ) (i : ι)
    (hi : 0 < s i * (L.mulVec s) i) : PipelineStep L s (Function.update s i (-s i)) := by
  refine ⟨{i}, ?_, ?_⟩
  · rw [deltaQ_singleton L hdiag]; omega
  · ext a
    by_cases h : a = i
    · subst h; simp [reconnect]
    · simp [reconnect, h]

/-- A chain reconnection with neutral middle pieces and a positive end term is a pipeline step. -/
theorem chain_step (L : Matrix ι ι ℤ) (P : ℕ → Finset ι) (k : ℕ) (hk : 0 < k)
    (hdisj : ((Finset.range (k + 1) : Finset ℕ) : Set ℕ).PairwiseDisjoint P) (s : ι → ℤ)
    (hmid : ∀ j, 0 < j → j < k → bnd L P (Finset.range (k + 1)) s j = 0)
    (hend : 0 < bnd L P (Finset.range (k + 1)) s 0 + bnd L P (Finset.range (k + 1)) s k) :
    PipelineStep L s (reconnect ((Finset.range (k + 1)).biUnion P) s) :=
  ⟨_, by have := chain_improves L P k hk hdisj s hmid hend; omega, rfl⟩

/-- **Oracle independence.**  Whatever set a heuristic (greedy rule, neural network, spectral ranking) proposes,
accepting it only when the exact `ΔQ` is negative gives a pipeline step. -/
theorem guided_step (L : Matrix ι ι ℤ) (oracle : (ι → ℤ) → Finset ι) (s : ι → ℤ)
    (h : deltaQ L (oracle s) s < 0) : PipelineStep L s (reconnect (oracle s) s) := ⟨oracle s, h, rfl⟩

/-- The accept/reject wrapper around an arbitrary oracle. -/
def accept (L : Matrix ι ι ℤ) (oracle : (ι → ℤ) → Finset ι) (s : ι → ℤ) : ι → ℤ :=
  if deltaQ L (oracle s) s < 0 then reconnect (oracle s) s else s

/-- For **every** oracle the wrapped step never raises `Q`, keeps spin states legal, and lowers `Q` by `≥ 4` when it moves. -/
theorem accept_step (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (oracle : (ι → ℤ) → Finset ι)
    (s : ι → ℤ) (hs : IsSpin s) :
    IsSpin (accept L oracle s) ∧ quad L (accept L oracle s) ≤ quad L s ∧
      (accept L oracle s ≠ s → quad L (accept L oracle s) + 4 ≤ quad L s) := by
  unfold accept
  by_cases h : deltaQ L (oracle s) s < 0
  · simp only [h, if_true]
    have h1 := quad_reconnect L hsymm (oracle s) s
    have h2 := deltaQ_le_neg_four L (oracle s) s h
    exact ⟨isSpin_reconnect hs _, by linarith, fun _ => by linarith⟩
  · simp [h, hs]

/-- Any real vector (a Lanczos eigenvector mixture, majority polarity, a Brockett-flow column) rounds to a legal start. -/
noncomputable def signStart (v : ι → ℝ) : ι → ℤ := fun i => if 0 ≤ v i then 1 else -1

theorem signStart_isSpin (v : ι → ℝ) : IsSpin (signStart v) := by
  intro i
  unfold signStart
  split_ifs <;> simp

/-- Along a run all states are legal spin configurations. -/
theorem pipelineRun_isSpin (L : Matrix ι ι ℤ) (seq : ℕ → ι → ℤ) (t : ℕ) (hc : PipelineRun L seq t)
    (h0 : IsSpin (seq 0)) : ∀ k ≤ t, IsSpin (seq k) := by
  intro k
  induction k with
  | zero => intro _; exact h0
  | succ k ih =>
    intro hk
    obtain ⟨S, -, hstep⟩ := hc k (Nat.lt_of_succ_le hk)
    rw [hstep]
    exact isSpin_reconnect (ih (Nat.le_of_succ_le hk)) S

/-- `Q` falls by at least `4` per step. -/
theorem pipeline_energy_descent (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (seq : ℕ → ι → ℤ)
    (t : ℕ) (hc : PipelineRun L seq t) : quad L (seq t) + 4 * t ≤ quad L (seq 0) :=
  cluster_descent_decrease L hsymm seq t hc

/-- Length of any run is at most half the total clasp number `∑ |L_ab|`. -/
theorem pipeline_length_le (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (seq : ℕ → ι → ℤ) (t : ℕ)
    (hc : PipelineRun L seq t) (h0 : IsSpin (seq 0)) : 2 * (t : ℤ) ≤ ∑ a, ∑ b, |L a b| :=
  cluster_descent_length_bound L hsymm seq t hc h0

/-- Without any restriction on the class of clusters, a state without an improving reconnection is a global
minimum among spin states (every spin state is `reconnect S s` for `S` = set of differing rings). -/
theorem global_min_of_stuck (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (s : ι → ℤ) (hs : IsSpin s)
    (hstuck : ∀ S : Finset ι, 0 ≤ deltaQ L S s) (g : ι → ℤ) (hg : IsSpin g) : quad L s ≤ quad L g := by
  have hrec : reconnect (Finset.univ.filter fun i => g i ≠ s i) s = g := by
    ext i
    unfold reconnect
    by_cases h : g i = s i
    · simp [h]
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and, h, if_true]
      rcases hs i with h1 | h1 <;> rcases hg i with h2 | h2 <;> simp_all
  have := quad_reconnect L hsymm (Finset.univ.filter fun i => g i ≠ s i) s
  rw [hrec] at this
  have := hstuck (Finset.univ.filter fun i => g i ≠ s i)
  linarith

end Pipeline

/-! ## Polynomial length for the encoded link -/

section Poly

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- `∑ |M_ab|`. -/
def absSum (M : Matrix ι ι ℤ) : ℤ := ∑ a, ∑ b, |M a b|

theorem absSum_add_le (A B : Matrix ι ι ℤ) : absSum (A + B) ≤ absSum A + absSum B := by
  unfold absSum
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun a _ => ?_
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun b _ => abs_add _ _

theorem absSum_zero : absSum (0 : Matrix ι ι ℤ) = 0 := by simp [absSum]

theorem absSum_sum_le {κ : Type*} (S : Finset κ) (M : κ → Matrix ι ι ℤ) :
    absSum (∑ j ∈ S, M j) ≤ ∑ j ∈ S, absSum (M j) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp [absSum_zero]
  | @insert a S ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact (absSum_add_le _ _).trans (by linarith)

theorem absSum_ent (p q : ι) (v : ℤ) : absSum (ent p q v) = |v| := by
  unfold absSum ent
  have : ∀ a b : ι, |(Matrix.of fun a b => if a = p ∧ b = q then v else 0) a b| =
      if a = p then (if b = q then |v| else 0) else 0 := by
    intro a b
    by_cases h1 : a = p <;> by_cases h2 : b = q <;> simp [h1, h2]
  simp only [this]
  rw [Finset.sum_eq_single p (by intro a _ ha; simp [ha]) (by simp)]
  simp

theorem absSum_cpl_le (p q : ι) (v : ℤ) : absSum (cpl p q v) ≤ 2 * |v| := by
  unfold cpl
  have := absSum_add_le (ent p q v) (ent q p v)
  rw [absSum_ent, absSum_ent] at this
  linarith

end Poly

section PolyEncode

variable {n m : ℕ}

theorem abs_sgn (l : Lit n) : |l.sgn| = 1 := by
  rcases l.hsgn with h | h <;> simp [h]

theorem absSum_clauseMat_le (j : Fin m) (c : Clause n) : absSum (clauseMat j c) ≤ 20 := by
  have e : ∀ (a b : Lit n), |a.sgn * b.sgn| = 1 := fun a b => by
    rw [abs_mul, abs_sgn, abs_sgn]; simp
  have e2 : ∀ (l : Lit n), |-l.sgn| = 1 := fun l => by rw [abs_neg, abs_sgn]
  have c01 := absSum_cpl_le (varR (c 0).var : Rings n m) (varR (c 1).var) ((c 0).sgn * (c 1).sgn)
  have c02 := absSum_cpl_le (varR (c 0).var : Rings n m) (varR (c 2).var) ((c 0).sgn * (c 2).sgn)
  have c12 := absSum_cpl_le (varR (c 1).var : Rings n m) (varR (c 2).var) ((c 1).sgn * (c 2).sgn)
  have a0 := absSum_cpl_le (ancR j : Rings n m) (varR (c 0).var) (-(c 0).sgn)
  have a1 := absSum_cpl_le (ancR j : Rings n m) (varR (c 1).var) (-(c 1).sgn)
  have a2 := absSum_cpl_le (ancR j : Rings n m) (varR (c 2).var) (-(c 2).sgn)
  have r0 := absSum_cpl_le (refR : Rings n m) (varR (c 0).var) (-(c 0).sgn)
  have r1 := absSum_cpl_le (refR : Rings n m) (varR (c 1).var) (-(c 1).sgn)
  have r2 := absSum_cpl_le (refR : Rings n m) (varR (c 2).var) (-(c 2).sgn)
  have ra := absSum_cpl_le (refR : Rings n m) (ancR j) 1
  rw [e (c 0) (c 1)] at c01
  rw [e (c 0) (c 2)] at c02
  rw [e (c 1) (c 2)] at c12
  rw [e2 (c 0)] at a0 r0
  rw [e2 (c 1)] at a1 r1
  rw [e2 (c 2)] at a2 r2
  simp only [abs_one] at ra
  unfold clauseMat
  have s1 := absSum_add_le (ι := Rings n m) (cpl (varR (c 0).var) (varR (c 1).var) ((c 0).sgn * (c 1).sgn))
    (cpl (varR (c 0).var) (varR (c 2).var) ((c 0).sgn * (c 2).sgn))
  have s2 := absSum_add_le (ι := Rings n m) (cpl (varR (c 0).var) (varR (c 1).var) ((c 0).sgn * (c 1).sgn) +
    cpl (varR (c 0).var) (varR (c 2).var) ((c 0).sgn * (c 2).sgn))
    (cpl (varR (c 1).var) (varR (c 2).var) ((c 1).sgn * (c 2).sgn))
  have t1 := absSum_add_le (ι := Rings n m) (cpl (ancR j) (varR (c 0).var) (-(c 0).sgn)) (cpl (ancR j) (varR (c 1).var) (-(c 1).sgn))
  have t2 := absSum_add_le (ι := Rings n m) (cpl (ancR j) (varR (c 0).var) (-(c 0).sgn) + cpl (ancR j) (varR (c 1).var) (-(c 1).sgn))
    (cpl (ancR j) (varR (c 2).var) (-(c 2).sgn))
  have u1 := absSum_add_le (ι := Rings n m) (cpl refR (varR (c 0).var) (-(c 0).sgn)) (cpl refR (varR (c 1).var) (-(c 1).sgn))
  have u2 := absSum_add_le (ι := Rings n m) (cpl refR (varR (c 0).var) (-(c 0).sgn) + cpl refR (varR (c 1).var) (-(c 1).sgn))
    (cpl refR (varR (c 2).var) (-(c 2).sgn))
  have w1 := absSum_add_le (ι := Rings n m)
    (cpl (varR (c 0).var) (varR (c 1).var) ((c 0).sgn * (c 1).sgn) +
      cpl (varR (c 0).var) (varR (c 2).var) ((c 0).sgn * (c 2).sgn) +
      cpl (varR (c 1).var) (varR (c 2).var) ((c 1).sgn * (c 2).sgn))
    (cpl (ancR j) (varR (c 0).var) (-(c 0).sgn) + cpl (ancR j) (varR (c 1).var) (-(c 1).sgn) +
      cpl (ancR j) (varR (c 2).var) (-(c 2).sgn))
  have w2 := absSum_add_le (ι := Rings n m)
    (cpl (varR (c 0).var) (varR (c 1).var) ((c 0).sgn * (c 1).sgn) +
      cpl (varR (c 0).var) (varR (c 2).var) ((c 0).sgn * (c 2).sgn) +
      cpl (varR (c 1).var) (varR (c 2).var) ((c 1).sgn * (c 2).sgn) +
      (cpl (ancR j) (varR (c 0).var) (-(c 0).sgn) + cpl (ancR j) (varR (c 1).var) (-(c 1).sgn) +
        cpl (ancR j) (varR (c 2).var) (-(c 2).sgn)))
    (cpl refR (varR (c 0).var) (-(c 0).sgn) + cpl refR (varR (c 1).var) (-(c 1).sgn) +
      cpl refR (varR (c 2).var) (-(c 2).sgn))
  have w3 := absSum_add_le (ι := Rings n m)
    (cpl (varR (c 0).var) (varR (c 1).var) ((c 0).sgn * (c 1).sgn) +
      cpl (varR (c 0).var) (varR (c 2).var) ((c 0).sgn * (c 2).sgn) +
      cpl (varR (c 1).var) (varR (c 2).var) ((c 1).sgn * (c 2).sgn) +
      (cpl (ancR j) (varR (c 0).var) (-(c 0).sgn) + cpl (ancR j) (varR (c 1).var) (-(c 1).sgn) +
        cpl (ancR j) (varR (c 2).var) (-(c 2).sgn)) +
      (cpl refR (varR (c 0).var) (-(c 0).sgn) + cpl refR (varR (c 1).var) (-(c 1).sgn) +
        cpl refR (varR (c 2).var) (-(c 2).sgn)))
    (cpl refR (ancR j) 1)
  linarith

/-- The total clasp number of the encoded link is at most `20 m`. -/
theorem absSum_encode_le (F : Formula n m) : absSum (encode F) ≤ 20 * (m : ℤ) := by
  unfold encode
  refine (absSum_sum_le _ _).trans ?_
  have : ∀ j ∈ (Finset.univ : Finset (Fin m)), absSum (clauseMat j (F j)) ≤ 20 :=
    fun j _ => absSum_clauseMat_le j (F j)
  have h := Finset.sum_le_sum this
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  linarith

/-- **Polynomial step bound.**  Any pipeline run on the encoded link — from any spin start (random, spectral, `polw`) —
has at most `10 m` steps, `m` = number of clauses. -/
theorem pipeline_poly_steps (F : Formula n m) (seq : ℕ → Rings n m → ℤ) (t : ℕ)
    (hc : PipelineRun (encode F) seq t) (h0 : IsSpin (seq 0)) : t ≤ 10 * m := by
  have h1 := pipeline_length_le (encode F) (encode_symm F) seq t hc h0
  have h2 := absSum_encode_le F
  unfold absSum at h2
  omega

end PolyEncode

/-! ## Soundness and (unrestricted) completeness -/

section Sound

variable {n m : ℕ}

/-- Assignment read off from a state: `x_i = s_i · s_0` (gauge-invariant). -/
def decode (s : Rings n m → ℤ) : Fin n → ℤ := fun i => s (varR i) * s refR

/-- **Soundness with explicit decoding.**  A spin state of energy `−4m` decodes to a satisfying assignment. -/
theorem ground_decode_sat (F : Formula n m) (s : Rings n m → ℤ) (hs : IsSpin s)
    (hq : quad (encode F) s = -4 * (m : ℤ)) : Sat F (decode s) := by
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
  intro j
  have hj := heq j (Finset.mem_univ j)
  by_contra hno
  push_neg at hno
  have hall : ∀ k : Fin 3, litSpin F s j k = -1 := by
    intro k
    have h1 := hno k
    rcases litSpin_pm F s hs j k with h | h
    · exact absurd (by simpa [litSpin, decode, mul_assoc] using h) h1
    · exact h
  have hu := gadget_unsat (ancSpin s j) (ancSpin_pm s hs j)
  rw [hall 0, hall 1, hall 2] at hj
  linarith

/-- A pipeline run that ends in the ground energy decodes to a satisfying assignment. -/
theorem pipeline_sound (F : Formula n m) (seq : ℕ → Rings n m → ℤ) (t : ℕ)
    (hc : PipelineRun (encode F) seq t) (h0 : IsSpin (seq 0))
    (hq : quad (encode F) (seq t) = -4 * (m : ℤ)) : Sat F (decode (seq t)) :=
  ground_decode_sat F _ (pipelineRun_isSpin _ seq t hc h0 t le_rfl) hq

/-- The energy never goes below `−4m`, and each step costs `≥ 4`: `4 t ≤ Q(s_0) + 4 m`. -/
theorem pipeline_energy_floor (F : Formula n m) (seq : ℕ → Rings n m → ℤ) (t : ℕ)
    (hc : PipelineRun (encode F) seq t) (h0 : IsSpin (seq 0)) :
    -4 * (m : ℤ) ≤ quad (encode F) (seq t) ∧ 4 * (t : ℤ) ≤ quad (encode F) (seq 0) + 4 * m := by
  have h1 := quad_encode_ge F (seq t) (pipelineRun_isSpin _ seq t hc h0 t le_rfl)
  have h2 := pipeline_energy_descent (encode F) (encode_symm F) seq t hc
  exact ⟨h1, by linarith⟩

/-- **Existence of a short run.**  If `F` is satisfiable, from every spin start there is a pipeline run with a single
(unrestricted) cluster step that ends at `Q = −4m`. -/
theorem exists_run_to_ground (F : Formula n m) (hsat : ∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x)
    (s0 : Rings n m → ℤ) (hs0 : IsSpin s0) :
    ∃ (seq : ℕ → Rings n m → ℤ) (t : ℕ), PipelineRun (encode F) seq t ∧ seq 0 = s0 ∧ t ≤ 1 ∧
      quad (encode F) (seq t) = -4 * (m : ℤ) := by
  obtain ⟨g, hg, hgq⟩ := (sat_iff_ground F).mp hsat
  by_cases h0 : quad (encode F) s0 = -4 * (m : ℤ)
  · exact ⟨fun _ => s0, 0, fun k hk => absurd hk (by omega), rfl, Nat.zero_le _, h0⟩
  · have hge := quad_encode_ge F s0 hs0
    have hlt : -4 * (m : ℤ) < quad (encode F) s0 := lt_of_le_of_ne hge (Ne.symm h0)
    let S : Finset (Rings n m) := Finset.univ.filter fun i => g i ≠ s0 i
    have hrec : reconnect S s0 = g := by
      ext i
      unfold reconnect
      by_cases h : g i = s0 i
      · simp [S, h]
      · simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, h, if_true]
        rcases hs0 i with h1 | h1 <;> rcases hg i with h2 | h2 <;> simp_all
    have hq := quad_reconnect (encode F) (encode_symm F) S s0
    rw [hrec, hgq] at hq
    have hneg : deltaQ (encode F) S s0 < 0 := by linarith
    refine ⟨fun k => if k = 0 then s0 else g, 1, ?_, by simp, le_rfl, by simpa using hgq⟩
    intro k hk
    have hk0 : k = 0 := by omega
    subst hk0
    exact ⟨S, hneg, by simpa using hrec.symm⟩

/-- **Soundness and completeness of the pipeline relation.**  From any spin start, the formula is satisfiable
iff some pipeline run from that start reaches `Q = −4m`.  (Existence of a run, not the heuristic's ability to find
it: see the module docstring.) -/
theorem pipeline_sound_and_complete (F : Formula n m) (s0 : Rings n m → ℤ) (hs0 : IsSpin s0) :
    (∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x) ↔
      ∃ (seq : ℕ → Rings n m → ℤ) (t : ℕ), PipelineRun (encode F) seq t ∧ seq 0 = s0 ∧
        quad (encode F) (seq t) = -4 * (m : ℤ) := by
  constructor
  · intro h
    obtain ⟨seq, t, hr, h0, -, hq⟩ := exists_run_to_ground F h s0 hs0
    exact ⟨seq, t, hr, h0, hq⟩
  · rintro ⟨seq, t, hr, h0, hq⟩
    exact ⟨decode (seq t), fun i => pm_mul (pipelineRun_isSpin _ seq t hr (h0 ▸ hs0) t le_rfl _)
      (pipelineRun_isSpin _ seq t hr (h0 ▸ hs0) t le_rfl _),
      pipeline_sound F seq t hr (h0 ▸ hs0) hq⟩

/-- For a satisfiable formula, a spin state with *no* improving reconnection of any finite set is a ground state:
the pipeline is complete when the class of clusters is unrestricted (and exponential to search). -/
theorem stuck_iff_ground (F : Formula n m) (hsat : ∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x)
    (s : Rings n m → ℤ) (hs : IsSpin s) :
    (∀ S : Finset (Rings n m), 0 ≤ deltaQ (encode F) S s) ↔ quad (encode F) s = -4 * (m : ℤ) := by
  constructor
  · intro hstuck
    obtain ⟨g, hg, hgq⟩ := (sat_iff_ground F).mp hsat
    have := global_min_of_stuck (encode F) (encode_symm F) s hs hstuck g hg
    have h2 := quad_encode_ge F s hs
    linarith
  · intro hq S
    have h1 := quad_reconnect (encode F) (encode_symm F) S s
    have h2 := quad_encode_ge F (reconnect S s) (isSpin_reconnect hs S)
    linarith

end Sound

end VortexComplexity

/-! ## The Euler/Brockett source of the spectral start -/

namespace VortexPipeline

open VortexEuler Matrix

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The double-bracket flow that produces the spectral start is isospectral: `tr H` and `tr H²` of the evolving
matrix equal those of the link matrix, and `tr(H N)` (the diagonalisation objective) never decreases.
So the vectors read off it are eigen-data of the same `L`, and the sign rounding is legal (`signStart_isSpin`). -/
theorem brockett_start_invariants (H Hd : ℝ → Matrix ι ι ℝ) (N : Matrix ι ι ℝ)
    (hH : ∀ t i j, HasDerivAt (fun s => H s i j) (Hd t i j) t)
    (hd : ∀ t, Hd t = comm (H t) (comm (H t) N)) (hsym : ∀ t, (H t)ᵀ = H t) (hN : Nᵀ = N) (a b : ℝ) :
    Matrix.trace (H a) = Matrix.trace (H b) ∧ Matrix.trace (H a * H a) = Matrix.trace (H b * H b) ∧
      ∀ t, 0 ≤ Matrix.trace (Hd t * N) :=
  ⟨brockett_trace_conserved H Hd N hH hd a b, brockett_frobenius_conserved H Hd N hH hd a b,
    fun t => (brockett_objective_monotone H Hd N hH hd hsym hN t).2⟩

end VortexPipeline

#print axioms VortexComplexity.pipeline_poly_steps
#print axioms VortexComplexity.pipeline_sound
#print axioms VortexComplexity.pipeline_sound_and_complete
#print axioms VortexComplexity.stuck_iff_ground
#print axioms VortexComplexity.accept_step
#print axioms VortexPipeline.brockett_start_invariants
