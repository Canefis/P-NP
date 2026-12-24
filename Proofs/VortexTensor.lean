import Proofs.VortexComplexity

/-!
# Tensor-network contraction of the vortex-link partition function

Companion to `experiments/tensor_vortex.py` (§16 of `RESULTS.md`).  The Boltzmann weight
`exp(-β·Q(s))` of the encoded link is a *product of local factors* (one per clause); a tensor network is such a
product, and "contracting" it is **summing out spin variables one at a time** (`sumOut`).  Everything the solver
relies on — and nothing about its *speed*, which is the point of the experiment — is formalised here, with no `sorry`:

* **`sumOut_comm`, `elim_perm`** — summing out two variables commutes, so the result of eliminating a list of
  variables does not depend on the order (`elim_perm`).  The *cost* of an order does (treewidth), the *value* does not.
* **`sum_sumOut`, `sum_elim`** — one elimination multiplies the global sum `Σ_s W(s)` by `|σ|` (the size of the
  spin alphabet): the eliminated coordinate is now a dummy one.  Normalised by this number the global sum is
  **conserved**.  For a list of `k` eliminations: `Σ_s elim l W = |σ|^k · Σ_s W`.
* **`sum_eq_elim`** — eliminating *every* variable, in *any* order (any duplicate-free list covering the index set),
  leaves the constant function equal to the partition function: `Σ_s W(s) = elim l W s₀` for every `s₀`.
* **`factorization`** — disjoint subnetworks factorise: if `f` only looks at the variables `S`, `g` only at `T`, and
  `S ∩ T = ∅`, then `|σ|^K · Σ f·g = (Σ f)(Σ g)` (`K` = number of variables; the factor is the free coordinates).
  Its local form is `elim_mul_of_indep`: a factor that does not mention the eliminated variables is pulled out.
* **Networks.**  `Net` is a finite family of hyperedges (scope ⊆ vertices, a factor that depends only on its scope);
  `Net.elimVar` is the bucket step (the hyperedges containing `v` are replaced by *one message* on their joint
  scope minus `v`), `weight_elimVar` proves the new network represents exactly `sumOut v W` (message locality), and
  `partition_function_net` that a full sequence of bucket steps computes `Σ_s W(s)`.
* **Link to the encoding.**  `encodeNet F β` has one hyperedge per clause with scope `{ref, x_a, x_b, x_c, anc_j}`
  and `exp_neg_quad_eq_weight` proves `exp(-β·quad (encode F) s) = ∏_j f_j(s)` for every orientation pattern;
  `partition_function_encode` combines everything: the partition function of the vortex link equals the value of
  any complete sequence of bucket eliminations.

What is *not* claimed: nothing here bounds the size of the messages.  `elimVar` replaces the bucket by a factor on
`|scope|-1` variables, a table of `|σ|^(|scope|-1)` entries; the experiment measures that this width is ≈ 0.68 N for
random 3-CNF at α = 4.26 (treewidth) and ≈ 0.49 N for the best linear (MPS) order.
-/

set_option linter.unusedSectionVars false

namespace VortexTensor

open Finset

section Elim

variable {ι D : Type*} [Fintype ι] [DecidableEq ι] [Fintype D] [DecidableEq D]

/-- Sum a spin variable `v` out of a weight function (the function is kept on all of `ι → D`; the result no longer
depends on the coordinate `v`). -/
def sumOut (v : ι) (F : (ι → D) → ℝ) : (ι → D) → ℝ :=
  fun s => ∑ a : D, F (Function.update s v a)

/-- Sequential elimination of a list of variables. -/
def elim : List ι → ((ι → D) → ℝ) → ((ι → D) → ℝ)
  | [], F => F
  | v :: l, F => elim l (sumOut v F)

/-- `F` does not depend on the coordinate `v`. -/
def Indep (v : ι) (F : (ι → D) → ℝ) : Prop :=
  ∀ s b, F (Function.update s v b) = F s

/-- `F` depends only on the coordinates in `S`. -/
def Depends (S : Finset ι) (F : (ι → D) → ℝ) : Prop :=
  ∀ s t : ι → D, (∀ u ∈ S, s u = t u) → F s = F t

theorem sumOut_comm (v w : ι) (F : (ι → D) → ℝ) :
    sumOut v (sumOut w F) = sumOut w (sumOut v F) := by
  funext s
  by_cases h : v = w
  · subst h; rfl
  · simp only [sumOut]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun a _ => ?_
    rw [Function.update_comm h]

/-- **Order independence.** Eliminating the same variables in any order gives the same function. -/
theorem elim_perm {l₁ l₂ : List ι} (h : l₁.Perm l₂) :
    ∀ F : (ι → D) → ℝ, elim l₁ F = elim l₂ F := by
  induction h with
  | nil => intro F; rfl
  | cons x _ ih => intro F; exact ih _
  | swap x y l => intro F; simp only [elim]; rw [sumOut_comm]
  | trans _ _ ih1 ih2 => intro F; exact (ih1 F).trans (ih2 F)

/-- The bijection `(s, a) ↦ (s[v := a], s v)` of `(ι → D) × D`. -/
def updEquiv (v : ι) : (ι → D) × D ≃ (ι → D) × D where
  toFun p := (Function.update p.1 v p.2, p.1 v)
  invFun p := (Function.update p.1 v p.2, p.1 v)
  left_inv p := by
    obtain ⟨s, a⟩ := p
    simp
  right_inv p := by
    obtain ⟨s, a⟩ := p
    simp

/-- **Global sum under one elimination.** The sum over all configurations is multiplied by the alphabet size
(the eliminated coordinate is a dummy one); normalised, the partition function is conserved. -/
theorem sum_sumOut (v : ι) (F : (ι → D) → ℝ) :
    ∑ s, sumOut v F s = (Fintype.card D : ℝ) * ∑ s, F s := by
  have h1 : ∑ s, sumOut v F s = ∑ p : (ι → D) × D, F (Function.update p.1 v p.2) := by
    rw [Fintype.sum_prod_type]; rfl
  have h2 : ∑ p : (ι → D) × D, F (Function.update p.1 v p.2) = ∑ p : (ι → D) × D, F p.1 :=
    Equiv.sum_comp (updEquiv v) (fun p => F p.1)
  rw [h1, h2, Fintype.sum_prod_type]
  simp [Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]

theorem sum_elim (l : List ι) (F : (ι → D) → ℝ) :
    ∑ s, elim l F s = (Fintype.card D : ℝ) ^ l.length * ∑ s, F s := by
  induction l generalizing F with
  | nil => simp [elim]
  | cons v l ih =>
    rw [elim, ih, sum_sumOut, List.length_cons]
    ring

theorem indep_sumOut_self (v : ι) (F : (ι → D) → ℝ) : Indep v (sumOut v F) := by
  intro s b
  simp only [sumOut, Function.update_idem]

theorem indep_sumOut_of_indep {u v : ι} {G : (ι → D) → ℝ} (h : Indep u G) : Indep u (sumOut v G) := by
  intro s b
  by_cases huv : u = v
  · subst huv
    simp only [sumOut, Function.update_idem]
  · simp only [sumOut]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Function.update_comm huv]
    exact h _ _

theorem indep_elim_of_indep (u : ι) :
    ∀ (l : List ι) (G : (ι → D) → ℝ), Indep u G → Indep u (elim l G)
  | [], _, h => h
  | _ :: l, _, h => indep_elim_of_indep u l _ (indep_sumOut_of_indep h)

theorem indep_elim_of_mem (u : ι) :
    ∀ (l : List ι) (G : (ι → D) → ℝ), u ∈ l → Indep u (elim l G)
  | [], _, h => absurd h (List.not_mem_nil _)
  | v :: l, G, h => by
    by_cases huv : u = v
    · subst huv
      exact indep_elim_of_indep u l _ (indep_sumOut_self u G)
    · exact indep_elim_of_mem u l _ (List.mem_of_ne_of_mem huv h)

/-- A function that ignores every coordinate is constant. -/
theorem const_of_indep (G : (ι → D) → ℝ) (h : ∀ u, Indep u G) (s s0 : ι → D) : G s = G s0 := by
  have key : ∀ A : Finset ι, G s = G (fun u => if u ∈ A then s0 u else s u) := by
    intro A
    induction A using Finset.induction_on with
    | empty => simp
    | @insert a A ha ih =>
      refine ih.trans ?_
      have : (fun u => if u ∈ insert a A then s0 u else s u) =
          Function.update (fun u => if u ∈ A then s0 u else s u) a (s0 a) := by
        funext u
        by_cases hu : u = a
        · subst hu; simp
        · simp [Function.update_of_ne hu, hu]
      rw [this, h a]
  simpa using key Finset.univ

theorem sum_const_fun (c : ℝ) :
    ∑ _s : ι → D, c = (Fintype.card D : ℝ) ^ Fintype.card ι * c := by
  simp [Finset.sum_const, Fintype.card_fun, nsmul_eq_mul]

/-- **Contraction computes the partition function.** Summing out *every* variable, in any order (any duplicate-free
list covering the index set), leaves the constant `Σ_s F s` — for every evaluation point `s₀`. -/
theorem sum_eq_elim [Nonempty D] (l : List ι) (hl : l.Nodup) (hcov : ∀ u, u ∈ l)
    (F : (ι → D) → ℝ) (s0 : ι → D) : ∑ s, F s = elim l F s0 := by
  have hlen : l.length = Fintype.card ι := by
    have h1 : l.toFinset = Finset.univ := Finset.eq_univ_iff_forall.2 fun u => List.mem_toFinset.2 (hcov u)
    rw [← List.toFinset_card_of_nodup hl, h1, Finset.card_univ]
  have hI : ∀ u, Indep u (elim l F) := fun u => indep_elim_of_mem u l F (hcov u)
  have hc : ∀ s, elim l F s = elim l F s0 := fun s => const_of_indep _ hI s s0
  have h1 := sum_elim l F
  have h2 : ∑ s, elim l F s = (Fintype.card D : ℝ) ^ Fintype.card ι * elim l F s0 := by
    rw [Finset.sum_congr rfl (fun s _ => hc s), sum_const_fun]
  have hne : ((Fintype.card D : ℝ) ^ Fintype.card ι) ≠ 0 :=
    pow_ne_zero _ (Nat.cast_ne_zero.2 (Fintype.card_ne_zero))
  rw [hlen] at h1
  exact mul_left_cancel₀ hne (h1.symm.trans h2)

/-- Pull-out: a factor that does not mention `v` passes through the summation over `v`. -/
theorem sumOut_mul_of_indep {v : ι} {f : (ι → D) → ℝ} (g : (ι → D) → ℝ) (hf : Indep v f) :
    sumOut v (fun s => f s * g s) = fun s => f s * sumOut v g s := by
  funext s
  simp only [sumOut]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [hf]

theorem elim_mul_of_indep (f : (ι → D) → ℝ) :
    ∀ (l : List ι) (g : (ι → D) → ℝ), (∀ u ∈ l, Indep u f) →
      elim l (fun s => f s * g s) = fun s => f s * elim l g s
  | [], _, _ => rfl
  | v :: l, g, h => by
    show elim l (sumOut v (fun s => f s * g s)) = fun s => f s * elim l (sumOut v g) s
    rw [sumOut_mul_of_indep g (h v (List.mem_cons_self _ _))]
    exact elim_mul_of_indep f l _ (fun u hu => h u (List.mem_cons_of_mem _ hu))

theorem Depends.indep {S : Finset ι} {f : (ι → D) → ℝ} (h : Depends S f) {v : ι} (hv : v ∉ S) :
    Indep v f := by
  intro s b
  apply h
  intro u hu
  have : u ≠ v := fun e => hv (e ▸ hu)
  simp [Function.update_of_ne this]

theorem Depends.sumOut {S : Finset ι} {f : (ι → D) → ℝ} (h : Depends S f) (v : ι) :
    Depends (S.erase v) (VortexTensor.sumOut v f) := by
  intro s t hst
  refine Finset.sum_congr rfl fun a _ => h _ _ fun u hu => ?_
  by_cases huv : u = v
  · subst huv; simp
  · simp only [Function.update_of_ne huv]
    exact hst u (Finset.mem_erase.2 ⟨huv, hu⟩)

theorem Depends.prod {κ : Type*} (s : Finset κ) (sc : κ → Finset ι) (f : κ → (ι → D) → ℝ)
    (h : ∀ e ∈ s, Depends (sc e) (f e)) : Depends (s.biUnion sc) (fun x => ∏ e ∈ s, f e x) := by
  intro x y hxy
  exact Finset.prod_congr rfl fun e he => h e he x y fun u hu => hxy u (Finset.mem_biUnion.2 ⟨e, he, hu⟩)

theorem Depends.mul {S T : Finset ι} {f g : (ι → D) → ℝ} (hf : Depends S f) (hg : Depends T g) :
    Depends (S ∪ T) (fun s => f s * g s) := by
  intro x y hxy
  show f x * g x = f y * g y
  rw [hf x y fun u hu => hxy u (Finset.mem_union_left _ hu),
    hg x y fun u hu => hxy u (Finset.mem_union_right _ hu)]

/-- **Disjoint subnetworks factorise.**  `K` is the number of variables; each of `f`, `g` ignores the variables
outside its scope, which contributes the factor `|σ|^K`: normalised partition functions multiply. -/
theorem factorization [Nonempty D] {S T : Finset ι} (hST : Disjoint S T) {f g : (ι → D) → ℝ}
    (hf : Depends S f) (hg : Depends T g) :
    (Fintype.card D : ℝ) ^ Fintype.card ι * ∑ s, f s * g s = (∑ s, f s) * ∑ s, g s := by
  obtain ⟨s0⟩ : Nonempty (ι → D) := inferInstance
  set l := T.toList with hl
  have hfI : ∀ u ∈ l, Indep u f := fun u hu =>
    hf.indep (fun huS => Finset.disjoint_left.1 hST huS (by simpa [hl] using hu))
  have hE := elim_mul_of_indep f l g hfI
  set g' := elim l g with hg'
  have hgI : ∀ u, Indep u g' := fun u => by
    by_cases hu : u ∈ T
    · exact indep_elim_of_mem u l g (by simpa [hl] using hu)
    · exact indep_elim_of_indep u l g (hg.indep hu)
  have hc : ∀ s, g' s = g' s0 := fun s => const_of_indep _ hgI s s0
  have hlen : l.length = T.card := Finset.length_toList T
  have e1 : ∑ s, elim l (fun s => f s * g s) s = (Fintype.card D : ℝ) ^ T.card * ∑ s, f s * g s := by
    rw [sum_elim, hlen]
  have e2 : ∑ s, g' s = (Fintype.card D : ℝ) ^ T.card * ∑ s, g s := by
    rw [hg', sum_elim, hlen]
  have e3 : ∑ s, g' s = (Fintype.card D : ℝ) ^ Fintype.card ι * g' s0 := by
    rw [Finset.sum_congr rfl (fun s _ => hc s), sum_const_fun]
  have e4 : ∑ s, elim l (fun s => f s * g s) s = g' s0 * ∑ s, f s := by
    rw [hE, Finset.mul_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    show f s * g' s = g' s0 * f s
    rw [hc s]; ring
  have hne : ((Fintype.card D : ℝ) ^ T.card) ≠ 0 :=
    pow_ne_zero _ (Nat.cast_ne_zero.2 (Fintype.card_ne_zero))
  refine mul_left_cancel₀ hne ?_
  calc (Fintype.card D : ℝ) ^ T.card * ((Fintype.card D : ℝ) ^ Fintype.card ι * ∑ s, f s * g s)
      = (Fintype.card D : ℝ) ^ Fintype.card ι * ((Fintype.card D : ℝ) ^ T.card * ∑ s, f s * g s) := by ring
    _ = (Fintype.card D : ℝ) ^ Fintype.card ι * (g' s0 * ∑ s, f s) := by rw [← e1, e4]
    _ = ((Fintype.card D : ℝ) ^ Fintype.card ι * g' s0) * ∑ s, f s := by ring
    _ = ((Fintype.card D : ℝ) ^ T.card * ∑ s, g s) * ∑ s, f s := by rw [← e3, e2]
    _ = (Fintype.card D : ℝ) ^ T.card * ((∑ s, f s) * ∑ s, g s) := by ring

end Elim

/-! ### Networks (vertices and hyperedges) and the bucket-elimination step -/

section Network

variable {ι D : Type} [Fintype ι] [DecidableEq ι] [Fintype D] [DecidableEq D]

/-- A tensor network: finitely many hyperedges, each with a scope (a set of vertices) and a factor that only reads
its scope.  The weight is the product of all factors. -/
structure Net (ι D : Type) [Fintype ι] [DecidableEq ι] [Fintype D] [DecidableEq D] where
  E : Type
  [fin : Fintype E]
  scope : E → Finset ι
  fac : E → (ι → D) → ℝ
  dep : ∀ e, Depends (scope e) (fac e)

attribute [instance] Net.fin

namespace Net

/-- The represented weight `W(s) = ∏_e f_e(s)`. -/
def weight (N : Net ι D) : (ι → D) → ℝ := fun s => ∏ e : N.E, N.fac e s

/-- The hyperedges that contain the vertex `v`. -/
def bucket (N : Net ι D) (v : ι) : Finset N.E := Finset.univ.filter fun e => v ∈ N.scope e

/-- One bucket-elimination step: the bucket of `v` is replaced by a single message on the joint scope minus `v`. -/
noncomputable def elimVar (N : Net ι D) (v : ι) : Net ι D where
  E := Option {e : N.E // v ∉ N.scope e}
  fin := inferInstance
  scope := fun o => match o with
    | none => ((N.bucket v).biUnion N.scope).erase v
    | some e => N.scope e.1
  fac := fun o => match o with
    | none => sumOut v (fun s => ∏ e ∈ N.bucket v, N.fac e s)
    | some e => N.fac e.1
  dep := fun o => by
    cases o with
    | none => exact (Depends.prod (N.bucket v) N.scope N.fac fun e _ => N.dep e).sumOut v
    | some e => exact N.dep e.1

/-- **Message locality.** The network after eliminating `v` represents exactly `sumOut v W`. -/
theorem weight_elimVar (N : Net ι D) (v : ι) : (N.elimVar v).weight = sumOut v N.weight := by
  have hsplit : N.weight = fun x =>
      (∏ e ∈ Finset.univ.filter (fun e => v ∉ N.scope e), N.fac e x) * ∏ e ∈ N.bucket v, N.fac e x := by
    funext x
    unfold weight bucket
    rw [mul_comm, Finset.prod_filter_mul_prod_filter_not]
  have hind : Indep v (fun x => ∏ e ∈ Finset.univ.filter (fun e => v ∉ N.scope e), N.fac e x) := by
    intro x b
    refine Finset.prod_congr rfl fun e he => ?_
    exact (N.dep e).indep (Finset.mem_filter.1 he).2 x b
  rw [hsplit, sumOut_mul_of_indep _ hind]
  funext s
  simp only [weight, elimVar]
  rw [Fintype.prod_option, mul_comm]
  congr 1
  exact (Finset.prod_subtype (Finset.univ.filter (fun e => v ∉ N.scope e))
    (p := fun e => v ∉ N.scope e) (by simp) (fun e => N.fac e s)).symm

/-- Eliminate a list of vertices one after the other. -/
noncomputable def elimList : List ι → Net ι D → Net ι D
  | [], N => N
  | v :: l, N => elimList l (N.elimVar v)

theorem weight_elimList : ∀ (l : List ι) (N : Net ι D), (N.elimList l).weight = elim l N.weight
  | [], _ => rfl
  | v :: l, N => by
    show (elimList l (N.elimVar v)).weight = elim l (sumOut v N.weight)
    rw [weight_elimList l (N.elimVar v), weight_elimVar]

/-- **Contracting a network along any complete elimination order computes the partition function.** -/
theorem partition_function_net [Nonempty D] (N : Net ι D) (l : List ι) (hl : l.Nodup)
    (hcov : ∀ u, u ∈ l) (s0 : ι → D) : ∑ s, N.weight s = (N.elimList l).weight s0 := by
  rw [weight_elimList]
  exact sum_eq_elim l hl hcov N.weight s0

/-- Two complete orders give the same final value (and the same function at every intermediate point). -/
theorem weight_elimList_perm (N : Net ι D) {l₁ l₂ : List ι} (h : l₁.Perm l₂) :
    (N.elimList l₁).weight = (N.elimList l₂).weight := by
  rw [weight_elimList, weight_elimList]
  exact elim_perm h _

end Net

end Network

/-! ### The vortex-link encoding as a tensor network -/

section Link

open VortexComplexity

variable {n m : ℕ}

/-- Spin of a Boolean orientation. -/
def spinOf (b : Bool) : ℤ := if b then 1 else -1

/-- Integer spin pattern of a Boolean configuration. -/
def cfgSpin (c : Rings n m → Bool) : Rings n m → ℤ := fun i => spinOf (c i)

theorem cfgSpin_isSpin (c : Rings n m → Bool) : IsSpin (cfgSpin c) := by
  intro i
  unfold cfgSpin spinOf
  split_ifs <;> simp

/-- The factor of clause `j`: `exp(-2β · gadget)`, a function of the five rings `ref, x_a, x_b, x_c, anc_j`. -/
noncomputable def clauseFactor (F : Formula n m) (β : ℝ) (j : Fin m) (c : Rings n m → Bool) : ℝ :=
  Real.exp (-(β * ((2 * gadget (litSpin F (cfgSpin c) j 0) (litSpin F (cfgSpin c) j 1)
    (litSpin F (cfgSpin c) j 2) (ancSpin (cfgSpin c) j) : ℤ) : ℝ)))

def clauseScope (F : Formula n m) (j : Fin m) : Finset (Rings n m) :=
  {refR, varR (F j 0).var, varR (F j 1).var, varR (F j 2).var, ancR j}

theorem clauseFactor_depends (F : Formula n m) (β : ℝ) (j : Fin m) :
    Depends (clauseScope F j) (clauseFactor F β j) := by
  intro c c' h
  have href : refR ∈ clauseScope F j := by simp [clauseScope]
  have hanc : ancR j ∈ clauseScope F j := by simp [clauseScope]
  have hk : ∀ k : Fin 3, varR (F j k).var ∈ clauseScope F j := by
    intro k; fin_cases k <;> simp [clauseScope]
  have hlit : ∀ k, litSpin F (cfgSpin c) j k = litSpin F (cfgSpin c') j k := fun k => by
    simp only [litSpin, cfgSpin]
    rw [h _ (hk k), h refR href]
  have hancS : ancSpin (cfgSpin c) j = ancSpin (cfgSpin c') j := by
    simp only [ancSpin, cfgSpin]
    rw [h _ hanc, h refR href]
  unfold clauseFactor
  rw [hlit 0, hlit 1, hlit 2, hancS]

/-- The tensor network of the encoded link: one hyperedge per clause. -/
noncomputable def encodeNet (F : Formula n m) (β : ℝ) : Net (Rings n m) Bool where
  E := Fin m
  scope := clauseScope F
  fac := clauseFactor F β
  dep := clauseFactor_depends F β

/-- **The Boltzmann weight of the link is the network weight**: `exp(-β·Q(s)) = ∏_j f_j(s)`. -/
theorem exp_neg_quad_eq_weight (F : Formula n m) (β : ℝ) (c : Rings n m → Bool) :
    Real.exp (-(β * (quad (encode F) (cfgSpin c) : ℝ))) = (encodeNet F β).weight c := by
  have hr : cfgSpin c refR = 1 ∨ cfgSpin c refR = -1 := cfgSpin_isSpin c refR
  rw [quad_encode F (cfgSpin c) hr]
  have h1 : (((2 * ∑ j, gadget (litSpin F (cfgSpin c) j 0) (litSpin F (cfgSpin c) j 1)
      (litSpin F (cfgSpin c) j 2) (ancSpin (cfgSpin c) j) : ℤ)) : ℝ) =
      ∑ j, (((2 * gadget (litSpin F (cfgSpin c) j 0) (litSpin F (cfgSpin c) j 1)
        (litSpin F (cfgSpin c) j 2) (ancSpin (cfgSpin c) j) : ℤ)) : ℝ) := by
    rw [Finset.mul_sum]; push_cast; rfl
  rw [h1, Finset.mul_sum, ← Finset.sum_neg_distrib, Real.exp_sum]
  rfl

/-- **Partition function of the vortex link = value of any complete bucket-elimination sequence.** -/
theorem partition_function_encode (F : Formula n m) (β : ℝ) (l : List (Rings n m)) (hl : l.Nodup)
    (hcov : ∀ u, u ∈ l) (s0 : Rings n m → Bool) :
    ∑ c : Rings n m → Bool, Real.exp (-(β * (quad (encode F) (cfgSpin c) : ℝ))) =
      ((encodeNet F β).elimList l).weight s0 := by
  simp only [exp_neg_quad_eq_weight]
  exact Net.partition_function_net _ l hl hcov s0

/-- Every term is positive, so `Z > 0`, and in particular the contraction value is never zero. -/
theorem partition_function_pos (F : Formula n m) (β : ℝ) :
    0 < ∑ c : Rings n m → Bool, Real.exp (-(β * (quad (encode F) (cfgSpin c) : ℝ))) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

end Link

end VortexTensor

#print axioms VortexTensor.elim_perm
#print axioms VortexTensor.sum_elim
#print axioms VortexTensor.sum_eq_elim
#print axioms VortexTensor.factorization
#print axioms VortexTensor.Net.weight_elimVar
#print axioms VortexTensor.Net.partition_function_net
#print axioms VortexTensor.exp_neg_quad_eq_weight
#print axioms VortexTensor.partition_function_encode
