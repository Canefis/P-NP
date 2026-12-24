import Proofs.VortexCTC

/-!
# Incremental `walk`: clause counters = helicity gap

Companion to `experiments/evolve_walk.py` (§18 of `RESULTS.md`).  The focused random walk works on the `n` variable
rings only; the clause-ancilla rings are *instantly* re-optimised (`lift`, the best response of every ancilla).  We prove,
without `sorry`:

* `lift_ancilla_optimal` — the best-response lift minimises the helicity form over all ancilla orientations;
* **`unsat_count_eq_energy_gap`** — `Q(lift x) + 4m = 8 · u(x)`, `u` = number of violated clauses;
* `nsat_walkStep` / `nsat_walkStep_of_not_mem` — the incremental counter update of one flip `walkStep x v`: only the
  clauses that contain `v` change, by the number of their literals that become true minus those that become false;
* **`unsat_walkStep`**, `helicity_walkStep` — `u(x') + #make = u(x) + #break` and
  `Q(lift x') − Q(lift x) = 8 (#break − #make)`, with `break`/`make` = clauses whose counter goes `> 0 → 0` / `0 → > 0`;
* **`walk_hybrid_sound`** — any composition of single flips (also tabu-filtered), chains of flips and arbitrary
  "hints" (GNN suggestion, restart) that stops at `u(x) = 0` has `Q(lift x) = -4m` and `Sat F x`.

**What is not claimed.**  Nothing about how fast the walk reaches `u = 0` or whether it does (the heuristic part is
the choice of the flip, which every statement here quantifies over); the soundness theorem is a property of the
*filter* `u = 0`, i.e. the SAT check itself.
-/

set_option linter.unusedSectionVars false

namespace VortexWalk

open VortexComplexity Classical

variable {n m : ℕ}

/-- Value `±1` of the `k`-th literal of clause `j` (`= 1` iff the literal is true). -/
def litVal (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) (k : Fin 3) : ℤ := (F j k).sgn * x (F j k).var

/-- Number of true literals of clause `j` (the clause counter). -/
def nsat (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) : ℕ :=
  (Finset.univ.filter (fun k : Fin 3 => litVal F x j k = 1)).card

/-- Violated clauses. -/
def unsatSet (F : Formula n m) (x : Fin n → ℤ) : Finset (Fin m) :=
  Finset.univ.filter (fun j => nsat F x j = 0)

/-- Number of violated clauses `u(x)`. -/
def unsatCount (F : Formula n m) (x : Fin n → ℤ) : ℕ := (unsatSet F x).card

/-- Best response of the ancilla of clause `j`: `+1` iff all three literals are true. -/
def ancBest (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) : ℤ :=
  if litVal F x j 0 + litVal F x j 1 + litVal F x j 2 = 3 then 1 else -1

/-- Ring configuration of an assignment with every ancilla at its best response (reference ring `+1`). -/
def lift (F : Formula n m) (x : Fin n → ℤ) : Rings n m → ℤ := fun r =>
  match r with
  | none => 1
  | some (Sum.inl i) => x i
  | some (Sum.inr j) => ancBest F x j

/-- One flip of variable `v`. -/
def walkStep (x : Fin n → ℤ) (v : Fin n) : Fin n → ℤ := Function.update x v (-(x v))

/-! ### Gadget values -/

theorem gadget_best (a b c : ℤ) (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1) (hc : c = 1 ∨ c = -1) :
    gadget a b c (if a + b + c = 3 then 1 else -1) = if (a = -1 ∧ b = -1 ∧ c = -1) then 2 else -2 := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;> norm_num [gadget]

theorem gadget_best_le (a b c w : ℤ) (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1) (hc : c = 1 ∨ c = -1)
    (hw : w = 1 ∨ w = -1) : gadget a b c (if a + b + c = 3 then 1 else -1) ≤ gadget a b c w := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;>
    rcases hw with rfl | rfl <;> norm_num [gadget]

/-! ### Basic facts -/

theorem litVal_pm (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) (j : Fin m) (k : Fin 3) :
    litVal F x j k = 1 ∨ litVal F x j k = -1 := pm_mul (F j k).hsgn (hx _)

theorem isSpin_lift (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) : IsSpin (lift F x) := by
  intro r
  rcases r with _ | i | j
  · exact Or.inl rfl
  · exact hx i
  · show ancBest F x j = 1 ∨ ancBest F x j = -1
    unfold ancBest
    split_ifs <;> simp

theorem isSpin_walkStep {x : Fin n → ℤ} (hx : IsSpin x) (v : Fin n) : IsSpin (walkStep x v) :=
  isSpin_update hx v

theorem nsat_eq_zero_iff (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) :
    nsat F x j = 0 ↔ ∀ k, litVal F x j k ≠ 1 := by
  unfold nsat
  rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  simp

theorem nsat_eq_zero_iff_neg (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) (j : Fin m) :
    nsat F x j = 0 ↔ litVal F x j 0 = -1 ∧ litVal F x j 1 = -1 ∧ litVal F x j 2 = -1 := by
  rw [nsat_eq_zero_iff]
  constructor
  · intro h
    refine ⟨?_, ?_, ?_⟩ <;>
      first
        | exact (litVal_pm F hx j _).resolve_left (h _)
  · rintro ⟨h0, h1, h2⟩ k
    fin_cases k <;> simp [h0, h1, h2]

theorem sat_iff_nsat (F : Formula n m) (x : Fin n → ℤ) :
    Sat F x ↔ ∀ j, nsat F x j ≠ 0 := by
  unfold Sat
  refine forall_congr' fun j => ?_
  rw [Ne, nsat_eq_zero_iff]
  push_neg
  rfl

theorem sat_iff_unsat_zero (F : Formula n m) (x : Fin n → ℤ) :
    Sat F x ↔ unsatCount F x = 0 := by
  rw [sat_iff_nsat, unsatCount, Finset.card_eq_zero]
  unfold unsatSet
  rw [Finset.filter_eq_empty_iff]
  simp

/-! ### Helicity = clause count -/

theorem litSpin_lift (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) (k : Fin 3) :
    litSpin F (lift F x) j k = litVal F x j k := by
  simp [litSpin, litVal, lift, varR, refR]

theorem ancSpin_lift (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) :
    ancSpin (lift F x) j = ancBest F x j := by
  simp [ancSpin, lift, ancR, refR]

theorem gadget_lift (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) (j : Fin m) :
    gadget (litSpin F (lift F x) j 0) (litSpin F (lift F x) j 1) (litSpin F (lift F x) j 2) (ancSpin (lift F x) j)
      = -2 + 4 * (if nsat F x j = 0 then 1 else 0) := by
  rw [litSpin_lift, litSpin_lift, litSpin_lift, ancSpin_lift]
  unfold ancBest
  rw [gadget_best _ _ _ (litVal_pm F hx j 0) (litVal_pm F hx j 1) (litVal_pm F hx j 2)]
  by_cases h : nsat F x j = 0
  · rw [(nsat_eq_zero_iff_neg F hx j).1 h |> fun h' => if_pos h', if_pos h]
    norm_num
  · have h' : ¬ (litVal F x j 0 = -1 ∧ litVal F x j 1 = -1 ∧ litVal F x j 2 = -1) :=
      fun hh => h ((nsat_eq_zero_iff_neg F hx j).2 hh)
    rw [if_neg h', if_neg h]
    norm_num

/-- **Counter = helicity.**  After the ancillas best respond, `Q + 4m = 8 u`: the gap of the helicity form over its
global minimum is exactly eight times the number of violated clauses. -/
theorem unsat_count_eq_energy_gap (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) :
    quad (encode F) (lift F x) + 4 * (m : ℤ) = 8 * (unsatCount F x : ℤ) := by
  have hs := isSpin_lift F hx
  rw [quad_encode F _ (hs refR)]
  rw [Finset.sum_congr rfl (fun j _ => gadget_lift F hx j)]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hc : (∑ j : Fin m, (if nsat F x j = 0 then (1 : ℤ) else 0)) = (unsatCount F x : ℤ) := by
    unfold unsatCount unsatSet
    rw [Finset.card_filter]
    push_cast
    rfl
  rw [hc]
  ring

/-- The ancilla best response is a true minimiser over every ancilla orientation. -/
theorem lift_ancilla_optimal (F : Formula n m) {s : Rings n m → ℤ} (hs : IsSpin s) (href : s refR = 1) :
    quad (encode F) (lift F (fun i => s (varR i))) ≤ quad (encode F) s := by
  set x : Fin n → ℤ := fun i => s (varR i) with hxdef
  have hx : IsSpin x := fun i => hs _
  rw [quad_encode F _ ((isSpin_lift F hx) refR), quad_encode F s (hs refR)]
  have : ∀ j ∈ (Finset.univ : Finset (Fin m)),
      gadget (litSpin F (lift F x) j 0) (litSpin F (lift F x) j 1) (litSpin F (lift F x) j 2) (ancSpin (lift F x) j)
        ≤ gadget (litSpin F s j 0) (litSpin F s j 1) (litSpin F s j 2) (ancSpin s j) := by
    intro j _
    have e : ∀ k, litSpin F s j k = litVal F x j k := by
      intro k; simp [litSpin, litVal, hxdef, href]
    rw [litSpin_lift, litSpin_lift, litSpin_lift, ancSpin_lift, e, e, e]
    unfold ancBest
    exact gadget_best_le _ _ _ _ (litVal_pm F hx j 0) (litVal_pm F hx j 1) (litVal_pm F hx j 2) (ancSpin_pm s hs j)
  have := Finset.sum_le_sum this
  linarith

/-- Zero violated clauses ⇔ ground state of the lifted configuration ⇔ satisfying assignment. -/
theorem unsat_zero_iff_ground (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) :
    unsatCount F x = 0 ↔ quad (encode F) (lift F x) = -4 * (m : ℤ) := by
  have h := unsat_count_eq_energy_gap F hx
  constructor
  · intro h0
    rw [h0] at h
    simp at h
    linarith
  · intro hq
    rw [hq] at h
    have : (8 : ℤ) * (unsatCount F x : ℤ) = 0 := by linarith
    have : (unsatCount F x : ℤ) = 0 := by linarith
    exact_mod_cast this

/-! ### Incremental update of one flip -/

/-- Change of the counter of clause `j` contributed by position `k` when `v` is flipped. -/
def posDelta (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) (j : Fin m) (k : Fin 3) : ℤ :=
  if (F j k).var = v then
    (if (F j k).sgn * (-(x v)) = 1 then 1 else 0) - (if (F j k).sgn * x v = 1 then 1 else 0)
  else 0

/-- Counter change of clause `j`. -/
def delta (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) (j : Fin m) : ℤ := ∑ k, posDelta F x v j k

theorem nsat_cast (F : Formula n m) (x : Fin n → ℤ) (j : Fin m) :
    (nsat F x j : ℤ) = ∑ k : Fin 3, (if litVal F x j k = 1 then 1 else 0) := by
  unfold nsat
  rw [Finset.card_filter]
  push_cast
  rfl

/-- **Incremental counter update.** -/
theorem nsat_walkStep (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) (j : Fin m) :
    (nsat F (walkStep x v) j : ℤ) = nsat F x j + delta F x v j := by
  rw [nsat_cast, nsat_cast, delta, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  unfold litVal posDelta walkStep
  by_cases h : (F j k).var = v
  · rw [if_pos h, h, Function.update_self]
    ring
  · rw [if_neg h, Function.update_of_ne h]
    ring

/-- Clauses that do not contain `v` keep their counter. -/
theorem nsat_walkStep_of_not_mem (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) (j : Fin m)
    (h : ∀ k, (F j k).var ≠ v) : nsat F (walkStep x v) j = nsat F x j := by
  have : delta F x v j = 0 := by
    unfold delta posDelta
    exact Finset.sum_eq_zero fun k _ => by rw [if_neg (h k)]
  have h2 := nsat_walkStep F x v j
  rw [this] at h2
  exact_mod_cast h2

/-- Clauses whose counter goes `> 0 → 0` (broken by the flip). -/
def breakSet (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) : Finset (Fin m) :=
  Finset.univ.filter (fun j => nsat F x j ≠ 0 ∧ nsat F (walkStep x v) j = 0)

/-- Clauses whose counter goes `0 → > 0` (made true by the flip). -/
def makeSet (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) : Finset (Fin m) :=
  Finset.univ.filter (fun j => nsat F x j = 0 ∧ nsat F (walkStep x v) j ≠ 0)

theorem breakSet_sub (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) :
    breakSet F x v ⊆ Finset.univ.filter (fun j => ∃ k, (F j k).var = v) := by
  intro j hj
  simp only [breakSet, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
  by_contra hno
  push_neg at hno
  exact hj.1 (by rw [← nsat_walkStep_of_not_mem F x v j hno]; exact hj.2)

theorem makeSet_sub (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) :
    makeSet F x v ⊆ Finset.univ.filter (fun j => ∃ k, (F j k).var = v) := by
  intro j hj
  simp only [makeSet, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
  by_contra hno
  push_neg at hno
  exact hj.2 (by rw [nsat_walkStep_of_not_mem F x v j hno]; exact hj.1)

/-- **Incremental update of the violated-clause count:** `u' = u + #break − #make`. -/
theorem unsat_walkStep (F : Formula n m) (x : Fin n → ℤ) (v : Fin n) :
    (unsatCount F (walkStep x v) : ℤ) + (makeSet F x v).card = unsatCount F x + (breakSet F x v).card := by
  have key : ∀ j : Fin m,
      ((if nsat F (walkStep x v) j = 0 then (1 : ℤ) else 0)) + (if j ∈ makeSet F x v then 1 else 0)
        = (if nsat F x j = 0 then 1 else 0) + (if j ∈ breakSet F x v then 1 else 0) := by
    intro j
    simp only [makeSet, breakSet, Finset.mem_filter, Finset.mem_univ, true_and]
    by_cases h1 : nsat F x j = 0 <;> by_cases h2 : nsat F (walkStep x v) j = 0 <;> simp [h1, h2]
  have hs := Finset.sum_congr (rfl : (Finset.univ : Finset (Fin m)) = Finset.univ) (fun j _ => key j)
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib] at hs
  have c1 : ∀ (p : Finset (Fin m)), (∑ j : Fin m, (if j ∈ p then (1 : ℤ) else 0)) = (p.card : ℤ) := by
    intro p
    rw [Finset.sum_boole]
    simp
  have c2 : ∀ y : Fin n → ℤ, (∑ j : Fin m, (if nsat F y j = 0 then (1 : ℤ) else 0)) = (unsatCount F y : ℤ) := by
    intro y
    unfold unsatCount unsatSet
    rw [Finset.card_filter]
    push_cast
    rfl
  rw [c2, c1, c2, c1] at hs
  exact hs

/-- **Incremental update of the helicity** (ancillas re-optimised instantly): `ΔQ = 8 (#break − #make)`. -/
theorem helicity_walkStep (F : Formula n m) {x : Fin n → ℤ} (hx : IsSpin x) (v : Fin n) :
    quad (encode F) (lift F (walkStep x v)) - quad (encode F) (lift F x)
      = 8 * ((breakSet F x v).card - (makeSet F x v).card : ℤ) := by
  have h1 := unsat_count_eq_energy_gap F hx
  have h2 := unsat_count_eq_energy_gap F (isSpin_walkStep hx v)
  have h3 := unsat_walkStep F x v
  linarith

/-! ### Soundness of hybrids -/

/-- Flip a list of variables in turn (a vortex chain). -/
def flipList (x : Fin n → ℤ) : List (Fin n) → (Fin n → ℤ)
  | [] => x
  | v :: vs => flipList (walkStep x v) vs

theorem isSpin_flipList {x : Fin n → ℤ} (hx : IsSpin x) (vs : List (Fin n)) : IsSpin (flipList x vs) := by
  induction vs generalizing x with
  | nil => exact hx
  | cons v vs ih => exact ih (isSpin_walkStep hx v)

/-- Moves of the hybrid solver. -/
inductive Move (F : Formula n m) : (Fin n → ℤ) → (Fin n → ℤ) → Prop
  | flip (x : Fin n → ℤ) (v : Fin n) : Move F x (walkStep x v)
  | tabu (x : Fin n → ℤ) (v : Fin n) (recent : List (Fin n)) (_h : v ∉ recent ∨ unsatCount F (walkStep x v) < unsatCount F x) :
      Move F x (walkStep x v)
  | chain (x : Fin n → ℤ) (vs : List (Fin n)) : Move F x (flipList x vs)
  | hint (x y : Fin n → ℤ) (hy : IsSpin y) : Move F x y

theorem move_spin {F : Formula n m} {x y : Fin n → ℤ} (h : Move F x y) (hx : IsSpin x) : IsSpin y := by
  cases h with
  | flip v => exact isSpin_walkStep hx v
  | tabu v _ _ => exact isSpin_walkStep hx v
  | chain vs => exact isSpin_flipList hx vs
  | hint _ hy => exact hy

/-- **Soundness of every hybrid.**  Any composition of walk steps, tabu-filtered steps, vortex chains and arbitrary
hints (GNN suggestion, restart) starting from a spin assignment stays a spin assignment, and a state with `u(x) = 0`
satisfies `Q(lift x) = -4m` and `Sat F x`. -/
theorem walk_hybrid_sound (F : Formula n m) {x₀ x : Fin n → ℤ} (h0 : IsSpin x₀)
    (hreach : Relation.ReflTransGen (Move F) x₀ x) :
    IsSpin x ∧ (unsatCount F x = 0 → quad (encode F) (lift F x) = -4 * (m : ℤ) ∧ Sat F x) := by
  have hx : IsSpin x := by
    induction hreach with
    | refl => exact h0
    | tail _ hs ih => exact move_spin hs ih
  refine ⟨hx, fun hu => ⟨(unsat_zero_iff_ground F hx).1 hu, (sat_iff_unsat_zero F x).2 hu⟩⟩

/-- Converse: every satisfying assignment is a state with `u = 0` (the filter loses no solution). -/
theorem walk_complete (F : Formula n m) {x : Fin n → ℤ} (hsat : Sat F x) : unsatCount F x = 0 :=
  (sat_iff_unsat_zero F x).1 hsat

end VortexWalk

#print axioms VortexWalk.unsat_count_eq_energy_gap
#print axioms VortexWalk.lift_ancilla_optimal
#print axioms VortexWalk.unsat_walkStep
#print axioms VortexWalk.helicity_walkStep
#print axioms VortexWalk.walk_hybrid_sound
