import Proofs.VortexTensor

/-!
# Self-consistent teleportation (Deutsch–Novikov fixed point) and the "grandfather paradox"

Companion to `experiments/ctc_vortex.py` (§17 of `RESULTS.md`).  A configuration is a Boolean orientation of every
ring (`Cfg n m = Rings n m → Bool`, `cfgSpin` turns it into ±1 spins).  The **paradox-protected teleport** is

  `TeleportOp pick F c = c`                       if `Q(c) = -4m`   (no paradox: self-consistent),
  `TeleportOp pick F c = c` with ring `pick c` inverted   otherwise  (paradox: forced shift),

where `pick : Cfg → Ring` is *any* choice of the ring to invert (the most stressed one, a random one, …).  Proved, no `sorry`:

* `teleport_fixed_iff` — `T c = c ↔ Q(c) = -4m` (a paradox always moves the state: `teleport_ne_of_paradox`);
  `paradox_iff` — "paradox" is exactly `Q(c) > -4m`, because `-4m` is the global lower bound.
* **`fixed_point_iff_sat`** — `T` has a fixed point iff the formula is satisfiable, and every fixed point decodes to a
  satisfying assignment (`fixed_point_sound`).  Hence *no false state passes the paradox filter*.
* **`paradox_cycle_of_unsat`** — if `F` is unsatisfiable, `T` has no fixed point and **every** trajectory enters a cycle
  of length `≥ 2` within `2^K` steps (`K = n + m + 1` rings): the grandfather paradox is a nontrivial cycle.
* `orbit_fixed_or_cycle` — for *every* formula and start, within `2^K` steps the orbit either sits on a solution or on
  a nontrivial cycle.

**What is not claimed.**  Nothing here says the dynamics *finds* a solution when one exists (the orbit may fall into a
cycle that avoids the solutions), nor that it is fast: the bound `2^K` is the trivial pigeonhole bound, and
the fixed-point filter is exactly the `Q = -4m` test, i.e. the NP check itself.  The theorem is that the filter is
*sound and complete*, not that the search is cheap.
-/

set_option linter.unusedSectionVars false

namespace VortexCTC

open VortexComplexity VortexTensor

variable {n m : ℕ}

/-- Orientation of every ring. -/
abbrev Cfg (n m : ℕ) := Rings n m → Bool

/-- Invert ring `i`. -/
def flipAt (c : Cfg n m) (i : Rings n m) : Cfg n m := Function.update c i (!c i)

/-- The paradox-protected teleport. -/
def TeleportOp (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m) : Cfg n m :=
  if quad (encode F) (cfgSpin c) = -4 * (m : ℤ) then c else flipAt c (pick c)

theorem flipAt_ne (c : Cfg n m) (i : Rings n m) : flipAt c i ≠ c := by
  intro h
  have := congrFun h i
  simp only [flipAt, Function.update_self] at this
  cases hc : c i <;> simp_all

/-- On spins the shift is "invert the ring": `s i ↦ -s i`. -/
theorem cfgSpin_flipAt (c : Cfg n m) (i : Rings n m) :
    cfgSpin (flipAt c i) = Function.update (cfgSpin c) i (-(cfgSpin c i)) := by
  funext j
  by_cases h : j = i
  · subst h
    cases hc : c j <;> simp [cfgSpin, spinOf, flipAt, hc]
  · simp [cfgSpin, flipAt, Function.update_of_ne h]

theorem teleport_ne_of_paradox (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m)
    (h : quad (encode F) (cfgSpin c) ≠ -4 * (m : ℤ)) : TeleportOp pick F c ≠ c := by
  unfold TeleportOp
  rw [if_neg h]
  exact flipAt_ne c _

theorem teleport_of_ground (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m)
    (h : quad (encode F) (cfgSpin c) = -4 * (m : ℤ)) : TeleportOp pick F c = c := by
  unfold TeleportOp
  rw [if_pos h]

/-- **Fixed points of the teleport are exactly the ground states.** -/
theorem teleport_fixed_iff (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m) :
    TeleportOp pick F c = c ↔ quad (encode F) (cfgSpin c) = -4 * (m : ℤ) :=
  ⟨fun h => by_contra fun hn => teleport_ne_of_paradox pick F c hn h, teleport_of_ground pick F c⟩

/-- A "paradox" (`Q ≠ -4m`) is exactly `Q > -4m`. -/
theorem paradox_iff (F : Formula n m) (c : Cfg n m) :
    quad (encode F) (cfgSpin c) ≠ -4 * (m : ℤ) ↔ -4 * (m : ℤ) < quad (encode F) (cfgSpin c) :=
  ⟨fun h => lt_of_le_of_ne (quad_encode_ge F _ (cfgSpin_isSpin c)) (Ne.symm h),
    fun h => ne_of_gt h⟩

/-- Assignment read off a configuration: `x_i = s_i · s_0`. -/
def decode (c : Cfg n m) : Fin n → ℤ := fun i => cfgSpin c (varR i) * cfgSpin c refR

/-- A ground state decodes to a satisfying assignment (the filter lets no false state through). -/
theorem ground_decode_sat (F : Formula n m) (c : Cfg n m)
    (hq : quad (encode F) (cfgSpin c) = -4 * (m : ℤ)) : Sat F (decode c) := by
  have hs : IsSpin (cfgSpin c) := cfgSpin_isSpin c
  set s := cfgSpin c with hsdef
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
    · exact absurd (by simpa [decode, litSpin, mul_assoc, hsdef] using h) h1
    · exact h
  have hu := gadget_unsat (ancSpin s j) (ancSpin_pm s hs j)
  rw [hall 0, hall 1, hall 2] at hj
  linarith

theorem exists_cfg_of_spin (s : Rings n m → ℤ) (hs : IsSpin s) : ∃ c : Cfg n m, cfgSpin c = s := by
  refine ⟨fun i => decide (s i = 1), ?_⟩
  funext i
  rcases hs i with h | h
  · simp [cfgSpin, spinOf, h]
  · simp [cfgSpin, spinOf, h]

/-- **No false fixed point:** every fixed point of the teleport decodes to a solution. -/
theorem fixed_point_sound (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m)
    (h : TeleportOp pick F c = c) : Sat F (decode c) :=
  ground_decode_sat F c ((teleport_fixed_iff pick F c).1 h)

/-- **Theorem (no paradox ⇔ satisfiable).**  The teleport has a self-consistent state iff `F` is satisfiable. -/
theorem fixed_point_iff_sat (pick : Cfg n m → Rings n m) (F : Formula n m) :
    (∃ c, TeleportOp pick F c = c) ↔ ∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x := by
  constructor
  · rintro ⟨c, hc⟩
    exact ⟨decode c, fun i => pm_mul (cfgSpin_isSpin c _) (cfgSpin_isSpin c _), fixed_point_sound pick F c hc⟩
  · intro h
    obtain ⟨s, hs, hq⟩ := (sat_iff_ground F).1 h
    obtain ⟨c, rfl⟩ := exists_cfg_of_spin s hs
    exact ⟨c, teleport_of_ground pick F c hq⟩

/-- Ground states are absorbing. -/
theorem iterate_of_fixed (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m)
    (h : TeleportOp pick F c = c) (k : ℕ) : (TeleportOp pick F)^[k] c = c :=
  Function.iterate_fixed h k

section Dynamics

variable [DecidableEq (Rings n m)]

/-- Number of configurations: `2^K`, `K = n + m + 1` rings. -/
theorem card_cfg : Fintype.card (Cfg n m) = 2 ^ Fintype.card (Rings n m) := by
  simp [Fintype.card_fun]

/-- **Every orbit is a solution or a nontrivial cycle.**  Within `2^K` steps. -/
theorem orbit_fixed_or_cycle (pick : Cfg n m → Rings n m) (F : Formula n m) (c : Cfg n m) :
    (∃ i ≤ 2 ^ Fintype.card (Rings n m),
        quad (encode F) (cfgSpin ((TeleportOp pick F)^[i] c)) = -4 * (m : ℤ)) ∨
    (∃ i j, i < j ∧ j ≤ 2 ^ Fintype.card (Rings n m) ∧ 2 ≤ j - i ∧
        (TeleportOp pick F)^[i] c = (TeleportOp pick F)^[j] c) := by
  set T := TeleportOp pick F with hT
  set N := 2 ^ Fintype.card (Rings n m) with hN
  have hcard : Fintype.card (Cfg n m) < Fintype.card (Fin (N + 1)) := by
    rw [card_cfg, Fintype.card_fin]; omega
  obtain ⟨x, y, hxy, hf⟩ := Fintype.exists_ne_map_eq_of_card_lt (fun k : Fin (N + 1) => T^[k.val] c) hcard
  have hf : T^[x.val] c = T^[y.val] c := hf
  have key : ∀ i j : ℕ, i < j → j ≤ N → T^[i] c = T^[j] c →
      (∃ i ≤ N, quad (encode F) (cfgSpin (T^[i] c)) = -4 * (m : ℤ)) ∨
      (∃ i j, i < j ∧ j ≤ N ∧ 2 ≤ j - i ∧ T^[i] c = T^[j] c) := by
    intro i j hij hjN h
    by_cases hd : j - i = 1
    · left
      refine ⟨i, by omega, ?_⟩
      have hj : j = i + 1 := by omega
      subst hj
      have : T (T^[i] c) = T^[i] c := by
        rw [← Function.iterate_succ_apply' T i c]; exact h.symm
      exact (teleport_fixed_iff pick F _).1 this
    · right
      exact ⟨i, j, hij, hjN, by omega, h⟩
  have hx := x.isLt
  have hy := y.isLt
  rcases lt_or_gt_of_ne (fun h : x.val = y.val => hxy (Fin.ext h)) with h | h
  · exact key x.val y.val h (by omega) hf
  · exact key y.val x.val h (by omega) hf.symm

/-- **Grandfather paradox theorem.**  If `F` is unsatisfiable the teleport has no fixed point and every trajectory
enters, within `2^K` steps, a cycle of length at least `2`. -/
theorem paradox_cycle_of_unsat (pick : Cfg n m → Rings n m) (F : Formula n m)
    (hF : ¬ ∃ x : Fin n → ℤ, IsSpin x ∧ Sat F x) (c : Cfg n m) :
    (∀ d, TeleportOp pick F d ≠ d) ∧
    ∃ i j, i < j ∧ j ≤ 2 ^ Fintype.card (Rings n m) ∧ 2 ≤ j - i ∧
      (TeleportOp pick F)^[i] c = (TeleportOp pick F)^[j] c ∧
      (TeleportOp pick F)^[j - i] ((TeleportOp pick F)^[i] c) = (TeleportOp pick F)^[i] c := by
  have hno : ∀ d, TeleportOp pick F d ≠ d := fun d hd => hF ((fixed_point_iff_sat pick F).1 ⟨d, hd⟩)
  refine ⟨hno, ?_⟩
  rcases orbit_fixed_or_cycle pick F c with ⟨i, _, hq⟩ | ⟨i, j, hij, hjN, h2, he⟩
  · exact absurd ((teleport_fixed_iff pick F _).2 hq) (hno _)
  · refine ⟨i, j, hij, hjN, h2, he, ?_⟩
    rw [← Function.iterate_add_apply, Nat.sub_add_cancel hij.le]
    exact he.symm

end Dynamics

end VortexCTC

#print axioms VortexCTC.teleport_fixed_iff
#print axioms VortexCTC.ground_decode_sat
#print axioms VortexCTC.fixed_point_iff_sat
#print axioms VortexCTC.orbit_fixed_or_cycle
#print axioms VortexCTC.paradox_cycle_of_unsat
