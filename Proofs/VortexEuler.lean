import Mathlib

/-!
# Euler–Arnold systems: first integrals of the conservative flow

Companion to `experiments/euler_vortex.py`.  A finite-dimensional ideal-fluid model is the
*Euler–Arnold system* `ẋ_i = ∑_{j,k} C_ijk x_j x_k` (a hydrodynamic top, a Waleffe triad, a network of
triads).  We prove (no `sorry`):

* `weighted_deriv_of_field`: along any solution, `d/dt ∑ c_i x_i² = 2 ∑ c_i x_i ẋ_i`;
* **`energy_conserved`**: if `C_ijk = −C_jik` (antisymmetric structure constants), then
  `E = ∑ x_i²` is constant;
* **`weighted_conserved`**, `weighted_conserved_cyclic`: `H_c = ∑ c_i x_i²` is a first integral as soon as
  `c_i C_ijk + c_j C_jik = 0` (resp. the cyclic sum `c_i C_ijk + c_j C_jki + c_k C_kij` vanishes);
* `triad_weighted_conserved`, `waleffe_energy`, `waleffe_helicity`: a network of triads
  `ẋ_a = (d_b − d_c) x_b x_c, ẋ_b = (d_c − d_a) x_c x_a, ẋ_c = (d_a − d_b) x_a x_b` (any family of
  triads, repeated variables allowed) conserves `E = ∑ x²` **and** the helicity `H = ∑ d_v x_v²`;
* `field_diag_const`, `field_diag_hasDerivAt`: without self-coupling the flow is divergence-free
  (`∂_i F_i = 0`), hence volume-preserving (Liouville) — no sinks, no dissipative traps;
* `selector_conserves_energy`: the tangential gradient selector `−ε (g − (x·g / x·x) x)` does not change `E`;
* `lin_conserved`: the linking quadratic form `xᵀ L x` is conserved by `ẋ = A x` when `Aᵀ L + L A = 0`;
* Brockett double-bracket flow `Ḣ = [H,[H,N]]`: `trace_pow_comm_zero` (`tr(Hᵏ [H,B]) = 0` for all `k`),
  `brockett_trace_conserved`, `brockett_frobenius_conserved` (spectral invariants `tr H`, `tr H²`),
  `brockett_objective_monotone` (`tr(HN)` is non-decreasing: the flow diagonalizes), `trace_sq_conj`
  (orthogonal conjugation preserves `tr H²`).
-/

set_option linter.unusedSectionVars false

namespace VortexEuler

open Finset Matrix

/-! ## 1. Euler–Arnold systems -/

section EulerArnold

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The Euler–Arnold vector field `F_i(x) = ∑_{j,k} C_ijk x_j x_k`. -/
def field (C : ι → ι → ι → ℝ) (x : ι → ℝ) (i : ι) : ℝ := ∑ j, ∑ k, C i j k * x j * x k

/-- Weighted quadratic form `∑ c_i x_i²` (`c = 1`: energy). -/
def wquad (c : ι → ℝ) (x : ι → ℝ) : ℝ := ∑ i, c i * x i ^ 2

/-- Cubic form that appears in the time derivative of `wquad`. -/
def cubic (c : ι → ℝ) (C : ι → ι → ι → ℝ) (x : ι → ℝ) : ℝ :=
  ∑ i, ∑ j, ∑ k, c i * C i j k * x i * x j * x k

/-- The derivative of `∑ c_i x_i²` along any vector field is `2 ∑ c_i x_i F_i`. -/
theorem weighted_deriv_of_field (c : ι → ℝ) (x : ℝ → ι → ℝ) (F : ι → ℝ) (t : ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (F i) t) :
    HasDerivAt (fun s => wquad c (x s)) (2 * ∑ i, c i * x t i * F i) t := by
  unfold wquad
  have h : ∀ i ∈ (Finset.univ : Finset ι),
      HasDerivAt (fun s => c i * x s i ^ 2) (c i * ((2 : ℕ) * x t i ^ (2 - 1) * F i)) t := by
    intro i _
    exact ((hx i).pow 2).const_mul (c i)
  have := HasDerivAt.sum h
  convert this using 1
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  push_cast
  ring

theorem cubic_eq (c : ι → ℝ) (C : ι → ι → ι → ℝ) (x : ι → ℝ) :
    ∑ i, c i * x i * field C x i = cubic c C x := by
  unfold cubic field
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

theorem field_deriv (c : ι → ℝ) (C : ι → ι → ι → ℝ) (x : ℝ → ι → ℝ) (t : ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (field C (x t) i) t) :
    HasDerivAt (fun s => wquad c (x s)) (2 * cubic c C (x t)) t := by
  have := weighted_deriv_of_field c x (field C (x t)) t hx
  rwa [cubic_eq] at this

/-- A cyclic relabelling of a triple sum. -/
theorem sum3_rot (f : ι → ι → ι → ℝ) :
    ∑ i, ∑ j, ∑ k, f i j k = ∑ i, ∑ j, ∑ k, f k i j := by
  calc ∑ i, ∑ j, ∑ k, f i j k = ∑ j, ∑ i, ∑ k, f i j k := Finset.sum_comm
    _ = ∑ j, ∑ k, ∑ i, f i j k := Finset.sum_congr rfl fun j _ => Finset.sum_comm
    _ = ∑ i, ∑ j, ∑ k, f k i j := rfl

/-- Antisymmetric (in the first two indices, with weights) structure constants kill the cubic form. -/
theorem cubic_eq_zero_of_antisymm (c : ι → ℝ) (C : ι → ι → ι → ℝ)
    (h : ∀ i j k, c i * C i j k + c j * C j i k = 0) (x : ι → ℝ) : cubic c C x = 0 := by
  have h1 : cubic c C x = ∑ i, ∑ j, ∑ k, c j * C j i k * x j * x i * x k := by
    unfold cubic
    exact Finset.sum_comm
  have hF : cubic c C x = ∑ i, ∑ j, ∑ k, c i * C i j k * x i * x j * x k := rfl
  have h2 : cubic c C x + cubic c C x = 0 := by
    calc cubic c C x + cubic c C x
        = ∑ i, ∑ j, ∑ k, c i * C i j k * x i * x j * x k
          + ∑ i, ∑ j, ∑ k, c j * C j i k * x j * x i * x k := by
          rw [← hF, ← h1]
      _ = ∑ i, ∑ j, ∑ k, ((c i * C i j k + c j * C j i k) * x i * x j * x k) := by
          simp only [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
            Finset.sum_congr rfl fun k _ => ?_
          ring
      _ = 0 := by
          refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => Finset.sum_eq_zero fun k _ => ?_
          rw [h i j k]; ring
  linarith

/-- Cyclic condition (rigid body, Waleffe triads). -/
theorem cubic_eq_zero_of_cyclic (c : ι → ℝ) (C : ι → ι → ι → ℝ)
    (h : ∀ i j k, c i * C i j k + c j * C j k i + c k * C k i j = 0) (x : ι → ℝ) :
    cubic c C x = 0 := by
  have h1 : cubic c C x = ∑ i, ∑ j, ∑ k, c k * C k i j * x k * x i * x j := by
    unfold cubic
    exact sum3_rot (fun i j k => c i * C i j k * x i * x j * x k)
  have h2 : cubic c C x = ∑ i, ∑ j, ∑ k, c j * C j k i * x j * x k * x i := by
    unfold cubic
    calc ∑ i, ∑ j, ∑ k, c i * C i j k * x i * x j * x k
        = ∑ i, ∑ j, ∑ k, c k * C k i j * x k * x i * x j :=
          sum3_rot (fun i j k => c i * C i j k * x i * x j * x k)
      _ = ∑ i, ∑ j, ∑ k, c j * C j k i * x j * x k * x i :=
          sum3_rot (fun i j k => c k * C k i j * x k * x i * x j)
  have hF : cubic c C x = ∑ i, ∑ j, ∑ k, c i * C i j k * x i * x j * x k := rfl
  have h3 : cubic c C x + cubic c C x + cubic c C x = 0 := by
    calc cubic c C x + cubic c C x + cubic c C x
        = ∑ i, ∑ j, ∑ k, c i * C i j k * x i * x j * x k
          + ∑ i, ∑ j, ∑ k, c j * C j k i * x j * x k * x i
          + ∑ i, ∑ j, ∑ k, c k * C k i j * x k * x i * x j := by
          rw [← hF, ← h2, ← h1]
      _ = ∑ i, ∑ j, ∑ k, ((c i * C i j k + c j * C j k i + c k * C k i j) * x i * x j * x k) := by
          simp only [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
            Finset.sum_congr rfl fun k _ => ?_
          ring
      _ = 0 := by
          refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => Finset.sum_eq_zero fun k _ => ?_
          rw [h i j k]; ring
  linarith

/-- A function with identically vanishing derivative is constant on trajectories. -/
theorem const_of_hasDerivAt_zero (f : ℝ → ℝ) (hf : ∀ t, HasDerivAt f 0 t) (a b : ℝ) : f a = f b := by
  have hd : Differentiable ℝ f := fun t => (hf t).differentiableAt
  exact is_const_of_deriv_eq_zero hd (fun t => (hf t).deriv) a b

variable (C : ι → ι → ι → ℝ) (x : ℝ → ι → ℝ)

/-- **Conservation of kinetic energy**: antisymmetric structure constants. -/
theorem energy_conserved (hC : ∀ i j k, C i j k = - C j i k)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (field C (x t) i) t) (a b : ℝ) :
    wquad (fun _ => (1 : ℝ)) (x a) = wquad (fun _ => (1 : ℝ)) (x b) := by
  have key : ∀ t, HasDerivAt (fun s => wquad (fun _ => (1 : ℝ)) (x s)) 0 t := by
    intro t
    have := field_deriv (fun _ => (1 : ℝ)) C x t (hx t)
    have h0 : cubic (fun _ => (1 : ℝ)) C (x t) = 0 :=
      cubic_eq_zero_of_antisymm _ C (fun i j k => by rw [hC i j k]; ring) _
    rwa [h0, mul_zero] at this
  exact const_of_hasDerivAt_zero _ key a b

/-- **Weighted first integrals**: `c_i C_ijk + c_j C_jik = 0`. -/
theorem weighted_conserved (c : ι → ℝ) (hC : ∀ i j k, c i * C i j k + c j * C j i k = 0)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (field C (x t) i) t) (a b : ℝ) :
    wquad c (x a) = wquad c (x b) := by
  have key : ∀ t, HasDerivAt (fun s => wquad c (x s)) 0 t := by
    intro t
    have := field_deriv c C x t (hx t)
    rwa [cubic_eq_zero_of_antisymm c C hC, mul_zero] at this
  exact const_of_hasDerivAt_zero _ key a b

/-- **Weighted first integrals, cyclic form** (rigid body: both `|L|²` and the kinetic energy). -/
theorem weighted_conserved_cyclic (c : ι → ℝ)
    (hC : ∀ i j k, c i * C i j k + c j * C j k i + c k * C k i j = 0)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (field C (x t) i) t) (a b : ℝ) :
    wquad c (x a) = wquad c (x b) := by
  have key : ∀ t, HasDerivAt (fun s => wquad c (x s)) 0 t := by
    intro t
    have := field_deriv c C x t (hx t)
    rwa [cubic_eq_zero_of_cyclic c C hC, mul_zero] at this
  exact const_of_hasDerivAt_zero _ key a b

end EulerArnold

/-! ## 2. Triad networks (clauses) and Waleffe helicity -/

section Triads

variable {ι τ : Type*} [Fintype ι] [DecidableEq ι] [Fintype τ]

/-- A resonant triad `(a,b,c)` with coefficients `(α,β,γ)`. -/
structure Triad (ι : Type*) where
  a : ι
  b : ι
  c : ι
  α : ℝ
  β : ℝ
  γ : ℝ

/-- Vector field of a family of triads. -/
def triadField (T : τ → Triad ι) (x : ι → ℝ) (i : ι) : ℝ :=
  ∑ t, ((if (T t).a = i then (T t).α * x (T t).b * x (T t).c else 0)
      + (if (T t).b = i then (T t).β * x (T t).c * x (T t).a else 0)
      + (if (T t).c = i then (T t).γ * x (T t).a * x (T t).b else 0))

theorem triad_sum_identity (T : τ → Triad ι) (c : ι → ℝ) (x : ι → ℝ) :
    ∑ i, c i * x i * triadField T x i
      = ∑ t, ((c (T t).a * (T t).α + c (T t).b * (T t).β + c (T t).c * (T t).γ)
          * x (T t).a * x (T t).b * x (T t).c) := by
  unfold triadField
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  ring

theorem triad_deriv (T : τ → Triad ι) (c : ι → ℝ) (x : ℝ → ι → ℝ) (t : ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (triadField T (x t) i) t) :
    HasDerivAt (fun s => wquad c (x s))
      (2 * ∑ s, ((c (T s).a * (T s).α + c (T s).b * (T s).β + c (T s).c * (T s).γ)
          * x t (T s).a * x t (T s).b * x t (T s).c)) t := by
  have := weighted_deriv_of_field c x (triadField T (x t)) t hx
  rwa [triad_sum_identity] at this

/-- Any weights `c` with `c_a α + c_b β + c_c γ = 0` on every triad give a first integral. -/
theorem triad_weighted_conserved (T : τ → Triad ι) (c : ι → ℝ)
    (hc : ∀ s, c (T s).a * (T s).α + c (T s).b * (T s).β + c (T s).c * (T s).γ = 0)
    (x : ℝ → ι → ℝ) (hx : ∀ t i, HasDerivAt (fun s => x s i) (triadField T (x t) i) t) (a b : ℝ) :
    wquad c (x a) = wquad c (x b) := by
  have key : ∀ t, HasDerivAt (fun s => wquad c (x s)) 0 t := by
    intro t
    have := triad_deriv T c x t (hx t)
    simpa [hc] using this
  exact const_of_hasDerivAt_zero _ key a b

/-- Waleffe coefficients `α = d_b − d_c, β = d_c − d_a, γ = d_a − d_b`. -/
def waleffe (d : ι → ℝ) (a b c : ι) : Triad ι :=
  ⟨a, b, c, d b - d c, d c - d a, d a - d b⟩

/-- Energy `∑ x²` of a clause-triad network is conserved. -/
theorem waleffe_energy (d : ι → ℝ) (A B C : τ → ι) (x : ℝ → ι → ℝ)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (triadField (fun s => waleffe d (A s) (B s) (C s)) (x t) i) t)
    (a b : ℝ) :
    wquad (fun _ => (1 : ℝ)) (x a) = wquad (fun _ => (1 : ℝ)) (x b) :=
  triad_weighted_conserved (fun s => waleffe d (A s) (B s) (C s)) _
    (fun s => by simp [waleffe]) x hx a b

/-- Helicity `∑ d_v x_v²` of a clause-triad network is conserved. -/
theorem waleffe_helicity (d : ι → ℝ) (A B C : τ → ι) (x : ℝ → ι → ℝ)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (triadField (fun s => waleffe d (A s) (B s) (C s)) (x t) i) t)
    (a b : ℝ) :
    wquad d (x a) = wquad d (x b) :=
  triad_weighted_conserved (fun s => waleffe d (A s) (B s) (C s)) d
    (fun s => by simp only [waleffe]; ring) x hx a b

end Triads

/-! ## 3. Liouville: no self-coupling means a divergence-free flow -/

section Liouville

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- If no variable couples to itself (`C_iik = C_iki = 0`), the `i`-th component of the field does not
depend on `x_i`: `∂_i F_i = 0`. -/
theorem field_diag_const (C : ι → ι → ι → ℝ) (h1 : ∀ i k, C i i k = 0) (h2 : ∀ i k, C i k i = 0)
    (x : ι → ℝ) (i : ι) (y : ℝ) : field C (Function.update x i y) i = field C x i := by
  unfold field
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
  by_cases hj : j = i
  · subst hj; simp [h1]
  · by_cases hk : k = i
    · subst hk; simp [h2]
    · simp [Function.update_of_ne hj, Function.update_of_ne hk]

theorem field_diag_hasDerivAt (C : ι → ι → ι → ℝ) (h1 : ∀ i k, C i i k = 0) (h2 : ∀ i k, C i k i = 0)
    (x : ι → ℝ) (i : ι) :
    HasDerivAt (fun y => field C (Function.update x i y) i) 0 (x i) := by
  have : (fun y => field C (Function.update x i y) i) = fun _ => field C x i :=
    funext fun y => field_diag_const C h1 h2 x i y
  rw [this]
  exact hasDerivAt_const _ _

end Liouville

/-! ## 4. Energy-preserving selector -/

section Selector

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The tangential part of a force `g` on the sphere `|x|² = const` has zero radial component. -/
theorem tangent_radial_zero (x g : ι → ℝ) (hx : ∑ i, x i * x i ≠ 0) :
    ∑ i, x i * (g i - ((∑ j, x j * g j) / ∑ j, x j * x j) * x i) = 0 := by
  have : ∑ i, x i * (g i - ((∑ j, x j * g j) / ∑ j, x j * x j) * x i)
      = ∑ i, x i * g i - ((∑ j, x j * g j) / ∑ j, x j * x j) * ∑ i, x i * x i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  rw [this]
  field_simp

/-- Euler–Arnold flow plus the weak tangential selector keeps `E = ∑ x²` constant. -/
theorem selector_conserves_energy (C : ι → ι → ι → ℝ) (hC : ∀ i j k, C i j k = - C j i k)
    (ε : ℝ) (g : ℝ → ι → ℝ) (x : ℝ → ι → ℝ)
    (hnz : ∀ t, ∑ i, x t i * x t i ≠ 0)
    (hx : ∀ t i, HasDerivAt (fun s => x s i)
      (field C (x t) i - ε * (g t i - ((∑ j, x t j * g t j) / ∑ j, x t j * x t j) * x t i)) t)
    (a b : ℝ) :
    wquad (fun _ => (1 : ℝ)) (x a) = wquad (fun _ => (1 : ℝ)) (x b) := by
  have key : ∀ t, HasDerivAt (fun s => wquad (fun _ => (1 : ℝ)) (x s)) 0 t := by
    intro t
    have := weighted_deriv_of_field (fun _ => (1 : ℝ)) x _ t (hx t)
    have h0 : ∑ i, (fun _ => (1 : ℝ)) i * x t i *
        (field C (x t) i - ε * (g t i - ((∑ j, x t j * g t j) / ∑ j, x t j * x t j) * x t i)) = 0 := by
      have e1 : ∑ i, (fun _ => (1 : ℝ)) i * x t i * field C (x t) i = 0 := by
        have := cubic_eq (fun _ => (1 : ℝ)) C (x t)
        simp only at this ⊢
        rw [this]
        exact cubic_eq_zero_of_antisymm _ C (fun i j k => by rw [hC i j k]; ring) _
      have e2 := tangent_radial_zero (x t) (g t) (hnz t)
      have : ∑ i, (fun _ => (1 : ℝ)) i * x t i *
          (field C (x t) i - ε * (g t i - ((∑ j, x t j * g t j) / ∑ j, x t j * x t j) * x t i))
          = ∑ i, x t i * field C (x t) i
            - ε * ∑ i, x t i * (g t i - ((∑ j, x t j * g t j) / ∑ j, x t j * x t j) * x t i) := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        ring
      rw [this, e2]
      simp only at e1
      have e1' : ∑ i, x t i * field C (x t) i = 0 := by
        rw [← e1]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [e1']; ring
    rwa [h0, mul_zero] at this
  exact const_of_hasDerivAt_zero _ key a b

end Selector

/-! ## 5. Linking quadratic form under skew evolution -/

section Linking

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The algebraic core: `(A x)·(L x) + x·(L A x) = x·((Aᵀ L + L A) x)`. -/
theorem lin_core (L A : Matrix ι ι ℝ) (x : ι → ℝ) :
    (A *ᵥ x) ⬝ᵥ (L *ᵥ x) + x ⬝ᵥ (L *ᵥ (A *ᵥ x)) = x ⬝ᵥ ((Aᵀ * L + L * A) *ᵥ x) := by
  have h1 : (A *ᵥ x) ⬝ᵥ (L *ᵥ x) = x ⬝ᵥ ((Aᵀ * L) *ᵥ x) := by
    rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm,
      ← Matrix.mulVec_mulVec]
  rw [h1, Matrix.add_mulVec, dotProduct_add, Matrix.mulVec_mulVec]

/-- **Helicity-like Casimir**: if `ẋ = A x` with `Aᵀ L + L A = 0`, the quadratic form `xᵀ L x` is constant. -/
theorem lin_conserved (L A : Matrix ι ι ℝ) (hA : Aᵀ * L + L * A = 0) (x : ℝ → ι → ℝ)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) ((A *ᵥ x t) i) t) (a b : ℝ) :
    x a ⬝ᵥ (L *ᵥ x a) = x b ⬝ᵥ (L *ᵥ x b) := by
  have key : ∀ t, HasDerivAt (fun s => x s ⬝ᵥ (L *ᵥ x s)) 0 t := by
    intro t
    have hL : ∀ i, HasDerivAt (fun s => (L *ᵥ x s) i) ((L *ᵥ (A *ᵥ x t)) i) t := by
      intro i
      have h : ∀ j ∈ (Finset.univ : Finset ι), HasDerivAt (fun s => L i j * x s j) (L i j * (A *ᵥ x t) j) t :=
        fun j _ => (hx t j).const_mul (L i j)
      have := HasDerivAt.sum h
      simpa [Matrix.mulVec, dotProduct] using this
    have h : ∀ i ∈ (Finset.univ : Finset ι),
        HasDerivAt (fun s => x s i * (L *ᵥ x s) i)
          ((A *ᵥ x t) i * (L *ᵥ x t) i + x t i * (L *ᵥ (A *ᵥ x t)) i) t :=
      fun i _ => (hx t i).mul (hL i)
    have := HasDerivAt.sum h
    have e : ∑ i, ((A *ᵥ x t) i * (L *ᵥ x t) i + x t i * (L *ᵥ (A *ᵥ x t)) i) = 0 := by
      have := lin_core L A (x t)
      rw [hA, Matrix.zero_mulVec, dotProduct_zero] at this
      simpa [dotProduct, Finset.sum_add_distrib] using this
    rw [e] at this
    simpa [dotProduct] using this
  exact const_of_hasDerivAt_zero _ key a b

end Linking

/-! ## 6. Brockett double-bracket flow -/

section Brockett

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Commutator. -/
def comm (A B : Matrix ι ι ℝ) : Matrix ι ι ℝ := A * B - B * A

theorem trace_comm (A B : Matrix ι ι ℝ) : Matrix.trace (comm A B) = 0 := by
  unfold comm
  rw [Matrix.trace_sub, Matrix.trace_mul_comm A B, sub_self]

/-- `tr(Hᵏ [H,B]) = 0` for every `k`: all spectral invariants `tr Hᵏ` are first integrals. -/
theorem trace_pow_comm_zero (H B : Matrix ι ι ℝ) (k : ℕ) : Matrix.trace (H ^ k * comm H B) = 0 := by
  have a1 : H ^ k * (H * B) = H ^ (k + 1) * B := by rw [pow_succ, Matrix.mul_assoc]
  have a2 : Matrix.trace (H ^ k * (B * H)) = Matrix.trace (H ^ (k + 1) * B) := by
    rw [← Matrix.mul_assoc, Matrix.trace_mul_comm (H ^ k * B) H, ← Matrix.mul_assoc, ← pow_succ']
  unfold comm
  rw [Matrix.mul_sub, Matrix.trace_sub, a1, a2, sub_self]

/-- `tr H` along `Ḣ = [H, B]` (entrywise derivative). -/
theorem brockett_trace_conserved (H Hd : ℝ → Matrix ι ι ℝ) (N : Matrix ι ι ℝ)
    (hH : ∀ t i j, HasDerivAt (fun s => H s i j) (Hd t i j) t)
    (hd : ∀ t, Hd t = comm (H t) (comm (H t) N)) (a b : ℝ) :
    Matrix.trace (H a) = Matrix.trace (H b) := by
  have key : ∀ t, HasDerivAt (fun s => Matrix.trace (H s)) 0 t := by
    intro t
    have h : ∀ i ∈ (Finset.univ : Finset ι), HasDerivAt (fun s => H s i i) (Hd t i i) t := fun i _ => hH t i i
    have := HasDerivAt.sum h
    have e : ∑ i, Hd t i i = 0 := by
      have := trace_comm (H t) (comm (H t) N)
      rw [← hd t] at this
      simpa [Matrix.trace] using this
    rw [e] at this
    simpa [Matrix.trace] using this
  exact const_of_hasDerivAt_zero _ key a b

/-- `tr H²` along the double-bracket flow. -/
theorem brockett_frobenius_conserved (H Hd : ℝ → Matrix ι ι ℝ) (N : Matrix ι ι ℝ)
    (hH : ∀ t i j, HasDerivAt (fun s => H s i j) (Hd t i j) t)
    (hd : ∀ t, Hd t = comm (H t) (comm (H t) N)) (a b : ℝ) :
    Matrix.trace (H a * H a) = Matrix.trace (H b * H b) := by
  have key : ∀ t, HasDerivAt (fun s => Matrix.trace (H s * H s)) 0 t := by
    intro t
    have h : ∀ i ∈ (Finset.univ : Finset ι),
        HasDerivAt (fun s => ∑ j, H s i j * H s j i)
          (∑ j, (Hd t i j * H t j i + H t i j * Hd t j i)) t := by
      intro i _
      exact HasDerivAt.sum fun j _ => (hH t i j).mul (hH t j i)
    have := HasDerivAt.sum h
    have e : ∑ i, ∑ j, (Hd t i j * H t j i + H t i j * Hd t j i) = 0 := by
      have z : Matrix.trace (H t * Hd t) = 0 := by
        have h0 := trace_pow_comm_zero (H t) (comm (H t) N) 1
        rw [pow_one] at h0
        rw [hd t]
        exact h0
      have h1 : Matrix.trace (Hd t * H t) = Matrix.trace (H t * Hd t) := Matrix.trace_mul_comm _ _
      have h2 : ∑ i, ∑ j, (Hd t i j * H t j i + H t i j * Hd t j i)
          = Matrix.trace (Hd t * H t) + Matrix.trace (H t * Hd t) := by
        simp [Matrix.trace, Matrix.mul_apply, Finset.sum_add_distrib]
      rw [h2, h1, z]; ring
    rw [e] at this
    simpa [Matrix.trace, Matrix.mul_apply] using this
  exact const_of_hasDerivAt_zero _ key a b

theorem trace_comm_mul (H B N : Matrix ι ι ℝ) :
    Matrix.trace (comm H B * N) = Matrix.trace (B * (N * H - H * N)) := by
  unfold comm
  rw [Matrix.sub_mul, Matrix.trace_sub, Matrix.mul_sub, Matrix.trace_sub]
  have e1 : Matrix.trace (H * B * N) = Matrix.trace (B * (N * H)) := by
    rw [Matrix.mul_assoc, Matrix.trace_mul_comm H (B * N), Matrix.mul_assoc]
  have e2 : Matrix.trace (B * H * N) = Matrix.trace (B * (H * N)) := by rw [Matrix.mul_assoc]
  rw [e1, e2]

/-- Along the flow the objective `tr(HN)` changes at the rate `tr([H,[H,N]] N) = −tr([H,N]²)`. -/
theorem trace_comm_comm_mul (H N : Matrix ι ι ℝ) :
    Matrix.trace (comm H (comm H N) * N) = - Matrix.trace (comm H N * comm H N) := by
  rw [trace_comm_mul]
  have : N * H - H * N = - comm H N := by unfold comm; abel
  rw [this, Matrix.mul_neg, Matrix.trace_neg]

theorem trace_comm_comm_mul_nonneg (H N : Matrix ι ι ℝ) (hH : Hᵀ = H) (hN : Nᵀ = N) :
    0 ≤ Matrix.trace (comm H (comm H N) * N) := by
  rw [trace_comm_comm_mul]
  have hB : (comm H N)ᵀ = - comm H N := by
    unfold comm
    rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul, hH, hN]
    abel
  have : Matrix.trace (comm H N * comm H N) = - Matrix.trace ((comm H N)ᵀ * comm H N) := by
    rw [hB, Matrix.neg_mul, Matrix.trace_neg, neg_neg]
  rw [this, neg_neg]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg _

/-- The objective `tr(HN)` is non-decreasing along the double-bracket flow: the flow diagonalizes. -/
theorem brockett_objective_monotone (H Hd : ℝ → Matrix ι ι ℝ) (N : Matrix ι ι ℝ)
    (hH : ∀ t i j, HasDerivAt (fun s => H s i j) (Hd t i j) t)
    (hd : ∀ t, Hd t = comm (H t) (comm (H t) N))
    (hsym : ∀ t, (H t)ᵀ = H t) (hN : Nᵀ = N) (t : ℝ) :
    HasDerivAt (fun s => Matrix.trace (H s * N)) (Matrix.trace (Hd t * N)) t ∧ 0 ≤ Matrix.trace (Hd t * N) := by
  refine ⟨?_, ?_⟩
  · have h : ∀ i ∈ (Finset.univ : Finset ι),
        HasDerivAt (fun s => ∑ j, H s i j * N j i) (∑ j, Hd t i j * N j i) t :=
      fun i _ => HasDerivAt.sum fun j _ => (hH t i j).mul_const (N j i)
    have := HasDerivAt.sum h
    simpa [Matrix.trace, Matrix.mul_apply] using this
  · rw [hd t]
    exact trace_comm_comm_mul_nonneg _ _ (hsym t) hN

/-- Orthogonal conjugation preserves `tr H²` (the isospectral property of the flow). -/
theorem trace_sq_conj (L Θ : Matrix ι ι ℝ) (hΘ : Θᵀ * Θ = 1) :
    Matrix.trace ((Θᵀ * L * Θ) * (Θᵀ * L * Θ)) = Matrix.trace (L * L) := by
  have hΘ' : Θ * Θᵀ = 1 := Matrix.mul_eq_one_comm.mp hΘ
  calc Matrix.trace ((Θᵀ * L * Θ) * (Θᵀ * L * Θ))
      = Matrix.trace (Θᵀ * (L * (Θ * Θᵀ) * L * Θ)) := by simp only [Matrix.mul_assoc]
    _ = Matrix.trace (Θᵀ * (L * L * Θ)) := by rw [hΘ']; simp [Matrix.mul_assoc]
    _ = Matrix.trace (L * L * Θ * Θᵀ) :=
        Matrix.trace_mul_comm _ _
    _ = Matrix.trace (L * L) := by rw [Matrix.mul_assoc, hΘ', Matrix.mul_one]

end Brockett

#print axioms energy_conserved
#print axioms weighted_conserved_cyclic
#print axioms waleffe_energy
#print axioms waleffe_helicity
#print axioms field_diag_hasDerivAt
#print axioms selector_conserves_energy
#print axioms lin_conserved
#print axioms brockett_frobenius_conserved
#print axioms brockett_objective_monotone
#print axioms trace_sq_conj

end VortexEuler
