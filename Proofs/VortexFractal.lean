import Proofs.VortexChain

/-!
# Fractal (recursive) decomposition of `ΔQ`

Companion to `experiments/fractal_vortex.py`.  A *fractal tree* `PTree` is a recursive bisection of a
set of rings: leaves are modules, an inner node `node l r` splits its carrier into two disjoint
sub-trees.  We prove (no `sorry`):

* `cross_eq_cut_defect`: for disjoint `S, T` the coupling between them is a defect of the boundary
  form: `cutQ S + cutQ T − cutQ (S ∪ T) = 2 ∑_{a∈S,b∈T} s_a L_ab s_b`;
* `deltaQ_level`: for every depth `d`, `ΔQ(carrier) = ∑_{u ∈ frontier d} ΔQ(u) + crossTop d`, where
  `crossTop d` is the sum of the child–child cross cuts of the top `d` levels (`deltaQ_tree` is the
  full-depth form: leaves plus all cross cuts);
* `deltaQ_split`: **if the cross cuts of the top `d` levels are neutral, `ΔQ` is the sum over the
  `d`-th level modules** — the problem splits into independent subproblems of smaller scale;
* `exists_improving_frontier`, `fractal_escape`: under neutrality an improving reconnection of the
  whole carrier implies an improving reconnection of one level-`d` module, and the corresponding
  spin configuration (`reconnect`) has strictly smaller `quad`;
* `deltaQ_node_neg`: without neutrality, an improving move at a node is explained by an improving
  child or a negative cross cut.
-/

set_option linter.unusedSectionVars false

namespace VortexComplexity

open Matrix

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A fractal tree of ring sets: recursive bisection. -/
inductive PTree (ι : Type*) where
  | leaf : Finset ι → PTree ι
  | node : PTree ι → PTree ι → PTree ι

namespace PTree

/-- All rings below a node. -/
def carrier : PTree ι → Finset ι
  | leaf S => S
  | node l r => carrier l ∪ carrier r

/-- Children are disjoint at every node. -/
def Valid : PTree ι → Prop
  | leaf _ => True
  | node l r => Disjoint (carrier l) (carrier r) ∧ Valid l ∧ Valid r

/-- Cross cut between two branches: `8 ∑_{a∈l, b∈r} s_a L_ab s_b`. -/
def cross (L : Matrix ι ι ℤ) (s : ι → ℤ) (l r : PTree ι) : ℤ :=
  8 * ∑ a ∈ carrier l, ∑ b ∈ carrier r, s a * L a b * s b

/-- Sum of the cross cuts of the top `d` levels. -/
def crossTop (L : Matrix ι ι ℤ) (s : ι → ℤ) : ℕ → PTree ι → ℤ
  | 0, _ => 0
  | _ + 1, leaf _ => 0
  | d + 1, node l r => crossTop L s d l + crossTop L s d r + cross L s l r

/-- Modules at depth `d` (leaves above depth `d` are kept). -/
def frontier : ℕ → PTree ι → List (PTree ι)
  | 0, t => [t]
  | _ + 1, leaf S => [leaf S]
  | d + 1, node l r => frontier d l ++ frontier d r

/-- All cross cuts of the top `d` levels vanish. -/
def NeutralTop (L : Matrix ι ι ℤ) (s : ι → ℤ) : ℕ → PTree ι → Prop
  | 0, _ => True
  | _ + 1, leaf _ => True
  | d + 1, node l r => cross L s l r = 0 ∧ NeutralTop L s d l ∧ NeutralTop L s d r

/-- Sum of `ΔQ` over the leaves and all cross cuts (full depth form). -/
def leafSum (L : Matrix ι ι ℤ) (s : ι → ℤ) : PTree ι → ℤ
  | leaf S => deltaQ L S s
  | node l r => leafSum L s l + leafSum L s r

def crossSum (L : Matrix ι ι ℤ) (s : ι → ℤ) : PTree ι → ℤ
  | leaf _ => 0
  | node l r => crossSum L s l + crossSum L s r + cross L s l r

theorem carrier_node (l r : PTree ι) : (node l r).carrier = l.carrier ∪ r.carrier := rfl

variable (L : Matrix ι ι ℤ) (hsymm : ∀ a b, L a b = L b a) (s : ι → ℤ)

include hsymm in
/-- **Level decomposition.**  `ΔQ` of a fractal tree is the sum of `ΔQ` over the level-`d` modules
plus the cross cuts of the top `d` levels. -/
theorem deltaQ_level : ∀ (d : ℕ) (t : PTree ι), t.Valid →
    deltaQ L t.carrier s = ((frontier d t).map fun u => deltaQ L u.carrier s).sum + crossTop L s d t := by
  intro d
  induction d with
  | zero => intro t _; simp [frontier, crossTop]
  | succ d ih =>
    intro t hv
    cases t with
    | leaf S => simp [frontier, crossTop]
    | node l r =>
      obtain ⟨hd, hl, hr⟩ := hv
      simp only [carrier_node, frontier, crossTop, List.map_append, List.sum_append]
      rw [deltaQ_union_cross L hsymm hd s, ih l hl, ih r hr]
      unfold cross
      ring

include hsymm in
/-- Full-depth form: leaves plus all cross cuts. -/
theorem deltaQ_tree : ∀ t : PTree ι, t.Valid → deltaQ L t.carrier s = leafSum L s t + crossSum L s t := by
  intro t
  induction t with
  | leaf S => intro _; simp [carrier, leafSum, crossSum]
  | node l r ihl ihr =>
    intro hv
    obtain ⟨hd, hl, hr⟩ := hv
    simp only [carrier_node, leafSum, crossSum]
    rw [deltaQ_union_cross L hsymm hd s, ihl hl, ihr hr]
    unfold cross
    ring

theorem crossTop_eq_zero : ∀ (d : ℕ) (t : PTree ι), NeutralTop L s d t → crossTop L s d t = 0 := by
  intro d
  induction d with
  | zero => intro t _; simp [crossTop]
  | succ d ih =>
    intro t h
    cases t with
    | leaf S => simp [crossTop]
    | node l r =>
      obtain ⟨h0, hl, hr⟩ := h
      simp [crossTop, ih l hl, ih r hr, h0]

include hsymm in
/-- **Splitting under neutral cross cuts.**  If the cross cuts of the top `d` levels are neutral,
`ΔQ` of the whole tree is the sum of `ΔQ` over the independent level-`d` modules. -/
theorem deltaQ_split (d : ℕ) (t : PTree ι) (hv : t.Valid) (hn : NeutralTop L s d t) :
    deltaQ L t.carrier s = ((frontier d t).map fun u => deltaQ L u.carrier s).sum := by
  rw [deltaQ_level L hsymm s d t hv, crossTop_eq_zero L s d t hn, add_zero]

theorem frontier_valid : ∀ (d : ℕ) (t : PTree ι), t.Valid → ∀ u ∈ frontier d t, u.Valid := by
  intro d
  induction d with
  | zero => intro t hv u hu; simp [frontier] at hu; subst hu; exact hv
  | succ d ih =>
    intro t hv u hu
    cases t with
    | leaf S => simp [frontier] at hu; subst hu; trivial
    | node l r =>
      obtain ⟨_, hl, hr⟩ := hv
      simp only [frontier, List.mem_append] at hu
      rcases hu with h | h
      · exact ih l hl u h
      · exact ih r hr u h

include hsymm in
/-- Under neutrality an improving move of the whole carrier implies an improving move of one module
of level `d`: the search may be restricted to a single fractal branch. -/
theorem exists_improving_frontier (d : ℕ) (t : PTree ι) (hv : t.Valid) (hn : NeutralTop L s d t)
    (hneg : deltaQ L t.carrier s < 0) : ∃ u ∈ frontier d t, deltaQ L u.carrier s < 0 := by
  rw [deltaQ_split L hsymm s d t hv hn] at hneg
  by_contra hcon
  push_neg at hcon
  have : 0 ≤ ((frontier d t).map fun u => deltaQ L u.carrier s).sum :=
    List.sum_nonneg (fun x hx => by
      obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
      exact hcon u hu)
  omega

include hsymm in
/-- Escape along a fractal branch: the reconnected configuration of one level-`d` module lowers `quad`. -/
theorem fractal_escape (d : ℕ) (t : PTree ι) (hv : t.Valid) (hn : NeutralTop L s d t)
    (hneg : deltaQ L t.carrier s < 0) :
    ∃ u ∈ frontier d t, quad L (reconnect u.carrier s) < quad L s := by
  obtain ⟨u, hu, hlt⟩ := exists_improving_frontier L hsymm s d t hv hn hneg
  refine ⟨u, hu, ?_⟩
  rw [quad_reconnect L hsymm u.carrier s]
  omega

include hsymm in
/-- Without neutrality: an improving union is explained by an improving child or a negative cross cut. -/
theorem deltaQ_node_neg (l r : PTree ι) (hd : Disjoint l.carrier r.carrier)
    (hneg : deltaQ L (l.carrier ∪ r.carrier) s < 0) :
    deltaQ L l.carrier s < 0 ∨ deltaQ L r.carrier s < 0 ∨ cross L s l r < 0 := by
  rw [deltaQ_union_cross L hsymm hd s] at hneg
  unfold cross
  by_contra hcon
  push_neg at hcon
  omega

include hsymm in
/-- The cross cut is the defect of the boundary form of the union. -/
theorem cross_eq_cut_defect {S T : Finset ι} (hd : Disjoint S T) :
    cutQ L S s + cutQ L T s - cutQ L (S ∪ T) s = 2 * ∑ a ∈ S, ∑ b ∈ T, s a * L a b * s b := by
  have h := deltaQ_union_cross L hsymm hd s
  rw [deltaQ_eq_neg_cut, deltaQ_eq_neg_cut, deltaQ_eq_neg_cut] at h
  linarith

end PTree

#print axioms PTree.deltaQ_level
#print axioms PTree.deltaQ_split
#print axioms PTree.fractal_escape
#print axioms PTree.cross_eq_cut_defect

end VortexComplexity
