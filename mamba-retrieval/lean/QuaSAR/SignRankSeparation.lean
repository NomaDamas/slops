import QuaSAR.SSMRecurrence

namespace QuaSAR

def finSum {n : Nat} (f : Fin n → Rat) : Rat :=
  (List.finRange n).foldl (fun acc i => acc + f i) 0

def vecDot {d : Nat} (u v : Fin d → Rat) : Rat :=
  finSum (fun i => u i * v i)

def vecNormSq {d : Nat} (v : Fin d → Rat) : Rat :=
  vecDot v v

def listMax (defaultVal : Rat) : List Rat → Rat
  | [] => defaultVal
  | x :: xs => xs.foldl max x

def maxSim {d K : Nat} (q : Fin d → Rat) (landmarks : Fin K → Fin d → Rat) : Rat :=
  listMax 0 ((List.finRange K).map (fun k => vecDot q (landmarks k)))

theorem foldl_add_shift {α : Type} (l : List α) (f : α → Rat) (init : Rat) :
    l.foldl (fun acc x => acc + f x) init =
    init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil =>
    simp only [List.foldl_nil]
    grind
  | cons a as ih =>
    simp only [List.foldl_cons]
    rw [ih (init + f a), ih (0 + f a)]
    grind

theorem foldl_add_linear {α : Type} (l : List α) (f g : α → Rat) :
    l.foldl (fun acc x => acc + (f x + g x)) 0 =
    l.foldl (fun acc x => acc + f x) 0 + l.foldl (fun acc x => acc + g x) 0 := by
  induction l with
  | nil =>
    simp only [List.foldl_nil]
    grind
  | cons a as ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift as (fun x => f x + g x) (0 + (f a + g a))]
    rw [foldl_add_shift as f (0 + f a)]
    rw [foldl_add_shift as g (0 + g a)]
    rw [ih]
    grind

theorem foldl_add_scale {α : Type} (l : List α) (c : Rat) (f : α → Rat) :
    l.foldl (fun acc x => acc + c * f x) 0 =
    c * l.foldl (fun acc x => acc + f x) 0 := by
  induction l with
  | nil =>
    simp only [List.foldl_nil]
    grind
  | cons a as ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift as (fun x => c * f x) (0 + c * f a)]
    rw [foldl_add_shift as f (0 + f a)]
    rw [ih]
    grind

theorem foldl_add_nonneg {α : Type} (l : List α) (f : α → Rat)
    (hf : ∀ x ∈ l, 0 ≤ f x) :
    0 ≤ l.foldl (fun acc x => acc + f x) 0 := by
  induction l with
  | nil =>
    simp only [List.foldl_nil]
    grind
  | cons a as ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift as f (0 + f a)]
    have ha : 0 ≤ f a := hf a (by simp)
    have has : 0 ≤ as.foldl (fun acc x => acc + f x) 0 :=
      ih (fun x hx => hf x (by simp [hx]))
    grind

theorem foldl_add_le {α : Type} (l : List α) (f g : α → Rat)
    (hfg : ∀ x ∈ l, f x ≤ g x) :
    l.foldl (fun acc x => acc + f x) 0 ≤ l.foldl (fun acc x => acc + g x) 0 := by
  induction l with
  | nil =>
    simp only [List.foldl_nil]
    grind
  | cons a as ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift as f (0 + f a), foldl_add_shift as g (0 + g a)]
    have ha : f a ≤ g a := hfg a (by simp)
    have has : as.foldl (fun acc x => acc + f x) 0 ≤ as.foldl (fun acc x => acc + g x) 0 :=
      ih (fun x hx => hfg x (by simp [hx]))
    grind

theorem foldl_add_const {α : Type} (l : List α) (c : Rat) :
    l.foldl (fun acc (_ : α) => acc + c) 0 = (l.length : Rat) * c := by
  induction l with
  | nil =>
    simp only [List.foldl_nil, List.length_nil]
    grind
  | cons a as ih =>
    simp only [List.foldl_cons, List.length_cons]
    rw [foldl_add_shift as (fun _ => c) (0 + c), ih]
    have hcast : ((as.length + 1 : Nat) : Rat) = (as.length : Rat) + 1 := by
      rw [Rat.natCast_add]
      rfl
    rw [hcast]
    grind

theorem finSum_add {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i + g i) = finSum f + finSum g :=
  foldl_add_linear (List.finRange n) f g

theorem finSum_scale {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum (fun i => c * f i) = c * finSum f :=
  foldl_add_scale (List.finRange n) c f

theorem finSum_nonneg {n : Nat} (f : Fin n → Rat) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f :=
  foldl_add_nonneg (List.finRange n) f (fun i _ => hf i)

theorem finSum_le {n : Nat} (f g : Fin n → Rat) (hfg : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g :=
  foldl_add_le (List.finRange n) f g (fun i _ => hfg i)

theorem finSum_const {n : Nat} (c : Rat) :
    finSum (fun (_ : Fin n) => c) = (n : Rat) * c := by
  unfold finSum
  rw [foldl_add_const, List.length_finRange]

theorem finSum_zero {n : Nat} : finSum (fun (_ : Fin n) => (0 : Rat)) = 0 := by
  rw [finSum_const]
  grind

theorem finSum_neg {n : Nat} (f : Fin n → Rat) :
    finSum (fun i => -f i) = -finSum f := by
  have h : (fun i => -f i) = (fun i => (-1 : Rat) * f i) := by
    funext i; grind
  rw [h, finSum_scale]
  grind

theorem finSum_sub {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  have h : (fun i => f i - g i) = (fun i => f i + (-g i)) := by
    funext i; grind
  rw [h, finSum_add, finSum_neg]
  grind

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Rat) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) := by
  have hgen : ∀ (l : List (Fin m)),
      l.foldl (fun acc i => acc + (List.finRange n).foldl (fun acc2 j => acc2 + f i j) 0) 0 =
      (List.finRange n).foldl (fun acc2 j => acc2 + l.foldl (fun acc i => acc + f i j) 0) 0 := by
    intro l
    induction l with
    | nil =>
      simp only [List.foldl_nil]
      rw [foldl_add_const]
      grind
    | cons a as ih =>
      simp only [List.foldl_cons]
      rw [foldl_add_shift as (fun i => (List.finRange n).foldl (fun acc2 j => acc2 + f i j) 0)]
      rw [ih]
      have hinner : (fun j : Fin n => as.foldl (fun acc i => acc + f i j) (0 + f a j)) =
          (fun j : Fin n => f a j + as.foldl (fun acc i => acc + f i j) 0) := by
        funext j
        rw [foldl_add_shift as (fun i => f i j) (0 + f a j)]
        grind
      have hrew : (List.finRange n).foldl (fun acc2 j => acc2 + as.foldl (fun acc i => acc + f i j) (0 + f a j)) 0 =
          (List.finRange n).foldl (fun acc2 j => acc2 + (f a j + as.foldl (fun acc i => acc + f i j) 0)) 0 := by
        have hfun : (fun acc2 (j : Fin n) => acc2 + as.foldl (fun acc i => acc + f i j) (0 + f a j)) =
            (fun acc2 (j : Fin n) => acc2 + (f a j + as.foldl (fun acc i => acc + f i j) 0)) := by
          funext acc2 j
          rw [congrFun hinner j]
        rw [hfun]
      rw [hrew, foldl_add_linear]
      grind
  unfold finSum
  exact hgen (List.finRange m)

theorem vecDot_neg_left {d : Nat} (q v : Fin d → Rat) :
    vecDot (fun i => -q i) v = -vecDot q v := by
  unfold vecDot
  have h : (fun i => (-q i) * v i) = (fun i => -(q i * v i)) := by
    funext i; grind
  rw [h, finSum_neg]

theorem single_vector_cannot_separate_opposite_facets {d : Nat}
    (q : Fin d → Rat) (v : Fin d → Rat) :
    ¬ (0 < vecDot q v ∧ 0 < vecDot (fun i => -q i) v) := by
  intro ⟨h1, h2⟩
  rw [vecDot_neg_left] at h2
  grind

theorem foldl_max_ge_init (l : List Rat) (init : Rat) :
    init ≤ l.foldl max init := by
  induction l generalizing init with
  | nil => exact Rat.le_refl
  | cons a as ih =>
    simp only [List.foldl_cons]
    have h1 : init ≤ max init a := rat_le_max_left init a
    have h2 : max init a ≤ as.foldl max (max init a) := ih (max init a)
    exact Rat.le_trans h1 h2

theorem foldl_max_ge_mem (l : List Rat) (init : Rat) {x : Rat} (hx : x ∈ l) :
    x ≤ l.foldl max init := by
  induction l generalizing init with
  | nil => cases hx
  | cons a as ih =>
    simp only [List.foldl_cons]
    cases hx with
    | head =>
      have h1 : x ≤ max init x := rat_le_max_right init x
      have h2 : max init x ≤ as.foldl max (max init x) := foldl_max_ge_init as (max init x)
      exact Rat.le_trans h1 h2
    | tail _ hmem =>
      exact ih (max init a) hmem

theorem listMax_ge_mem (d0 : Rat) (l : List Rat) {x : Rat} (hx : x ∈ l) :
    x ≤ listMax d0 l := by
  cases l with
  | nil => cases hx
  | cons a as =>
    simp only [listMax]
    cases hx with
    | head => exact foldl_max_ge_init as x
    | tail _ hmem => exact foldl_max_ge_mem as a hmem

theorem maxSim_ge_landmark {d K : Nat} (q : Fin d → Rat)
    (landmarks : Fin K → Fin d → Rat) (k : Fin K) :
    vecDot q (landmarks k) ≤ maxSim q landmarks := by
  unfold maxSim
  apply listMax_ge_mem
  exact List.mem_map_of_mem (List.mem_finRange k)

def basisVec {d : Nat} (idx : Fin d) : Fin d → Rat :=
  fun i => if i = idx then 1 else 0

theorem finSum_indicator {d : Nat} (idx : Fin d) (f : Fin d → Rat) :
    finSum (fun i => if i = idx then f i else 0) = f idx := by
  unfold finSum
  have hgen : ∀ (l : List (Fin d)), l.Nodup →
      l.foldl (fun acc i => acc + if i = idx then f i else 0) 0 =
      if idx ∈ l then f idx else 0 := by
    intro l hnd
    induction l with
    | nil =>
      simp only [List.foldl_nil, List.not_mem_nil, ↓reduceIte]
    | cons a as ih =>
      simp only [List.foldl_cons]
      rw [foldl_add_shift as (fun i => if i = idx then f i else 0)]
      have hnd_cons := List.nodup_cons.mp hnd
      rw [ih hnd_cons.2]
      by_cases ha : a = idx
      · subst ha
        have hnot : a ∉ as := hnd_cons.1
        simp only [↓reduceIte, hnot, List.mem_cons, true_or]
        grind
      · have hne : idx ≠ a := fun h => ha h.symm
        simp only [ha, ↓reduceIte, List.mem_cons, hne, false_or]
        grind
  rw [hgen (List.finRange d) (List.nodup_finRange d)]
  simp [List.mem_finRange]

theorem vecDot_basisVec_left {d : Nat} (idx : Fin d) (v : Fin d → Rat) :
    vecDot (basisVec idx) v = v idx := by
  unfold vecDot basisVec
  have h : (fun i => (if i = idx then (1 : Rat) else 0) * v i) =
      (fun i => if i = idx then v i else 0) := by
    funext i
    by_cases hi : i = idx <;> simp [hi]
  rw [h]
  exact finSum_indicator idx v

theorem quasar_two_landmark_separates_opposite_facets {d : Nat}
    (q : Fin d → Rat) (hq : vecNormSq q = 1) :
    ∃ landmarks : Fin 2 → Fin d → Rat,
      1 ≤ maxSim q landmarks ∧
      1 ≤ maxSim (fun i => -q i) landmarks := by
  let lm : Fin 2 → Fin d → Rat := fun k => if k.val = 0 then q else (fun i => -q i)
  refine ⟨lm, ?_, ?_⟩
  · have h0 : vecDot q (lm ⟨0, by decide⟩) = 1 := by
      have hl : lm ⟨0, by decide⟩ = q := rfl
      rw [hl]
      exact hq
    have hge := maxSim_ge_landmark q lm ⟨0, by decide⟩
    grind
  · have h1 : vecDot (fun i => -q i) (lm ⟨1, by decide⟩) = 1 := by
      have hl : lm ⟨1, by decide⟩ = (fun i => -q i) := rfl
      rw [hl]
      have hneg : vecDot (fun i => -q i) (fun i => -q i) = vecNormSq q := by
        unfold vecDot vecNormSq
        have heq : (fun i => (-q i) * (-q i)) = (fun i => q i * q i) := by
          funext i; grind
        rw [heq]
        rfl
      rw [hneg, hq]
    have hge := maxSim_ge_landmark (fun i => -q i) lm ⟨1, by decide⟩
    grind

theorem single_vector_multitopic_capacity_ceiling {K : Nat} (hK : 0 < K)
    (v : Fin K → Rat) (hunit : vecNormSq v ≤ 1) :
    ∃ k : Fin K, vecDot (basisVec k) v * vecDot (basisVec k) v ≤ 1 / (K : Rat) := by
  exact Classical.byContradiction (fun hall => by
    have hgt : ∀ k : Fin K, 1 / (K : Rat) < vecDot (basisVec k) v * vecDot (basisVec k) v := by
      intro k
      exact Classical.byContradiction (fun hle => hall ⟨k, by grind⟩)
    let k0 : Fin K := ⟨0, hK⟩
    have hdiff : ∀ k : Fin K, 0 ≤ vecDot (basisVec k) v * vecDot (basisVec k) v - 1 / (K : Rat) := by
      intro k; have := hgt k; grind
    have hpos0 : 0 < vecDot (basisVec k0) v * vecDot (basisVec k0) v - 1 / (K : Rat) := by
      have := hgt k0; grind
    have hgen : ∀ (l : List (Fin K)) (g : Fin K → Rat),
        (∀ x ∈ l, 0 ≤ g x) → (∃ x ∈ l, 0 < g x) →
        0 < l.foldl (fun acc x => acc + g x) 0 := by
      intro l g hg ⟨y, hy, hypos⟩
      induction l with
      | nil => cases hy
      | cons a as ih =>
        simp only [List.foldl_cons]
        rw [foldl_add_shift as g (0 + g a)]
        cases hy with
        | head =>
          have has : 0 ≤ as.foldl (fun acc x => acc + g x) 0 :=
            foldl_add_nonneg as g (fun x hx => hg x (by simp [hx]))
          grind
        | tail _ hmem =>
          have ha : 0 ≤ g a := hg a (by simp)
          have has : 0 < as.foldl (fun acc x => acc + g x) 0 :=
            ih (fun x hx => hg x (by simp [hx])) hmem
          grind
    have hsum_pos : 0 < finSum (fun k : Fin K => vecDot (basisVec k) v * vecDot (basisVec k) v - 1 / (K : Rat)) := by
      unfold finSum
      exact hgen (List.finRange K) _ (fun x _ => hdiff x) ⟨k0, List.mem_finRange k0, hpos0⟩
    rw [finSum_sub] at hsum_pos
    have hlhs : finSum (fun (_ : Fin K) => 1 / (K : Rat)) = 1 := by
      rw [finSum_const]
      have hKpos : (0 : Rat) < (K : Rat) := Rat.natCast_lt_natCast.mpr hK
      have hKne : (K : Rat) ≠ 0 := by grind
      have hcancel := Rat.div_mul_cancel (a := (1 : Rat)) hKne
      grind
    have hrhs : finSum (fun k : Fin K => vecDot (basisVec k) v * vecDot (basisVec k) v) = vecNormSq v := by
      have hpoint : (fun k : Fin K => vecDot (basisVec k) v * vecDot (basisVec k) v) =
          (fun k : Fin K => v k * v k) := by
        funext k
        rw [vecDot_basisVec_left]
      rw [hpoint]
      rfl
    rw [hlhs, hrhs] at hsum_pos
    grind)

theorem quasar_k_landmark_multitopic_exact_recall {K : Nat} :
    ∀ k : Fin K, 1 ≤ maxSim (basisVec k) (fun j => basisVec j) := by
  intro k
  have hself : vecDot (basisVec k) (basisVec k) = 1 := by
    rw [vecDot_basisVec_left]
    simp [basisVec]
  have hge := maxSim_ge_landmark (basisVec k) (fun j => basisVec j) k
  grind

end QuaSAR
