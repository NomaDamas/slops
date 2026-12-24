import QuaSAR.SSMRecurrence
import QuaSAR.SignRankSeparation

namespace QuaSAR

def retainedImportance {N : Nat} (imp : Fin N → Rat) (keep : Fin N → Bool) : Rat :=
  finSum (fun i => if keep i then imp i else 0)

def residualDistillError {N : Nat} (imp : Fin N → Rat) (keep : Fin N → Bool) : Rat :=
  finSum (fun i => if keep i then 0 else imp i)

def keptCount {N : Nat} (keep : Fin N → Bool) : Rat :=
  finSum (fun i => if keep i then (1 : Rat) else 0)

def headSwap {N : Nat} (keep : Fin N → Bool) (a b : Fin N) (i : Fin N) : Bool :=
  if i = a then false else if i = b then true else keep i

def topKKeep {N : Nat} (r : Nat) (i : Fin N) : Bool :=
  decide (i.val < r)

theorem retained_plus_residual {N : Nat} (imp : Fin N → Rat) (keep : Fin N → Bool) :
    retainedImportance imp keep + residualDistillError imp keep = finSum imp := by
  unfold retainedImportance residualDistillError
  rw [← finSum_add]
  congr 1
  funext i
  cases keep i <;> grind

theorem foldl_add_not_mem_zero {α : Type} [DecidableEq α] (xs : List α) (x : α) (v : Rat)
    (hnot : x ∉ xs) :
    xs.foldl (fun acc y => acc + if y = x then v else 0) 0 = 0 := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift ys (fun z => if z = x then v else 0)]
    have hyx : y ≠ x := fun h => hnot (by simp [h])
    have hnot' : x ∉ ys := fun h => hnot (by simp [h])
    simp only [hyx, ↓reduceIte, ih hnot']
    grind

theorem foldl_add_single_point {α : Type} [DecidableEq α] (l : List α) (hnd : l.Nodup)
    (a : α) (ha : a ∈ l) (v : Rat) :
    l.foldl (fun acc x => acc + if x = a then v else 0) 0 = v := by
  induction l with
  | nil => simp at ha
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [foldl_add_shift xs (fun y => if y = a then v else 0)]
    have hnd_parts := List.nodup_cons.mp hnd
    by_cases hxa : x = a
    · subst hxa
      have hzero := foldl_add_not_mem_zero xs x v hnd_parts.1
      simp only [↓reduceIte, hzero]
      grind
    · have ha_xs : a ∈ xs := by
        rcases List.mem_cons.mp ha with h | h
        · exact absurd h.symm hxa
        · exact h
      simp only [hxa, ↓reduceIte, ih hnd_parts.2 ha_xs]
      grind

theorem finSum_single_point {N : Nat} (a : Fin N) (v : Rat) :
    finSum (fun i => if i = a then v else 0) = v := by
  unfold finSum
  exact foldl_add_single_point (List.finRange N) (List.nodup_finRange N) a (List.mem_finRange a) v

theorem ga_head_swap_strictly_reduces_error {N : Nat}
    (imp : Fin N → Rat) (keep : Fin N → Bool) (a b : Fin N)
    (ha : keep a = true) (hb : keep b = false) (hlt : imp a < imp b) :
    residualDistillError imp (headSwap keep a b) < residualDistillError imp keep := by
  have hab : a ≠ b := by
    intro heq
    rw [heq, hb] at ha
    exact Bool.noConfusion ha
  have hdiff : residualDistillError imp (headSwap keep a b) - residualDistillError imp keep =
      imp a - imp b := by
    unfold residualDistillError
    have hsub : finSum (fun i => (if headSwap keep a b i then (0 : Rat) else imp i) -
        (if keep i then (0 : Rat) else imp i)) =
        finSum (fun i => if headSwap keep a b i then (0 : Rat) else imp i) -
        finSum (fun i => if keep i then (0 : Rat) else imp i) := by
      have h1 := finSum_add (fun i => (if headSwap keep a b i then (0 : Rat) else imp i) -
        (if keep i then (0 : Rat) else imp i)) (fun i => if keep i then (0 : Rat) else imp i)
      have h2 : (fun i => (if headSwap keep a b i then (0 : Rat) else imp i) -
          (if keep i then (0 : Rat) else imp i) + (if keep i then (0 : Rat) else imp i)) =
          (fun i => if headSwap keep a b i then (0 : Rat) else imp i) := by
        funext i; grind
      rw [h2] at h1
      grind
    rw [← hsub]
    have hsplit : (fun i => (if headSwap keep a b i then (0 : Rat) else imp i) -
        (if keep i then (0 : Rat) else imp i)) =
        (fun i => (if i = a then imp a else 0) + (if i = b then -imp b else 0)) := by
      funext i
      unfold headSwap
      by_cases hia : i = a
      · subst hia
        simp only [↓reduceIte, hab, ha]
        grind
      · by_cases hib : i = b
        · subst hib
          simp only [hia, ↓reduceIte, hb]
          grind
        · simp only [hia, hib, ↓reduceIte]
          cases keep i <;> grind
    rw [hsplit, finSum_add, finSum_single_point, finSum_single_point]
    grind
  grind

theorem foldl_count_lt_prefix : ∀ (n r : Nat), r ≤ n →
    (List.finRange n).foldl (fun acc (i : Fin n) => acc + if decide (i.val < r) then (1 : Rat) else 0) 0 = (r : Rat) := by
  intro n
  induction n with
  | zero =>
    intro r hr
    have hr0 : r = 0 := Nat.le_zero.mp hr
    subst hr0
    simp
  | succ k ih =>
    intro r hr
    rw [List.finRange_succ]
    simp only [List.foldl_cons]
    rw [foldl_add_shift]
    rw [List.foldl_map]
    cases r with
    | zero =>
      simp only [Fin.val_zero, Nat.not_lt_zero, decide_false, Bool.false_eq_true, ↓reduceIte, foldl_add_const]
      grind
    | succ r' =>
      have hr' : r' ≤ k := Nat.le_of_succ_le_succ hr
      have hEq : (List.finRange k).foldl (fun acc (i : Fin k) => acc + if decide ((i.succ).val < r' + 1) then (1 : Rat) else 0) 0 =
          (List.finRange k).foldl (fun acc (i : Fin k) => acc + if decide (i.val < r') then (1 : Rat) else 0) 0 := by
        simp only [Fin.val_succ, Nat.succ_lt_succ_iff]
      rw [hEq, ih r' hr']
      have hpos : decide ((0 : Fin (k + 1)).val < r' + 1) = true := by simp
      rw [hpos]
      have hcast : ((r' + 1 : Nat) : Rat) = (r' : Rat) + 1 := by
        rw [Rat.natCast_add]; rfl
      rw [hcast]
      grind

theorem keptCount_topKKeep {N : Nat} (r : Nat) (hr : r ≤ N) :
    keptCount (topKKeep (N := N) r) = (r : Rat) := by
  unfold keptCount topKKeep finSum
  exact foldl_count_lt_prefix N r hr

theorem topk_ga_selection_optimal {N : Nat} (imp : Fin N → Rat) (keep : Fin N → Bool) (r : Nat)
    (hr : r ≤ N)
    (hnonneg : ∀ i, 0 ≤ imp i)
    (hsorted : ∀ i j : Fin N, i.val ≤ j.val → imp j ≤ imp i)
    (hbudget : keptCount keep = (r : Rat)) :
    residualDistillError imp (topKKeep r) ≤ residualDistillError imp keep := by
  have hret : retainedImportance imp keep ≤ retainedImportance imp (topKKeep r) := by
    by_cases hrN : r < N
    · let p : Rat := imp ⟨r, hrN⟩
      have hlagr : 0 ≤ finSum (fun i =>
          ((if topKKeep r i then (1 : Rat) else 0) - (if keep i then (1 : Rat) else 0)) * (imp i - p)) := by
        apply finSum_nonneg
        intro i
        unfold topKKeep
        by_cases hi : i.val < r
        · have hip : p ≤ imp i := hsorted i ⟨r, hrN⟩ (Nat.le_of_lt hi)
          rw [decide_eq_true hi]
          cases keep i <;> grind
        · have hpi : imp i ≤ p := hsorted ⟨r, hrN⟩ i (Nat.not_lt.mp hi)
          rw [decide_eq_false hi]
          cases keep i <;> grind
      have hexpand : finSum (fun i =>
          ((if topKKeep (N := N) r i then (1 : Rat) else 0) - (if keep i then (1 : Rat) else 0)) * (imp i - p)) =
          retainedImportance imp (topKKeep (N := N) r) - retainedImportance imp keep -
          p * (keptCount (topKKeep (N := N) r) - keptCount keep) := by
        unfold retainedImportance keptCount
        have hstep1 : (fun i =>
            ((if topKKeep r i then (1 : Rat) else 0) - (if keep i then (1 : Rat) else 0)) * (imp i - p)) =
            (fun i => ((if topKKeep r i then imp i else 0) + (-(1 : Rat)) * (if keep i then imp i else 0)) +
              ((-p) * (if topKKeep r i then (1 : Rat) else 0) + p * (if keep i then (1 : Rat) else 0))) := by
          funext i
          cases topKKeep r i <;> cases keep i <;> grind
        rw [hstep1, finSum_add, finSum_add, finSum_add, finSum_scale, finSum_scale, finSum_scale]
        grind
      rw [hexpand, keptCount_topKKeep r hr, hbudget] at hlagr
      grind
    · have hrEq : r = N := Nat.le_antisymm hr (Nat.not_lt.mp hrN)
      subst hrEq
      unfold retainedImportance
      apply finSum_le
      intro i
      unfold topKKeep
      rw [decide_eq_true i.isLt]
      have hi0 := hnonneg i
      cases keep i <;> grind
  have h1 := retained_plus_residual imp (topKKeep r)
  have h2 := retained_plus_residual imp keep
  grind

theorem vecNormSq_nonneg {d : Nat} (v : Fin d → Rat) : 0 ≤ vecNormSq v := by
  unfold vecNormSq vecDot
  apply finSum_nonneg
  intro i
  by_cases h : 0 ≤ v i
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -v i := by grind
    have hmul := Rat.mul_nonneg hneg hneg
    grind

theorem vecNormSq_eq_zero_imp_dot_zero {d : Nat} (u v : Fin d → Rat) (hv : vecNormSq v = 0) :
    vecDot u v = 0 := by
  have hall : ∀ i : Fin d, v i = 0 := by
    intro i
    apply Classical.byContradiction
    intro hne
    have hpos : 0 < v i * v i := by
      by_cases h : 0 < v i
      · exact Rat.mul_pos h h
      · have hneg : 0 < -v i := by grind
        have hmul := Rat.mul_pos hneg hneg
        grind
    have hle : finSum (fun j => if j = i then v i * v i else 0) ≤ vecNormSq v := by
      unfold vecNormSq vecDot
      apply finSum_le
      intro j
      by_cases hji : j = i
      · subst hji; simp
      · simp only [hji, ↓reduceIte]
        by_cases hj : 0 ≤ v j
        · exact Rat.mul_nonneg hj hj
        · have hn : 0 ≤ -v j := by grind
          have hm := Rat.mul_nonneg hn hn
          grind
    rw [finSum_single_point] at hle
    grind
  unfold vecDot
  have hzero : (fun i => u i * v i) = (fun _ => (0 : Rat)) := by
    funext i
    rw [hall i]
    grind
  rw [hzero]
  unfold finSum
  rw [foldl_add_const]
  grind

theorem cauchy_schwarz_sq {d : Nat} (u v : Fin d → Rat) :
    vecDot u v * vecDot u v ≤ vecNormSq u * vecNormSq v := by
  by_cases hv0 : vecNormSq v = 0
  · rw [vecNormSq_eq_zero_imp_dot_zero u v hv0, hv0]
    grind
  · have hvpos : 0 < vecNormSq v := by
      have hnn := vecNormSq_nonneg v
      grind
    let a : Rat := vecNormSq v
    let b : Rat := vecDot u v
    have hquad : 0 ≤ vecNormSq (fun i => a * u i - b * v i) := vecNormSq_nonneg _
    have hexp : vecNormSq (fun i => a * u i - b * v i) =
        a * (a * vecNormSq u - b * b) := by
      unfold vecNormSq vecDot
      have hpt : (fun i => (a * u i - b * v i) * (a * u i - b * v i)) =
          (fun i => (a * a) * (u i * u i) + ((-2 * a * b) * (u i * v i) + (b * b) * (v i * v i))) := by
        funext i; grind
      rw [hpt, finSum_add, finSum_add, finSum_scale, finSum_scale, finSum_scale]
      change (a * a) * vecNormSq u + ((-2 * a * b) * b + (b * b) * a) = a * (a * vecNormSq u - b * b)
      grind
    rw [hexp] at hquad
    apply Classical.byContradiction
    intro hlt
    have hneg : a * vecNormSq u - b * b < 0 := by grind
    have hprod : a * (a * vecNormSq u - b * b) < 0 := by
      have hpos : 0 < -(a * vecNormSq u - b * b) := by grind
      have hmul := Rat.mul_pos hvpos hpos
      grind
    grind

theorem rat_sq_le_imp_bounds {x b : Rat} (hb : 0 ≤ b) (hsq : x * x ≤ b * b) :
    -b ≤ x ∧ x ≤ b := by
  constructor
  · apply Classical.byContradiction
    intro h
    have hlt : b < -x := by grind
    have hmul : b * b < (-x) * (-x) := by
      have h1 : b * b ≤ (-x) * b := Rat.mul_le_mul_of_nonneg_right (by grind) hb
      have h2 : (-x) * b < (-x) * (-x) := by
        have hpos : 0 < -x := by grind
        have hdiff : 0 < (-x) - b := by grind
        have hp := Rat.mul_pos hpos hdiff
        grind
      grind
    grind
  · apply Classical.byContradiction
    intro h
    have hlt : b < x := by grind
    have hmul : b * b < x * x := by
      have h1 : b * b ≤ x * b := Rat.mul_le_mul_of_nonneg_right (by grind) hb
      have hpos : 0 < x := by grind
      have hdiff : 0 < x - b := by grind
      have hp := Rat.mul_pos hpos hdiff
      grind
    grind

theorem dot_distillation_perturbation_bound {d : Nat}
    (qT qS dT dS : Fin d → Rat) (eps : Rat)
    (heps : 0 ≤ eps)
    (hqT : vecNormSq qT ≤ 1)
    (hdS : vecNormSq dS ≤ 1)
    (hqErr : vecNormSq (fun i => qS i - qT i) ≤ eps * eps)
    (hdErr : vecNormSq (fun i => dS i - dT i) ≤ eps * eps) :
    -(2 * eps) ≤ vecDot qS dS - vecDot qT dT ∧ vecDot qS dS - vecDot qT dT ≤ 2 * eps := by
  have hdecomp : vecDot qS dS - vecDot qT dT =
      vecDot (fun i => qS i - qT i) dS + vecDot qT (fun i => dS i - dT i) := by
    unfold vecDot
    rw [← finSum_add]
    have hadd := finSum_add (fun i => (qS i - qT i) * dS i + qT i * (dS i - dT i)) (fun i => qT i * dT i)
    have hpt : (fun i => ((qS i - qT i) * dS i + qT i * (dS i - dT i)) + qT i * dT i) =
        (fun i => qS i * dS i) := by
      funext i; grind
    rw [hpt] at hadd
    grind
  have hcs1 : vecDot (fun i => qS i - qT i) dS * vecDot (fun i => qS i - qT i) dS ≤ eps * eps := by
    have h1 := cauchy_schwarz_sq (fun i => qS i - qT i) dS
    have hnn := vecNormSq_nonneg (fun i => qS i - qT i)
    have h2 : vecNormSq (fun i => qS i - qT i) * vecNormSq dS ≤ vecNormSq (fun i => qS i - qT i) * 1 :=
      Rat.mul_le_mul_of_nonneg_left hdS hnn
    grind
  have hcs2 : vecDot qT (fun i => dS i - dT i) * vecDot qT (fun i => dS i - dT i) ≤ eps * eps := by
    have h1 := cauchy_schwarz_sq qT (fun i => dS i - dT i)
    have hnn := vecNormSq_nonneg (fun i => dS i - dT i)
    have h2 : vecNormSq qT * vecNormSq (fun i => dS i - dT i) ≤ 1 * vecNormSq (fun i => dS i - dT i) :=
      Rat.mul_le_mul_of_nonneg_right hqT hnn
    grind
  have hb1 := rat_sq_le_imp_bounds heps hcs1
  have hb2 := rat_sq_le_imp_bounds heps hcs2
  rw [hdecomp]
  constructor <;> grind

theorem hybrid_distillation_ranking_preservation {d : Nat}
    (qT qS dTpos dSpos dTneg dSneg : Fin d → Rat) (eps : Rat)
    (heps : 0 ≤ eps)
    (hqT : vecNormSq qT ≤ 1)
    (hdSp : vecNormSq dSpos ≤ 1)
    (hdSn : vecNormSq dSneg ≤ 1)
    (hqErr : vecNormSq (fun i => qS i - qT i) ≤ eps * eps)
    (hpErr : vecNormSq (fun i => dSpos i - dTpos i) ≤ eps * eps)
    (hnErr : vecNormSq (fun i => dSneg i - dTneg i) ≤ eps * eps)
    (hmargin : 4 * eps < vecDot qT dTpos - vecDot qT dTneg) :
    vecDot qS dSneg < vecDot qS dSpos := by
  have hbp := dot_distillation_perturbation_bound qT qS dTpos dSpos eps heps hqT hdSp hqErr hpErr
  have hbn := dot_distillation_perturbation_bound qT qS dTneg dSneg eps heps hqT hdSn hqErr hnErr
  grind

theorem foldl_max_lipschitz (xs ys : List Rat) (ax ay delta : Rat)
    (hlen : xs.length = ys.length)
    (hinit : -delta ≤ ax - ay ∧ ax - ay ≤ delta)
    (hpair : ∀ i : Nat, (hi1 : i < xs.length) → (hi2 : i < ys.length) →
      -delta ≤ xs[i] - ys[i] ∧ xs[i] - ys[i] ≤ delta) :
    -delta ≤ xs.foldl max ax - ys.foldl max ay ∧ xs.foldl max ax - ys.foldl max ay ≤ delta := by
  induction xs generalizing ys ax ay with
  | nil =>
    cases ys with
    | nil => exact hinit
    | cons _ _ => simp at hlen
  | cons x xs' ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ys' =>
      simp only [List.foldl_cons]
      have hlen' : xs'.length = ys'.length := Nat.succ.inj hlen
      have hxy := hpair 0 (by simp) (by simp)
      simp only [List.getElem_cons_zero] at hxy
      have hnext : -delta ≤ max ax x - max ay y ∧ max ax x - max ay y ≤ delta := by
        grind
      have hpair' : ∀ i : Nat, (hi1 : i < xs'.length) → (hi2 : i < ys'.length) →
          -delta ≤ xs'[i] - ys'[i] ∧ xs'[i] - ys'[i] ≤ delta := by
        intro i hi1 hi2
        have hp := hpair (i + 1) (Nat.succ_lt_succ hi1) (Nat.succ_lt_succ hi2)
        simp only [List.getElem_cons_succ] at hp
        exact hp
      exact ih ys' (max ax x) (max ay y) hlen' hnext hpair'

theorem maxSim_lipschitz {d K : Nat}
    (qT qS : Fin d → Rat) (DT DS : Fin K → Fin d → Rat) (eps : Rat)
    (heps : 0 ≤ eps)
    (hqT : vecNormSq qT ≤ 1)
    (hDS : ∀ k, vecNormSq (DS k) ≤ 1)
    (hqErr : vecNormSq (fun i => qS i - qT i) ≤ eps * eps)
    (hDErr : ∀ k, vecNormSq (fun i => DS k i - DT k i) ≤ eps * eps) :
    -(2 * eps) ≤ maxSim qS DS - maxSim qT DT ∧ maxSim qS DS - maxSim qT DT ≤ 2 * eps := by
  unfold maxSim
  cases hfr : List.finRange K with
  | nil =>
    simp [listMax]
    grind
  | cons k0 ks =>
    simp only [List.map_cons, listMax]
    have h0 := dot_distillation_perturbation_bound qT qS (DT k0) (DS k0) eps heps hqT (hDS k0) hqErr (hDErr k0)
    apply foldl_max_lipschitz (ks.map (fun k => vecDot qS (DS k))) (ks.map (fun k => vecDot qT (DT k)))
      (vecDot qS (DS k0)) (vecDot qT (DT k0)) (2 * eps)
    · simp
    · exact h0
    · intro i hi1 hi2
      simp only [List.getElem_map]
      have hk : i < ks.length := by simpa using hi1
      exact dot_distillation_perturbation_bound qT qS (DT ks[i]) (DS ks[i]) eps heps hqT (hDS ks[i]) hqErr (hDErr ks[i])

theorem hybrid_multivector_maxsim_preservation {d K : Nat}
    (qT qS : Fin d → Rat)
    (DTpos DSpos DTneg DSneg : Fin K → Fin d → Rat) (eps : Rat)
    (heps : 0 ≤ eps)
    (hqT : vecNormSq qT ≤ 1)
    (hDSp : ∀ k, vecNormSq (DSpos k) ≤ 1)
    (hDSn : ∀ k, vecNormSq (DSneg k) ≤ 1)
    (hqErr : vecNormSq (fun i => qS i - qT i) ≤ eps * eps)
    (hpErr : ∀ k, vecNormSq (fun i => DSpos k i - DTpos k i) ≤ eps * eps)
    (hnErr : ∀ k, vecNormSq (fun i => DSneg k i - DTneg k i) ≤ eps * eps)
    (hmargin : 4 * eps < maxSim qT DTpos - maxSim qT DTneg) :
    maxSim qS DSneg < maxSim qS DSpos := by
  have hbp := maxSim_lipschitz qT qS DTpos DSpos eps heps hqT hDSp hqErr hpErr
  have hbn := maxSim_lipschitz qT qS DTneg DSneg eps heps hqT hDSn hqErr hnErr
  grind

def fullTransformerCost (totalHeads seqLen : Nat) : Rat :=
  (totalHeads : Rat) * (seqLen : Rat) * (seqLen : Rat)

def hybridCost (totalHeads retainedHeads seqLen headDim : Nat) : Rat :=
  (retainedHeads : Rat) * (seqLen : Rat) * (seqLen : Rat) +
  ((totalHeads - retainedHeads : Nat) : Rat) * (seqLen : Rat) * (headDim : Rat)

theorem hybrid_compute_strictly_beats_full_transformer
    (totalHeads retainedHeads seqLen headDim : Nat)
    (hr : retainedHeads < totalHeads)
    (hL : headDim < seqLen) :
    hybridCost totalHeads retainedHeads seqLen headDim < fullTransformerCost totalHeads seqLen := by
  unfold hybridCost fullTransformerCost
  have hdiff_nat : retainedHeads + (totalHeads - retainedHeads) = totalHeads :=
    Nat.add_sub_of_le (Nat.le_of_lt hr)
  have hcast : ((totalHeads : Nat) : Rat) = (retainedHeads : Rat) + ((totalHeads - retainedHeads : Nat) : Rat) := by
    rw [← Rat.natCast_add, hdiff_nat]
  have hpos_rem : (0 : Rat) < ((totalHeads - retainedHeads : Nat) : Rat) := by
    have hnat : 0 < totalHeads - retainedHeads := Nat.sub_pos_of_lt hr
    exact Rat.natCast_pos.mpr hnat
  have hpos_L : (0 : Rat) < (seqLen : Rat) := by
    have hnat : 0 < seqLen := Nat.lt_of_le_of_lt (Nat.zero_le headDim) hL
    exact Rat.natCast_pos.mpr hnat
  have hpos_gap : (0 : Rat) < (seqLen : Rat) - (headDim : Rat) := by
    have hsub : headDim + (seqLen - headDim) = seqLen := Nat.add_sub_of_le (Nat.le_of_lt hL)
    have hcastL : (seqLen : Rat) = (headDim : Rat) + ((seqLen - headDim : Nat) : Rat) := by
      rw [← Rat.natCast_add, hsub]
    have hpos_diff : (0 : Rat) < ((seqLen - headDim : Nat) : Rat) :=
      Rat.natCast_pos.mpr (Nat.sub_pos_of_lt hL)
    grind
  have hmul1 : 0 < ((totalHeads - retainedHeads : Nat) : Rat) * (seqLen : Rat) :=
    Rat.mul_pos hpos_rem hpos_L
  have hmul2 : 0 < (((totalHeads - retainedHeads : Nat) : Rat) * (seqLen : Rat)) * ((seqLen : Rat) - (headDim : Rat)) :=
    Rat.mul_pos hmul1 hpos_gap
  rw [hcast]
  grind

theorem hybrid_ga_strictly_beats_pure_ssm_copy (alpha gamma : Rat)
    (h0 : 0 ≤ alpha) (h1 : alpha < 1) (hgamma : 0 < gamma) :
    ∃ L0 : Nat, ∀ L : Nat, L0 ≤ L → ratPow alpha L < gamma := by
  rcases exponential_prefix_oblivion h0 h1 hgamma with ⟨L0, hL0⟩
  refine ⟨L0, fun L hge => ?_⟩
  have hpow_mono : ∀ k : Nat, ratPow alpha (L0 + k) ≤ ratPow alpha L0 := by
    intro k
    induction k with
    | zero => simp [Nat.add_zero]
    | succ k' ih =>
      have hadd : L0 + (k' + 1) = (L0 + k') + 1 := Nat.add_assoc L0 k' 1
      rw [hadd, ratPow]
      have hnn : 0 ≤ ratPow alpha (L0 + k') := ratPow_nonneg h0 (L0 + k')
      have hstep : alpha * ratPow alpha (L0 + k') ≤ 1 * ratPow alpha (L0 + k') :=
        Rat.mul_le_mul_of_nonneg_right (by grind) hnn
      grind
  have hdecomp : L0 + (L - L0) = L := Nat.add_sub_of_le hge
  have hle := hpow_mono (L - L0)
  rw [hdecomp] at hle
  grind

structure LayerBound where
  lip : Rat
  localErr : Rat

def prodLip : List LayerBound → Rat
  | [] => 1
  | b :: bs => b.lip * prodLip bs

def propagateError (e0 : Rat) : List LayerBound → Rat
  | [] => e0
  | b :: bs => propagateError (b.lip * e0 + b.localErr) bs

def telescopedErrorSum : List LayerBound → Rat
  | [] => 0
  | b :: bs => prodLip bs * b.localErr + telescopedErrorSum bs

theorem layerwise_distillation_error_telescoping (e0 : Rat) (layers : List LayerBound) :
    propagateError e0 layers = prodLip layers * e0 + telescopedErrorSum layers := by
  induction layers generalizing e0 with
  | nil =>
    simp only [propagateError, prodLip, telescopedErrorSum]
    grind
  | cons b bs ih =>
    simp only [propagateError, prodLip, telescopedErrorSum]
    rw [ih (b.lip * e0 + b.localErr)]
    grind

theorem prodLip_nonneg (layers : List LayerBound) (hlip : ∀ b ∈ layers, 0 ≤ b.lip) :
    0 ≤ prodLip layers := by
  induction layers with
  | nil => simp [prodLip]; grind
  | cons b bs ih =>
    simp only [prodLip]
    have hb : 0 ≤ b.lip := hlip b (by simp)
    have hbs : 0 ≤ prodLip bs := ih (fun x hx => hlip x (by simp [hx]))
    exact Rat.mul_nonneg hb hbs

theorem stage1_layer_alignment_reduces_global_error (l1 l2 : List LayerBound)
    (hlen : l1.length = l2.length)
    (hlip_eq : ∀ i : Nat, (h1 : i < l1.length) → (h2 : i < l2.length) → l1[i].lip = l2[i].lip)
    (hlip_nn : ∀ b ∈ l1, 0 ≤ b.lip)
    (herr_le : ∀ i : Nat, (h1 : i < l1.length) → (h2 : i < l2.length) → l1[i].localErr ≤ l2[i].localErr) :
    telescopedErrorSum l1 ≤ telescopedErrorSum l2 := by
  induction l1 generalizing l2 with
  | nil =>
    cases l2 with
    | nil => simp [telescopedErrorSum]
    | cons _ _ => simp at hlen
  | cons b1 bs1 ih =>
    cases l2 with
    | nil => simp at hlen
    | cons b2 bs2 =>
      simp only [telescopedErrorSum]
      have hlen' : bs1.length = bs2.length := Nat.succ.inj hlen
      have hlip_eq' : ∀ i : Nat, (h1 : i < bs1.length) → (h2 : i < bs2.length) → bs1[i].lip = bs2[i].lip := by
        intro i h1 h2
        have h := hlip_eq (i + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2)
        simpa using h
      have herr_le' : ∀ i : Nat, (h1 : i < bs1.length) → (h2 : i < bs2.length) → bs1[i].localErr ≤ bs2[i].localErr := by
        intro i h1 h2
        have h := herr_le (i + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2)
        simpa using h
      have hlip_nn' : ∀ b ∈ bs1, 0 ≤ b.lip := fun b hb => hlip_nn b (by simp [hb])
      have hprod_eq : prodLip bs1 = prodLip bs2 := by
        clear ih herr_le herr_le' hlip_eq hlip_nn hlip_nn' b1 b2 hlen
        induction bs1 generalizing bs2 with
        | nil =>
          cases bs2 with
          | nil => rfl
          | cons _ _ => simp at hlen'
        | cons x xs ihp =>
          cases bs2 with
          | nil => simp at hlen'
          | cons y ys =>
            simp only [prodLip]
            have h0 : x.lip = y.lip := by
              have h := hlip_eq' 0 (by simp) (by simp)
              simpa using h
            have hrest : prodLip xs = prodLip ys := ihp ys (Nat.succ.inj hlen') (fun i h1 h2 => by
              have h := hlip_eq' (i + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2)
              simpa using h)
            rw [h0, hrest]
      have hb_err : b1.localErr ≤ b2.localErr := by
        have h := herr_le 0 (by simp) (by simp)
        simpa using h
      have hprod_nn : 0 ≤ prodLip bs1 := prodLip_nonneg bs1 hlip_nn'
      have hterm1 : prodLip bs1 * b1.localErr ≤ prodLip bs2 * b2.localErr := by
        rw [← hprod_eq]
        exact Rat.mul_le_mul_of_nonneg_left hb_err hprod_nn
      have hterm2 := ih bs2 hlen' hlip_eq' hlip_nn' herr_le'
      grind

end QuaSAR
