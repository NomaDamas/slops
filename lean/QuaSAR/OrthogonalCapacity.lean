import QuaSAR.SignRankSeparation
import QuaSAR.QueryConditionedReadout

namespace QuaSAR

def participationRatio (K : Nat) (offDiagEnergy : Rat) : Rat :=
  ((K : Rat) * (K : Rat)) / ((K : Rat) + offDiagEnergy)

theorem participationRatio_antitone {K : Nat} (hK : 0 < K)
    {E1 E2 : Rat} (hE1 : 0 ≤ E1) (hlt : E1 < E2) :
    participationRatio K E2 < participationRatio K E1 := by
  unfold participationRatio
  have hKpos : (0 : Rat) < (K : Rat) := Rat.natCast_lt_natCast.mpr hK
  have hK2pos : 0 < (K : Rat) * (K : Rat) := Rat.mul_pos hKpos hKpos
  have hd1 : 0 < (K : Rat) + E1 := by grind
  have hd2 : 0 < (K : Rat) + E2 := by grind
  have hdprod : 0 < ((K : Rat) + E1) * ((K : Rat) + E2) := Rat.mul_pos hd1 hd2
  have hcross : (K : Rat) * (K : Rat) * ((K : Rat) + E1) <
      (K : Rat) * (K : Rat) * ((K : Rat) + E2) :=
    Rat.mul_lt_mul_of_pos_left (by grind) hK2pos
  exact Classical.byContradiction (fun hge => by
    have hle : ((K : Rat) * (K : Rat)) / ((K : Rat) + E1) ≤
        ((K : Rat) * (K : Rat)) / ((K : Rat) + E2) := by grind
    have hmul := Rat.mul_le_mul_of_nonneg_right hle (by grind : 0 ≤ ((K : Rat) + E1) * ((K : Rat) + E2))
    have hd1ne : (K : Rat) + E1 ≠ 0 := by grind
    have hd2ne : (K : Rat) + E2 ≠ 0 := by grind
    have hl : ((K : Rat) * (K : Rat)) / ((K : Rat) + E1) * (((K : Rat) + E1) * ((K : Rat) + E2)) =
        (K : Rat) * (K : Rat) * ((K : Rat) + E2) := by
      calc
        ((K : Rat) * (K : Rat)) / ((K : Rat) + E1) * (((K : Rat) + E1) * ((K : Rat) + E2))
            = (((K : Rat) * (K : Rat)) / ((K : Rat) + E1) * ((K : Rat) + E1)) * ((K : Rat) + E2) := by grind
        _ = (K : Rat) * (K : Rat) * ((K : Rat) + E2) := by rw [Rat.div_mul_cancel hd1ne]
    have hr : ((K : Rat) * (K : Rat)) / ((K : Rat) + E2) * (((K : Rat) + E1) * ((K : Rat) + E2)) =
        (K : Rat) * (K : Rat) * ((K : Rat) + E1) := by
      calc
        ((K : Rat) * (K : Rat)) / ((K : Rat) + E2) * (((K : Rat) + E1) * ((K : Rat) + E2))
            = ((K : Rat) + E1) * (((K : Rat) * (K : Rat)) / ((K : Rat) + E2) * ((K : Rat) + E2)) := by grind
        _ = ((K : Rat) + E1) * ((K : Rat) * (K : Rat)) := by rw [Rat.div_mul_cancel hd2ne]
        _ = (K : Rat) * (K : Rat) * ((K : Rat) + E1) := by grind
    rw [hl, hr] at hmul
    grind)

theorem participationRatio_at_zero {K : Nat} (hK : 0 < K) :
    participationRatio K 0 = (K : Rat) := by
  unfold participationRatio
  have hKpos : (0 : Rat) < (K : Rat) := Rat.natCast_lt_natCast.mpr hK
  have hKne : (K : Rat) ≠ 0 := by grind
  have hzero : (K : Rat) + 0 = (K : Rat) := by grind
  rw [hzero]
  have hmul : (((K : Rat) * (K : Rat)) / (K : Rat)) * (K : Rat) = (K : Rat) * (K : Rat) :=
    Rat.div_mul_cancel hKne
  have hinv := congrArg (fun z => z * (K : Rat)⁻¹) hmul
  have hc : (K : Rat) * (K : Rat)⁻¹ = 1 := Rat.mul_inv_cancel (K : Rat) hKne
  grind

theorem participationRatio_at_collapse {K : Nat} (hK : 0 < K) :
    participationRatio K ((K : Rat) * ((K : Rat) - 1)) = 1 := by
  unfold participationRatio
  have hKpos : (0 : Rat) < (K : Rat) := Rat.natCast_lt_natCast.mpr hK
  have hK2ne : (K : Rat) * (K : Rat) ≠ 0 := by
    have : 0 < (K : Rat) * (K : Rat) := Rat.mul_pos hKpos hKpos
    grind
  have hden : (K : Rat) + (K : Rat) * ((K : Rat) - 1) = (K : Rat) * (K : Rat) := by grind
  rw [hden]
  exact rat_div_self hK2ne

theorem participationRatio_eq_max_iff {K : Nat} (hK : 0 < K)
    {E : Rat} (hE : 0 ≤ E) :
    participationRatio K E = (K : Rat) ↔ E = 0 := by
  constructor
  · intro heq
    exact Classical.byContradiction (fun hne => by
      have hpos : 0 < E := by grind
      have hlt := participationRatio_antitone hK (by grind : (0 : Rat) ≤ 0) hpos
      rw [participationRatio_at_zero hK] at hlt
      grind)
  · intro h0
    subst h0
    exact participationRatio_at_zero hK

def ratAbs (x : Rat) : Rat :=
  if 0 ≤ x then x else -x

theorem ratAbs_nonneg (x : Rat) : 0 ≤ ratAbs x := by
  unfold ratAbs
  split <;> grind

theorem ratAbs_mul_bound (g c1 c2 : Rat) :
    -(ratAbs g * (c1 * c1 + c2 * c2)) ≤ 2 * (c1 * g * c2) := by
  have hsq1 : 0 ≤ (c1 + c2) * (c1 + c2) := by
    by_cases h : 0 ≤ c1 + c2
    · exact Rat.mul_nonneg h h
    · have hp := Rat.mul_nonneg (by grind : 0 ≤ -(c1 + c2)) (by grind : 0 ≤ -(c1 + c2))
      grind
  have hsq2 : 0 ≤ (c1 - c2) * (c1 - c2) := by
    by_cases h : 0 ≤ c1 - c2
    · exact Rat.mul_nonneg h h
    · have hp := Rat.mul_nonneg (by grind : 0 ≤ -(c1 - c2)) (by grind : 0 ≤ -(c1 - c2))
      grind
  have h2abs : 2 * (c1 * c2) ≤ c1 * c1 + c2 * c2 ∧ -(c1 * c1 + c2 * c2) ≤ 2 * (c1 * c2) := by
    constructor <;> grind
  unfold ratAbs
  split
  · rename_i hg
    have hmul := Rat.mul_le_mul_of_nonneg_left h2abs.2 hg
    grind
  · rename_i hg
    have hng : 0 ≤ -g := by grind
    have hmul := Rat.mul_le_mul_of_nonneg_left h2abs.1 hng
    grind

theorem gershgorin_strict_pos_def {K : Nat}
    (G : Fin K → Fin K → Rat)
    (hsym : ∀ i j, G i j = G j i)
    (hdiag : ∀ i, G i i = 1)
    (hdom : ∀ i, finSum (fun j => if j = i then 0 else ratAbs (G i j)) < 1)
    (c : Fin K → Rat)
    (hnonzero : ∃ i, c i ≠ 0) :
    0 < finSum (fun i => finSum (fun j => c i * G i j * c j)) := by
  have hrow_lower : ∀ i j : Fin K,
      (if j = i then 2 * (c i * c i) else -(ratAbs (G i j) * (c i * c i + c j * c j))) ≤
      2 * (c i * G i j * c j) := by
    intro i j
    by_cases hji : j = i
    · subst hji
      simp only [↓reduceIte, hdiag j]
      grind
    · simp only [hji, ↓reduceIte]
      exact ratAbs_mul_bound (G i j) (c i) (c j)
  have hsum_le :
      finSum (fun i => finSum (fun j =>
        if j = i then 2 * (c i * c i) else -(ratAbs (G i j) * (c i * c i + c j * c j)))) ≤
      finSum (fun i => finSum (fun j => 2 * (c i * G i j * c j))) :=
    finSum_le _ _ (fun i => finSum_le _ _ (fun j => hrow_lower i j))
  have hrhs :
      finSum (fun i => finSum (fun j => 2 * (c i * G i j * c j))) =
      2 * finSum (fun i => finSum (fun j => c i * G i j * c j)) := by
    have h1 : (fun i : Fin K => finSum (fun j : Fin K => 2 * (c i * G i j * c j))) =
        (fun i : Fin K => 2 * finSum (fun j : Fin K => c i * G i j * c j)) := by
      funext i
      exact finSum_scale 2 (fun j => c i * G i j * c j)
    rw [h1, finSum_scale]
  have hinner : (fun i : Fin K => finSum (fun j : Fin K =>
        if j = i then 2 * (c i * c i) else -(ratAbs (G i j) * (c i * c i + c j * c j)))) =
      (fun i : Fin K =>
        2 * (c i * c i)
        - finSum (fun j => if j = i then 0 else ratAbs (G i j)) * (c i * c i)
        - finSum (fun j => (if j = i then 0 else ratAbs (G i j)) * (c j * c j))) := by
    funext i
    have hsplit : (fun j : Fin K =>
        if j = i then 2 * (c i * c i) else -(ratAbs (G i j) * (c i * c i + c j * c j))) =
        (fun j : Fin K =>
          (if j = i then 2 * (c i * c i) else 0)
          - (if j = i then 0 else ratAbs (G i j)) * (c i * c i)
          - (if j = i then 0 else ratAbs (G i j)) * (c j * c j)) := by
      funext j
      by_cases hji : j = i
      · simp only [hji, ↓reduceIte]; grind
      · simp only [hji, ↓reduceIte]; grind
    rw [hsplit, finSum_sub, finSum_sub, finSum_indicator i (fun _ => 2 * (c i * c i))]
    have hfac : finSum (fun j => (if j = i then 0 else ratAbs (G i j)) * (c i * c i)) =
        finSum (fun j => if j = i then 0 else ratAbs (G i j)) * (c i * c i) := by
      have heq : (fun j => (if j = i then 0 else ratAbs (G i j)) * (c i * c i)) =
          (fun j => (c i * c i) * (if j = i then 0 else ratAbs (G i j))) := by
        funext j; grind
      rw [heq, finSum_scale]
      grind
    rw [hfac]
  have hlhs_decomp :
      finSum (fun i => finSum (fun j =>
        if j = i then 2 * (c i * c i) else -(ratAbs (G i j) * (c i * c i + c j * c j)))) =
      2 * finSum (fun i => c i * c i * (1 - finSum (fun j => if j = i then 0 else ratAbs (G i j)))) := by
    rw [hinner, finSum_sub, finSum_sub]
    have hsym_term :
        finSum (fun i => finSum (fun j => (if j = i then 0 else ratAbs (G i j)) * (c j * c j))) =
        finSum (fun i => finSum (fun j => if j = i then 0 else ratAbs (G i j)) * (c i * c i)) := by
      rw [finSum_swap]
      congr 1
      funext j
      have heq : (fun i => (if j = i then 0 else ratAbs (G i j)) * (c j * c j)) =
          (fun i => (c j * c j) * (if i = j then 0 else ratAbs (G j i))) := by
        funext i
        by_cases hij : i = j
        · subst hij; simp
        · have hji : j ≠ i := fun h => hij h.symm
          simp only [hij, hji, ↓reduceIte, hsym i j]
          grind
      rw [heq, finSum_scale]
      grind
    rw [hsym_term]
    rw [← finSum_scale 2 (fun i => c i * c i * (1 - finSum (fun j => if j = i then 0 else ratAbs (G i j))))]
    rw [← finSum_sub, ← finSum_sub]
    congr 1
    funext i
    grind
  have hterm_nonneg : ∀ i : Fin K,
      0 ≤ c i * c i * (1 - finSum (fun j => if j = i then 0 else ratAbs (G i j))) := by
    intro i
    have hsq : 0 ≤ c i * c i := by
      by_cases hc : 0 ≤ c i
      · exact Rat.mul_nonneg hc hc
      · have hnc : 0 ≤ -c i := by grind
        have hp := Rat.mul_nonneg hnc hnc
        grind
    have hgap : 0 < 1 - finSum (fun j => if j = i then 0 else ratAbs (G i j)) := by
      have := hdom i; grind
    exact Rat.mul_nonneg hsq (by grind)
  obtain ⟨i0, hi0⟩ := hnonzero
  have hterm_pos : 0 < c i0 * c i0 * (1 - finSum (fun j => if j = i0 then 0 else ratAbs (G i0 j))) := by
    have hsq : 0 < c i0 * c i0 := by
      by_cases hc : 0 < c i0
      · exact Rat.mul_pos hc hc
      · have hnc : 0 < -c i0 := by grind
        have hp := Rat.mul_pos hnc hnc
        grind
    have hgap : 0 < 1 - finSum (fun j => if j = i0 then 0 else ratAbs (G i0 j)) := by
      have := hdom i0; grind
    exact Rat.mul_pos hsq hgap
  have hstrict : 0 < finSum (fun i => c i * c i * (1 - finSum (fun j => if j = i then 0 else ratAbs (G i j)))) :=
    finSum_pos_of_nonneg_exists_pos _ hterm_nonneg ⟨i0, hterm_pos⟩
  rw [hlhs_decomp, hrhs] at hsum_le
  grind

end QuaSAR
