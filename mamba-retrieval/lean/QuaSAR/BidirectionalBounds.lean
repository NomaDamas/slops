import QuaSAR.SSMRecurrence

namespace QuaSAR

theorem ratPow_antitone_exp {a : Rat} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    {m n : Nat} (hmn : m ≤ n) : ratPow a n ≤ ratPow a m := by
  induction hmn with
  | refl =>
    exact Rat.le_refl
  | @step k hmk ih =>
    simp only [ratPow]
    have hpow : 0 ≤ ratPow a k := ratPow_nonneg ha0 k
    have hmul : a * ratPow a k ≤ 1 * ratPow a k :=
      Rat.mul_le_mul_of_nonneg_right ha1 hpow
    grind

theorem ratPow_strict_antitone_exp {a : Rat} (ha0 : 0 < a) (ha1 : a < 1)
    {m n : Nat} (hmn : m < n) : ratPow a n < ratPow a m := by
  have hsucc : m + 1 ≤ n := hmn
  have hle : ratPow a n ≤ ratPow a (m + 1) :=
    ratPow_antitone_exp (by grind) (by grind) hsucc
  have hpos : 0 < ratPow a m := ratPow_pos ha0 m
  have hlt : a * ratPow a m < 1 * ratPow a m :=
    Rat.mul_lt_mul_of_pos_right ha1 hpos
  simp only [ratPow] at hle
  grind

theorem bidirectional_half_distance_bound (B t : Nat) (hB : 1 ≤ B) (ht : t < B) :
    Nat.min t (B - 1 - t) ≤ (B - 1) / 2 := by
  simp only [Nat.min_def]
  split <;> omega

theorem bidirectional_retention_lower_bound
    {beta : Rat} (hb0 : 0 ≤ beta) (hb1 : beta ≤ 1)
    (B t : Nat) (hB : 1 ≤ B) (ht : t < B) :
    ratPow beta ((B - 1) / 2) ≤ max (ratPow beta t) (ratPow beta (B - 1 - t)) := by
  have hmin : Nat.min t (B - 1 - t) ≤ (B - 1) / 2 :=
    bidirectional_half_distance_bound B t hB ht
  by_cases h : t ≤ B - 1 - t
  · have ht_le : t ≤ (B - 1) / 2 := by omega
    have hpow : ratPow beta ((B - 1) / 2) ≤ ratPow beta t :=
      ratPow_antitone_exp hb0 hb1 ht_le
    exact Rat.le_trans hpow (rat_le_max_left _ _)
  · have hr_le : B - 1 - t ≤ (B - 1) / 2 := by omega
    have hpow : ratPow beta ((B - 1) / 2) ≤ ratPow beta (B - 1 - t) :=
      ratPow_antitone_exp hb0 hb1 hr_le
    exact Rat.le_trans hpow (rat_le_max_right _ _)

theorem bidirectional_strictly_beats_causal_long_doc
    {beta : Rat} (hb0 : 0 < beta) (hb1 : beta < 1)
    (B L t : Nat) (hB : 1 ≤ B) (ht : t < B) (hlong : (B - 1) / 2 < L - 1) :
    ratPow beta (L - 1) < max (ratPow beta t) (ratPow beta (B - 1 - t)) := by
  have hstrict : ratPow beta (L - 1) < ratPow beta ((B - 1) / 2) :=
    ratPow_strict_antitone_exp hb0 hb1 hlong
  have hbi : ratPow beta ((B - 1) / 2) ≤ max (ratPow beta t) (ratPow beta (B - 1 - t)) :=
    bidirectional_retention_lower_bound (by grind) (by grind) B t hB ht
  grind

end QuaSAR
