import QuaSAR.SignRankSeparation

namespace QuaSAR

def meanPool {K : Nat} (scores : Fin K → Rat) : Rat :=
  finSum scores / (K : Rat)

def weightedReadout {K : Nat} (scores weights : Fin K → Rat) : Rat :=
  finSum (fun k => weights k * scores k) / finSum weights

theorem chebyshev_monotone_sum_ineq {K : Nat}
    (x w : Fin K → Rat)
    (hmono : ∀ i j : Fin K, x i ≤ x j → w i ≤ w j) :
    finSum x * finSum w ≤ (K : Rat) * finSum (fun k => w k * x k) := by
  have hpair_nonneg : ∀ i j : Fin K, 0 ≤ (w i - w j) * (x i - x j) := by
    intro i j
    by_cases hij : x i ≤ x j
    · have hw : w i ≤ w j := hmono i j hij
      have hmul : 0 ≤ (w j - w i) * (x j - x i) := Rat.mul_nonneg (by grind) (by grind)
      grind
    · have hji : x j ≤ x i := by grind
      have hw : w j ≤ w i := hmono j i hji
      exact Rat.mul_nonneg (by grind) (by grind)
  have hdouble_nonneg : 0 ≤ finSum (fun i => finSum (fun j => (w i - w j) * (x i - x j))) :=
    finSum_nonneg _ (fun i => finSum_nonneg _ (fun j => hpair_nonneg i j))
  have hsplit : (fun i : Fin K => finSum (fun j : Fin K => (w i - w j) * (x i - x j))) =
      (fun i : Fin K =>
        (K : Rat) * (w i * x i) - w i * finSum x - x i * finSum w + finSum (fun j => w j * x j)) := by
    funext i
    have hterm : (fun j : Fin K => (w i - w j) * (x i - x j)) =
        (fun j : Fin K => w i * x i - w i * x j - w j * x i + w j * x j) := by
      funext j; grind
    rw [hterm, finSum_add, finSum_sub, finSum_sub, finSum_const]
    have h1 : finSum (fun j => w i * x j) = w i * finSum x := finSum_scale (w i) x
    have h2 : finSum (fun j => w j * x i) = x i * finSum w := by
      have heq : (fun j => w j * x i) = (fun j => x i * w j) := by funext j; grind
      rw [heq, finSum_scale]
    rw [h1, h2]
  have hexpand :
      finSum (fun i => finSum (fun j => (w i - w j) * (x i - x j))) =
      2 * ((K : Rat) * finSum (fun k => w k * x k) - finSum x * finSum w) := by
    rw [hsplit, finSum_add, finSum_sub, finSum_sub]
    rw [finSum_scale (K : Rat) (fun i => w i * x i)]
    have hs1 : finSum (fun i => w i * finSum x) = finSum x * finSum w := by
      have heq : (fun i => w i * finSum x) = (fun i => finSum x * w i) := by funext i; grind
      rw [heq, finSum_scale]
    have hs2 : finSum (fun i => x i * finSum w) = finSum w * finSum x := by
      have heq : (fun i => x i * finSum w) = (fun i => finSum w * x i) := by funext i; grind
      rw [heq, finSum_scale]
    rw [hs1, hs2, finSum_const]
    grind
  rw [hexpand] at hdouble_nonneg
  grind

theorem finSum_pos_of_nonneg_exists_pos {K : Nat} (f : Fin K → Rat)
    (hf : ∀ k, 0 ≤ f k) (hex : ∃ k, 0 < f k) : 0 < finSum f := by
  obtain ⟨k0, hk0⟩ := hex
  unfold finSum
  have hgen : ∀ (l : List (Fin K)),
      (∀ x ∈ l, 0 ≤ f x) → k0 ∈ l → 0 < l.foldl (fun acc x => acc + f x) 0 := by
    intro l hle hmem
    induction l with
    | nil => cases hmem
    | cons a as ih =>
      simp only [List.foldl_cons]
      rw [foldl_add_shift as f (0 + f a)]
      cases hmem with
      | head =>
        have has := foldl_add_nonneg as f (fun x hx => hle x (by simp [hx]))
        grind
      | tail _ htail =>
        have ha := hle a (by simp)
        have has := ih (fun x hx => hle x (by simp [hx])) htail
        grind
  exact hgen (List.finRange K) (fun x _ => hf x) (List.mem_finRange k0)

theorem qcsr_dominates_mean_pooling {K : Nat} (hK : 0 < K)
    (x w : Fin K → Rat)
    (hw_pos : ∀ k, 0 < w k)
    (hmono : ∀ i j : Fin K, x i ≤ x j → w i ≤ w j) :
    meanPool x ≤ weightedReadout x w := by
  unfold meanPool weightedReadout
  have hKpos : (0 : Rat) < (K : Rat) := Rat.natCast_lt_natCast.mpr hK
  have hWpos : 0 < finSum w :=
    finSum_pos_of_nonneg_exists_pos w (fun k => by have := hw_pos k; grind) ⟨⟨0, hK⟩, hw_pos ⟨0, hK⟩⟩
  have hcheb : finSum x * finSum w ≤ (K : Rat) * finSum (fun k => w k * x k) :=
    chebyshev_monotone_sum_ineq x w hmono
  have h1 : finSum x / (K : Rat) * ((K : Rat) * finSum w) = finSum x * finSum w := by
    have hKne : (K : Rat) ≠ 0 := by grind
    calc
      finSum x / (K : Rat) * ((K : Rat) * finSum w)
          = (finSum x / (K : Rat) * (K : Rat)) * finSum w := by grind
      _ = finSum x * finSum w := by rw [Rat.div_mul_cancel hKne]
  have h2 : finSum (fun k => w k * x k) / finSum w * ((K : Rat) * finSum w) =
      (K : Rat) * finSum (fun k => w k * x k) := by
    have hWne : finSum w ≠ 0 := by grind
    calc
      finSum (fun k => w k * x k) / finSum w * ((K : Rat) * finSum w)
          = (K : Rat) * (finSum (fun k => w k * x k) / finSum w * finSum w) := by grind
      _ = (K : Rat) * finSum (fun k => w k * x k) := by rw [Rat.div_mul_cancel hWne]
  have hKW : 0 < (K : Rat) * finSum w := Rat.mul_pos hKpos hWpos
  exact Classical.byContradiction (fun hlt => by
    have hrev : finSum (fun k => w k * x k) / finSum w < finSum x / (K : Rat) := by grind
    have hmul := Rat.mul_lt_mul_of_pos_right hrev hKW
    rw [h1, h2] at hmul
    grind)

theorem qcsr_bounded_by_upper {K : Nat} (hK : 0 < K)
    (x w : Fin K → Rat) (M : Rat)
    (hw_pos : ∀ k, 0 < w k)
    (hM : ∀ k, x k ≤ M) :
    weightedReadout x w ≤ M := by
  unfold weightedReadout
  have hWpos : 0 < finSum w :=
    finSum_pos_of_nonneg_exists_pos w (fun k => by have := hw_pos k; grind) ⟨⟨0, hK⟩, hw_pos ⟨0, hK⟩⟩
  have hle : finSum (fun k => w k * x k) ≤ finSum (fun k => w k * M) :=
    finSum_le _ _ (fun k => Rat.mul_le_mul_of_nonneg_left (hM k) (by have := hw_pos k; grind))
  have hscale : finSum (fun k => w k * M) = M * finSum w := by
    have heq : (fun k => w k * M) = (fun k => M * w k) := by funext k; grind
    rw [heq, finSum_scale]
  rw [hscale] at hle
  exact (rat_div_le_iff hWpos).mpr (by grind)

theorem needle_haystack_snr_dominance {K : Nat} (hK : 2 ≤ K)
    {S wHi wLo : Rat} (hS : 0 < S) (hwLo : 0 < wLo) (hwGap : wLo < wHi) :
    S / (K : Rat) < (wHi * S) / (wHi + ((K - 1 : Nat) : Rat) * wLo) ∧
    (wHi * S) / (wHi + ((K - 1 : Nat) : Rat) * wLo) < S := by
  have hKpos : (0 : Rat) < (K : Rat) := Rat.natCast_lt_natCast.mpr (show (0 : Nat) < K by omega)
  have hKm1_pos : (0 : Rat) < ((K - 1 : Nat) : Rat) := Rat.natCast_lt_natCast.mpr (show (0 : Nat) < K - 1 by omega)
  have hKm1_eq : ((K - 1 : Nat) : Rat) = (K : Rat) - 1 := by
    have hadd : (K - 1) + 1 = K := by omega
    have hcast : (((K - 1) + 1 : Nat) : Rat) = (K : Rat) := congrArg (fun z : Nat => (z : Rat)) hadd
    rw [Rat.natCast_add] at hcast
    grind
  have hden_pos : 0 < wHi + ((K - 1 : Nat) : Rat) * wLo := by
    have hprod : 0 < ((K - 1 : Nat) : Rat) * wLo := Rat.mul_pos hKm1_pos hwLo
    grind
  constructor
  · have hcross : S * (wHi + ((K - 1 : Nat) : Rat) * wLo) < (wHi * S) * (K : Rat) := by
      have hgap : 0 < ((K - 1 : Nat) : Rat) * (wHi - wLo) * S :=
        Rat.mul_pos (Rat.mul_pos hKm1_pos (by grind)) hS
      rw [hKm1_eq] at hgap ⊢
      grind
    have hprod_pos : 0 < (K : Rat) * (wHi + ((K - 1 : Nat) : Rat) * wLo) :=
      Rat.mul_pos hKpos hden_pos
    exact Classical.byContradiction (fun hle => by
      have hge : (wHi * S) / (wHi + ((K - 1 : Nat) : Rat) * wLo) ≤ S / (K : Rat) := by grind
      have hmul := Rat.mul_le_mul_of_nonneg_right hge (by grind : 0 ≤ (K : Rat) * (wHi + ((K - 1 : Nat) : Rat) * wLo))
      have hKne : (K : Rat) ≠ 0 := by grind
      have hDne : wHi + ((K - 1 : Nat) : Rat) * wLo ≠ 0 := by grind
      have hl : (wHi * S) / (wHi + ((K - 1 : Nat) : Rat) * wLo) * ((K : Rat) * (wHi + ((K - 1 : Nat) : Rat) * wLo)) =
          (wHi * S) * (K : Rat) := by
        calc
          (wHi * S) / (wHi + ((K - 1 : Nat) : Rat) * wLo) * ((K : Rat) * (wHi + ((K - 1 : Nat) : Rat) * wLo))
              = (K : Rat) * ((wHi * S) / (wHi + ((K - 1 : Nat) : Rat) * wLo) * (wHi + ((K - 1 : Nat) : Rat) * wLo)) := by grind
          _ = (K : Rat) * (wHi * S) := by rw [Rat.div_mul_cancel hDne]
          _ = (wHi * S) * (K : Rat) := by grind
      have hr : S / (K : Rat) * ((K : Rat) * (wHi + ((K - 1 : Nat) : Rat) * wLo)) =
          S * (wHi + ((K - 1 : Nat) : Rat) * wLo) := by
        calc
          S / (K : Rat) * ((K : Rat) * (wHi + ((K - 1 : Nat) : Rat) * wLo))
              = (S / (K : Rat) * (K : Rat)) * (wHi + ((K - 1 : Nat) : Rat) * wLo) := by grind
          _ = S * (wHi + ((K - 1 : Nat) : Rat) * wLo) := by rw [Rat.div_mul_cancel hKne]
      rw [hl, hr] at hmul
      grind)
  · rw [Rat.div_lt_iff hden_pos]
    have hrem : 0 < S * (((K - 1 : Nat) : Rat) * wLo) :=
      Rat.mul_pos hS (Rat.mul_pos hKm1_pos hwLo)
    grind

end QuaSAR
