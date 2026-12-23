namespace QuaSAR

structure SSMEntry where
  decay : Rat
  input : Rat

def ssmStep (h : Rat) (e : SSMEntry) : Rat :=
  e.decay * h + e.input

def ssmRun (h0 : Rat) : List SSMEntry → Rat
  | [] => h0
  | e :: es => ssmRun (ssmStep h0 e) es

def prodDecay : List SSMEntry → Rat
  | [] => 1
  | e :: es => e.decay * prodDecay es

structure AffineMap where
  scale : Rat
  shift : Rat

def AffineMap.id : AffineMap := ⟨1, 0⟩

def AffineMap.apply (f : AffineMap) (h : Rat) : Rat :=
  f.scale * h + f.shift

def AffineMap.compose (g f : AffineMap) : AffineMap :=
  ⟨g.scale * f.scale, g.scale * f.shift + g.shift⟩

def entryToAffine (e : SSMEntry) : AffineMap :=
  ⟨e.decay, e.input⟩

def blockAffine : List SSMEntry → AffineMap
  | [] => AffineMap.id
  | e :: es => AffineMap.compose (blockAffine es) (entryToAffine e)

def blockInnovation (hPrev : Rat) (block : List SSMEntry) : Rat :=
  ssmRun hPrev block - prodDecay block * hPrev

def ratPow (a : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => a * ratPow a n

theorem rat_div_self {a : Rat} (ha : a ≠ 0) : a / a = 1 := by
  have h := Rat.div_mul_cancel (a := a) ha
  have h1 : (a / a) * a = 1 * a := by grind
  have h2 := congrArg (fun z => z * a⁻¹) h1
  have h3 : a * a⁻¹ = 1 := Rat.mul_inv_cancel a ha
  grind

theorem rat_div_le_iff {a b c : Rat} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  constructor
  · intro h
    have hmul := Rat.mul_le_mul_of_nonneg_right h (by grind : 0 ≤ b)
    have hne : b ≠ 0 := by grind
    rw [Rat.div_mul_cancel hne] at hmul
    exact hmul
  · intro h
    have hinv : 0 < b⁻¹ := Rat.inv_pos.mpr hb
    have hmul := Rat.mul_le_mul_of_nonneg_right h (by grind : 0 ≤ b⁻¹)
    have hne : b ≠ 0 := by grind
    have h1 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hne
    have h2 : a / b = a * b⁻¹ := by
      have hc : (a / b) * b = a := Rat.div_mul_cancel hne
      have hd := congrArg (fun z => z * b⁻¹) hc
      grind
    grind

theorem rat_le_max_left (a b : Rat) : a ≤ max a b := by
  grind

theorem rat_le_max_right (a b : Rat) : b ≤ max a b := by
  grind

theorem affine_compose_assoc (h g f : AffineMap) :
    AffineMap.compose (AffineMap.compose h g) f =
    AffineMap.compose h (AffineMap.compose g f) := by
  cases h; cases g; cases f
  simp only [AffineMap.compose, AffineMap.mk.injEq]
  constructor <;> grind

theorem affine_apply_compose (g f : AffineMap) (x : Rat) :
    (AffineMap.compose g f).apply x = g.apply (f.apply x) := by
  cases g; cases f
  simp only [AffineMap.compose, AffineMap.apply]
  grind

theorem ssmRun_eq_affine_linear (h0 : Rat) (xs : List SSMEntry) :
    ssmRun h0 xs = prodDecay xs * h0 + ssmRun 0 xs := by
  induction xs generalizing h0 with
  | nil =>
    simp only [ssmRun, prodDecay]
    grind
  | cons e es ih =>
    simp only [ssmRun, ssmStep, prodDecay]
    rw [ih (e.decay * h0 + e.input), ih (e.decay * 0 + e.input)]
    grind

theorem blockAffine_apply_eq_ssmRun (h0 : Rat) (xs : List SSMEntry) :
    (blockAffine xs).apply h0 = ssmRun h0 xs := by
  induction xs generalizing h0 with
  | nil =>
    simp only [blockAffine, AffineMap.id, AffineMap.apply, ssmRun]
    grind
  | cons e es ih =>
    simp only [blockAffine, ssmRun]
    rw [affine_apply_compose, ih]
    simp [entryToAffine, AffineMap.apply, ssmStep]

theorem ssmRun_append (h0 : Rat) (xs ys : List SSMEntry) :
    ssmRun h0 (xs ++ ys) = ssmRun (ssmRun h0 xs) ys := by
  induction xs generalizing h0 with
  | nil => rfl
  | cons e es ih =>
    simp only [List.cons_append, ssmRun]
    exact ih (ssmStep h0 e)

theorem prodDecay_append (xs ys : List SSMEntry) :
    prodDecay (xs ++ ys) = prodDecay xs * prodDecay ys := by
  induction xs with
  | nil =>
    simp only [List.nil_append, prodDecay]
    grind
  | cons e es ih =>
    simp only [List.cons_append, prodDecay, ih]
    grind

theorem blockInnovation_eq_zero_init (hPrev : Rat) (block : List SSMEntry) :
    blockInnovation hPrev block = ssmRun 0 block := by
  unfold blockInnovation
  rw [ssmRun_eq_affine_linear hPrev block]
  grind

theorem blockInnovation_distractor_invariance
    (prefix1 prefix2 block : List SSMEntry) :
    blockInnovation (ssmRun 0 prefix1) block =
    blockInnovation (ssmRun 0 prefix2) block := by
  rw [blockInnovation_eq_zero_init, blockInnovation_eq_zero_init]

def foldBlocks (h0 : Rat) : List (List SSMEntry) → Rat
  | [] => h0
  | b :: bs => foldBlocks (prodDecay b * h0 + ssmRun 0 b) bs

theorem telescoping_block_decomposition (h0 : Rat) (blocks : List (List SSMEntry)) :
    ssmRun h0 blocks.flatten = foldBlocks h0 blocks := by
  induction blocks generalizing h0 with
  | nil =>
    simp [ssmRun, foldBlocks]
  | cons b bs ih =>
    simp only [List.flatten_cons, foldBlocks]
    rw [ssmRun_append, ssmRun_eq_affine_linear h0 b, ih]

theorem prefix_sensitivity_exact (u0 : Rat) (rest : List SSMEntry) :
    ssmRun u0 rest - ssmRun 0 rest = prodDecay rest * u0 := by
  rw [ssmRun_eq_affine_linear u0 rest]
  grind

theorem ratPow_nonneg {a : Rat} (ha : 0 ≤ a) (n : Nat) : 0 ≤ ratPow a n := by
  induction n with
  | zero =>
    simp only [ratPow]
    grind
  | succ k ih =>
    simp only [ratPow]
    exact Rat.mul_nonneg ha ih

theorem ratPow_pos {a : Rat} (ha : 0 < a) (n : Nat) : 0 < ratPow a n := by
  induction n with
  | zero =>
    simp only [ratPow]
    grind
  | succ k ih =>
    simp only [ratPow]
    exact Rat.mul_pos ha ih

theorem ratPow_le_ratPow {a b : Rat} (ha : 0 ≤ a) (hab : a ≤ b) (n : Nat) :
    ratPow a n ≤ ratPow b n := by
  induction n with
  | zero =>
    simp only [ratPow]
    grind
  | succ k ih =>
    simp only [ratPow]
    have h1 : a * ratPow a k ≤ b * ratPow a k :=
      Rat.mul_le_mul_of_nonneg_right hab (ratPow_nonneg ha k)
    have hb : 0 ≤ b := by grind
    have h2 : b * ratPow a k ≤ b * ratPow b k :=
      Rat.mul_le_mul_of_nonneg_left ih hb
    grind

theorem prodDecay_nonneg (xs : List SSMEntry)
    (hnonneg : ∀ e ∈ xs, 0 ≤ e.decay) : 0 ≤ prodDecay xs := by
  induction xs with
  | nil =>
    simp only [prodDecay]
    grind
  | cons e es ih =>
    simp only [prodDecay]
    have he : 0 ≤ e.decay := hnonneg e (by simp)
    have hes : 0 ≤ prodDecay es := ih (fun x hx => hnonneg x (by simp [hx]))
    exact Rat.mul_nonneg he hes

theorem prodDecay_le_pow (xs : List SSMEntry) (alpha : Rat)
    (hnonneg : ∀ e ∈ xs, 0 ≤ e.decay)
    (hbound : ∀ e ∈ xs, e.decay ≤ alpha) :
    prodDecay xs ≤ ratPow alpha xs.length := by
  induction xs with
  | nil =>
    simp only [prodDecay, List.length_nil, ratPow]
    grind
  | cons e es ih =>
    simp only [prodDecay, List.length_cons, ratPow]
    have he0 : 0 ≤ e.decay := hnonneg e (by simp)
    have hea : e.decay ≤ alpha := hbound e (by simp)
    have ha0 : 0 ≤ alpha := by grind
    have hes0 : 0 ≤ prodDecay es := prodDecay_nonneg es (fun x hx => hnonneg x (by simp [hx]))
    have hesb : prodDecay es ≤ ratPow alpha es.length :=
      ih (fun x hx => hnonneg x (by simp [hx])) (fun x hx => hbound x (by simp [hx]))
    have h1 : e.decay * prodDecay es ≤ alpha * prodDecay es :=
      Rat.mul_le_mul_of_nonneg_right hea hes0
    have h2 : alpha * prodDecay es ≤ alpha * ratPow alpha es.length :=
      Rat.mul_le_mul_of_nonneg_left hesb ha0
    grind

theorem bernoulli_ineq {d : Rat} (hd : 0 ≤ d) (n : Nat) :
    1 + (n : Rat) * d ≤ ratPow (1 + d) n := by
  induction n with
  | zero =>
    simp only [ratPow]
    grind
  | succ k ih =>
    simp only [ratPow]
    have h1 : 0 ≤ 1 + d := by grind
    have hstep : (1 + d) * (1 + (k : Rat) * d) ≤ (1 + d) * ratPow (1 + d) k :=
      Rat.mul_le_mul_of_nonneg_left ih h1
    have hquad : 0 ≤ (k : Rat) * (d * d) := by
      have hk : (0 : Rat) ≤ (k : Rat) := Rat.natCast_le_natCast.mpr (Nat.zero_le k)
      exact Rat.mul_nonneg hk (Rat.mul_nonneg hd hd)
    have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by
      rw [Rat.natCast_add]
      rfl
    rw [hcast]
    grind

theorem ratPow_mul_inv {a : Rat} (ha : a ≠ 0) (n : Nat) :
    ratPow a n * ratPow a⁻¹ n = 1 := by
  induction n with
  | zero =>
    simp only [ratPow]
    grind
  | succ k ih =>
    simp only [ratPow]
    have hmul : a * a⁻¹ = 1 := Rat.mul_inv_cancel a ha
    calc
      a * ratPow a k * (a⁻¹ * ratPow a⁻¹ k)
          = (a * a⁻¹) * (ratPow a k * ratPow a⁻¹ k) := by grind
      _ = 1 * 1 := by rw [hmul, ih]
      _ = 1 := by grind

theorem rat_exists_nat_gt (x : Rat) : ∃ n : Nat, x < (n : Rat) := by
  refine ⟨x.num.natAbs + 1, ?_⟩
  rw [Rat.lt_iff]
  have hden_pos : 0 < x.den := x.den_pos
  have h1 : x.num ≤ (x.num.natAbs : Int) := Int.le_natAbs
  have h2 : (1 : Int) ≤ (x.den : Int) := by omega
  have h4 : ((x.num.natAbs : Int) + 1) * 1 ≤ ((x.num.natAbs : Int) + 1) * (x.den : Int) :=
    Int.mul_le_mul_of_nonneg_left h2 (by omega)
  have hcast_num : (((x.num.natAbs + 1 : Nat) : Rat)).num = (x.num.natAbs : Int) + 1 := by
    change (((x.num.natAbs + 1 : Nat) : Int)) = (x.num.natAbs : Int) + 1
    omega
  have hcast_den : (((x.num.natAbs + 1 : Nat) : Rat)).den = 1 := rfl
  rw [hcast_num, hcast_den]
  omega

theorem exponential_prefix_oblivion {alpha eps : Rat}
    (ha0 : 0 ≤ alpha) (ha1 : alpha < 1) (heps : 0 < eps) :
    ∃ L : Nat, ratPow alpha L < eps := by
  by_cases hzero : alpha = 0
  · refine ⟨1, ?_⟩
    rw [hzero]
    simp only [ratPow]
    grind
  · have hapos : 0 < alpha := by grind
    have hinv_gt : 1 < alpha⁻¹ := by
      have h1 : alpha * alpha⁻¹ = 1 := Rat.mul_inv_cancel alpha hzero
      exact Classical.byContradiction (fun hle => by
        have h3 : alpha⁻¹ ≤ 1 := by grind
        have h4 : alpha * alpha⁻¹ ≤ alpha * 1 := Rat.mul_le_mul_of_nonneg_left h3 ha0
        grind)
    let d : Rat := alpha⁻¹ - 1
    have hd_pos : 0 < d := by grind
    obtain ⟨n, hn⟩ := rat_exists_nat_gt (eps⁻¹ / d)
    refine ⟨n, ?_⟩
    have hdn : eps⁻¹ < (n : Rat) * d := by
      have h1 := (Rat.div_lt_iff hd_pos).mp hn
      grind
    have hbern : 1 + (n : Rat) * d ≤ ratPow alpha⁻¹ n := by
      have hEq : 1 + d = alpha⁻¹ := by grind
      rw [← hEq]
      exact bernoulli_ineq (by grind) n
    have hpow_gt : eps⁻¹ < ratPow alpha⁻¹ n := by grind
    have hpow_pos : 0 < ratPow alpha n := ratPow_pos hapos n
    have hprod : ratPow alpha n * ratPow alpha⁻¹ n = 1 := ratPow_mul_inv hzero n
    have heps_ne : eps ≠ 0 := by grind
    have hmul_lt : ratPow alpha n * eps⁻¹ < ratPow alpha n * ratPow alpha⁻¹ n :=
      Rat.mul_lt_mul_of_pos_left hpow_gt hpow_pos
    rw [hprod] at hmul_lt
    have hmul_eps : ratPow alpha n * eps⁻¹ * eps < 1 * eps :=
      Rat.mul_lt_mul_of_pos_right hmul_lt heps
    have hcancel : eps⁻¹ * eps = 1 := Rat.inv_mul_cancel eps heps_ne
    have hlhs : ratPow alpha n * eps⁻¹ * eps = ratPow alpha n := by
      calc
        ratPow alpha n * eps⁻¹ * eps = ratPow alpha n * (eps⁻¹ * eps) := by grind
        _ = ratPow alpha n * 1 := by rw [hcancel]
        _ = ratPow alpha n := by grind
    grind

end QuaSAR
