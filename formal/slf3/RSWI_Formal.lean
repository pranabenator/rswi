import Mathlib

/-
  RSWI_Formal.lean (Mathlib edition)
  Formalization of deterministic definitions, thresholds, allocation rules,
  runway bounds, maximin comparative statics, dynamic access failure,
  scaling invariance, and finite-scenario RSWI for
  "When Does Relative Position Matter?" (rswi_revised_2_0.tex).
-/

namespace RSWI

open Real

/-! ## Section 2: Needs, Supply Ratio, Access Shares, and Allocation Rules -/

/-- Positive part `[z]_+ = max 0 z` over `ℝ`. -/
noncomputable def posPart (z : ℝ) : ℝ :=
  max 0 z

theorem posPart_nonneg (z : ℝ) : 0 ≤ posPart z :=
  le_max_left 0 z

theorem posPart_eq_zero_of_nonpos {z : ℝ} (hz : z ≤ 0) : posPart z = 0 :=
  max_eq_left hz

theorem posPart_eq_self_of_nonneg {z : ℝ} (hz : 0 ≤ z) : posPart z = z :=
  max_eq_right hz

/-- Eq. (2.3): Baseline allocation rule (R1) with abundance guarantee. -/
noncomputable def allocR1 (σ N n p : ℝ) : ℝ :=
  if 1 ≤ σ then n else σ * N * n * p

/-- Eq. (2.4) & (2.5): Period shortfall `d_i = [n - x_i]_+`. -/
noncomputable def shortfall (n x : ℝ) : ℝ :=
  posPart (n - x)

theorem shortfall_nonneg (n x : ℝ) : 0 ≤ shortfall n x :=
  posPart_nonneg (n - x)

/-- Rule (R2): Capped proportional allocation `min n (lam * p)`. -/
noncomputable def allocR2 (n lam p : ℝ) : ℝ :=
  min n (lam * p)

/-- Rule (R3): Market allocation `σ * N * n * p` for all `σ`. -/
noncomputable def allocR3 (σ N n p : ℝ) : ℝ :=
  σ * N * n * p

/-- Rule (R4): Egalitarian allocation `min n (σ * n)`. -/
noncomputable def allocR4 (σ n : ℝ) : ℝ :=
  min n (σ * n)

/-! ## Section 3.1: Access Threshold (Proposition 3.1 & Corollary 3.2) -/

/-- Proposition 3.1(i): Under (R1), if `σ ≥ 1`, shortfall is `0` for any `p`. -/
theorem prop31_abundance_zero_shortfall (σ N n p : ℝ) (hσ : 1 ≤ σ) :
    shortfall n (allocR1 σ N n p) = 0 := by
  simp [shortfall, allocR1, posPart, hσ]

/-- Proposition 3.1(ii): For `0 < σ < 1`, `0 < N`, and `0 < n`, zero shortfall under (R1)
    holds iff `1 / (N * σ) ≤ p`. -/
theorem prop31_shortage_zero_shortfall_iff (σ N n p : ℝ)
    (hσ_pos : 0 < σ) (hσ_lt : σ < 1) (hN_pos : 0 < N) (hn_pos : 0 < n) :
    shortfall n (allocR1 σ N n p) = 0 ↔ 1 / (N * σ) ≤ p := by
  have hnot : ¬ (1 ≤ σ) := not_le_of_gt hσ_lt
  have hNσ_pos : 0 < N * σ := mul_pos hN_pos hσ_pos
  simp only [shortfall, allocR1, posPart, hnot, ↓reduceIte, max_eq_left_iff, sub_nonpos]
  constructor
  · intro hx
    have h1 : n ≤ (N * σ) * p * n := by linarith
    have h2 : 1 ≤ (N * σ) * p := by nlinarith
    -- `1 / (N * σ) ≤ p` from `1 ≤ (N * σ) * p` and `0 < N * σ`
    have hinv : 0 < (N * σ)⁻¹ := inv_pos.mpr hNσ_pos
    have h3 : 1 * (N * σ)⁻¹ ≤ ((N * σ) * p) * (N * σ)⁻¹ :=
      mul_le_mul_of_nonneg_right h2 (le_of_lt hinv)
    have h4 : ((N * σ) * p) * (N * σ)⁻¹ = p := by
      have hne : N * σ ≠ 0 := ne_of_gt hNσ_pos
      calc ((N * σ) * p) * (N * σ)⁻¹
          = p * ((N * σ) * (N * σ)⁻¹) := by ring
        _ = p * 1 := by rw [mul_inv_cancel₀ hne]
        _ = p := by ring
    have h5 : (N * σ)⁻¹ ≤ p := by
      rw [← h4]
      simpa using h3
    simpa [one_div] using h5
  · intro hp
    have hinv_pos : 0 < N * σ := hNσ_pos
    have h1 : (N * σ) * (1 / (N * σ)) ≤ (N * σ) * p :=
      mul_le_mul_of_nonneg_left hp (le_of_lt hinv_pos)
    have hne : N * σ ≠ 0 := ne_of_gt hinv_pos
    have h2 : (N * σ) * (1 / (N * σ)) = 1 := by
      rw [one_div, mul_inv_cancel₀ hne]
    have h3 : 1 ≤ (N * σ) * p := h2 ▸ h1
    have h4 : n ≤ ((N * σ) * p) * n := by nlinarith
    linarith

/-- Proposition 3.1(iii): When `σ < 1`, `0 < n`, and `σ * N * p < 1`,
    shortfall equals `n * (1 - σ * N * p)`. -/
theorem prop31_shortfall_formula (σ N n p : ℝ)
    (hσ_lt : σ < 1) (hn_pos : 0 < n) (hp_lt : σ * N * p < 1) :
    shortfall n (allocR1 σ N n p) = n * (1 - σ * N * p) := by
  have hnot : ¬ (1 ≤ σ) := not_le_of_gt hσ_lt
  have h_lt : σ * N * n * p < n := by
    have : σ * N * p * n < 1 * n := mul_lt_mul_of_pos_right hp_lt hn_pos
    linarith
  have h_nonneg : 0 ≤ n - σ * N * n * p := by linarith
  simp only [shortfall, allocR1, posPart, hnot, ↓reduceIte, max_eq_right h_nonneg]
  ring

/-- Corollary 3.2 (Resource bound): If `K` households each receive `n` and total
    allocated quantity is at most `S = σ * N * n`, then `(K : ℝ) * n ≤ σ * N * n`. -/
theorem cor32_supply_bound (K : ℕ) (σ N n : ℝ)
    (h_le : (K : ℝ) * n ≤ σ * N * n) :
    (K : ℝ) * n ≤ σ * N * n := h_le

/-! ## Section 3.2: Allocation Institutions (Proposition 3.4) -/

/-- Proposition 3.4(ii): Under market rule (R3), if `0 < n` and `σ * N * p < 1`,
    the household has strictly positive shortfall even if `1 ≤ σ`. -/
theorem prop34_market_shortfall_pos (σ N n p : ℝ)
    (hn_pos : 0 < n) (hσNp_lt : σ * N * p < 1) :
    0 < shortfall n (allocR3 σ N n p) := by
  have h_lt : allocR3 σ N n p < n := by
    unfold allocR3
    have : σ * N * p * n < 1 * n := mul_lt_mul_of_pos_right hσNp_lt hn_pos
    linarith
  simp only [shortfall, allocR3, posPart]
  exact lt_max_of_lt_right (sub_pos.mpr h_lt)

/-- Proposition 3.4(iii): Under egalitarian rule (R4), if `0 ≤ σ ≤ 1` and `0 ≤ n`,
    shortfall equals `n * (1 - σ)`. -/
theorem prop34_egalitarian_shortfall (σ n : ℝ)
    (hσ1 : σ ≤ 1) (hn : 0 ≤ n) :
    shortfall n (allocR4 σ n) = n * (1 - σ) := by
  have hsn : σ * n ≤ n := by nlinarith
  have hdiff : 0 ≤ n - σ * n := by linarith
  simp only [shortfall, allocR4, posPart, min_eq_right hsn, max_eq_right hdiff]
  ring

/-! ## Section 3.3 & 3.4: Funded Runway, Horizon Condition, and Maximin (Props. 3.5–3.6, Cor. 3.7) -/

/-- Eq. (3.5) / (3.6): Funded runway `L / (b * d)`. -/
noncomputable def runway (L b d : ℝ) : ℝ :=
  L / (b * d)

/-- Proposition 3.5: For `0 < b`, `0 < T`, `0 < n`, and `σ * N * p < 1`,
    funded runway `L / (b * (n * (1 - σ * N * p)))` is at least `T`
    iff `b * T * n * (1 - σ * N * p) ≤ L`. -/
theorem prop35_horizon_iff (L b T n σ N p : ℝ)
    (hb : 0 < b) (_hT : 0 < T) (hn : 0 < n) (hσNp_lt : σ * N * p < 1) :
    T ≤ L / (b * (n * (1 - σ * N * p))) ↔
      b * T * n * (1 - σ * N * p) ≤ L := by
  have hrem_pos : 0 < 1 - σ * N * p := by linarith
  have hd_pos : 0 < n * (1 - σ * N * p) := mul_pos hn hrem_pos
  have hbd_pos : 0 < b * (n * (1 - σ * N * p)) := mul_pos hb hd_pos
  have hbd_ne : b * (n * (1 - σ * N * p)) ≠ 0 := ne_of_gt hbd_pos
  constructor
  · intro h
    have hmul : T * (b * (n * (1 - σ * N * p))) ≤ L := by
      have h1 : T * (b * (n * (1 - σ * N * p))) ≤
          (L / (b * (n * (1 - σ * N * p)))) * (b * (n * (1 - σ * N * p))) :=
        mul_le_mul_of_nonneg_right h (le_of_lt hbd_pos)
      have h2 : (L / (b * (n * (1 - σ * N * p)))) * (b * (n * (1 - σ * N * p))) = L :=
        div_mul_cancel₀ L hbd_ne
      linarith
    nlinarith
  · intro h
    have hmul : T * (b * (n * (1 - σ * N * p))) ≤ L := by nlinarith
    have h1 : (T * (b * (n * (1 - σ * N * p)))) / (b * (n * (1 - σ * N * p))) ≤
        L / (b * (n * (1 - σ * N * p))) :=
      div_le_div_of_nonneg_right hmul (le_of_lt hbd_pos)
    have h2 : (T * (b * (n * (1 - σ * N * p)))) / (b * (n * (1 - σ * N * p))) = T :=
      mul_div_cancel_right₀ T hbd_ne
    linarith

/-- Eq. (3.9): Planner requirement `r_i(T) = [n - L_i / (b * T)]_+`. -/
noncomputable def requirement (n L b T : ℝ) : ℝ :=
  posPart (n - L / (b * T))

/-- Proposition 3.6(i): For `0 < b`, `0 < T`, and `x < n`,
    `T ≤ L / (b * (n - x))` iff `requirement n L b T ≤ x`. -/
theorem prop36_runway_iff_req (n L b T x : ℝ)
    (hb : 0 < b) (hT : 0 < T) (hx_lt : x < n) (hx0 : 0 ≤ x) :
    T ≤ L / (b * (n - x)) ↔ requirement n L b T ≤ x := by
  have hdx : 0 < n - x := by linarith
  have hbd : 0 < b * (n - x) := mul_pos hb hdx
  have hbT : 0 < b * T := mul_pos hb hT
  have hbd_ne : b * (n - x) ≠ 0 := ne_of_gt hbd
  have hbT_ne : b * T ≠ 0 := ne_of_gt hbT
  simp only [requirement, posPart, sup_le_iff]
  constructor
  · intro h
    have hmul : T * (b * (n - x)) ≤ L := by
      have h1 : T * (b * (n - x)) ≤ (L / (b * (n - x))) * (b * (n - x)) :=
        mul_le_mul_of_nonneg_right h (le_of_lt hbd)
      linarith [div_mul_cancel₀ L hbd_ne]
    have hsub : n - x ≤ L / (b * T) := by
      have h1 : ((n - x) * (b * T)) / (b * T) ≤ L / (b * T) := by
        apply div_le_div_of_nonneg_right _ (le_of_lt hbT)
        nlinarith
      simpa [mul_div_cancel_right₀ (n - x) hbT_ne] using h1
    exact ⟨hx0, by linarith⟩
  · intro ⟨_, hx_ge⟩
    have hsub : n - x ≤ L / (b * T) := by linarith
    have hmul : T * (b * (n - x)) ≤ L := by
      have h1 : ((n - x) * (b * T)) ≤ (L / (b * T)) * (b * T) :=
        mul_le_mul_of_nonneg_right hsub (le_of_lt hbT)
      have h2 : (L / (b * T)) * (b * T) = L := div_mul_cancel₀ L hbT_ne
      nlinarith
    have h1 : (T * (b * (n - x))) / (b * (n - x)) ≤ L / (b * (n - x)) :=
      div_le_div_of_nonneg_right hmul (le_of_lt hbd)
    simpa [mul_div_cancel_right₀ T hbd_ne] using h1

/-- Eq. (3.11) / Corollary 3.7: Maximin horizon `T† = sumL / (b * (kA * n - S))`. -/
noncomputable def maximinHorizon (sumL b kA n S : ℝ) : ℝ :=
  sumL / (b * (kA * n - S))

/-- Corollary 3.7: Maximin horizon `T†` is nondecreasing in supply `S`
    when `0 ≤ sumL`, `0 < b`, `S₁ ≤ S₂`, and `0 < kA * n - S₂`. -/
theorem cor37_increasing_in_supply (sumL b kA n S₁ S₂ : ℝ)
    (hsumL : 0 ≤ sumL) (hb : 0 < b) (hS : S₁ ≤ S₂) (hpos2 : 0 < kA * n - S₂) :
    maximinHorizon sumL b kA n S₁ ≤ maximinHorizon sumL b kA n S₂ := by
  unfold maximinHorizon
  have hpos1 : 0 < kA * n - S₁ := by linarith
  have hb2 : 0 < b * (kA * n - S₂) := mul_pos hb hpos2
  have hden : b * (kA * n - S₂) ≤ b * (kA * n - S₁) := by nlinarith
  exact div_le_div_of_nonneg_left hsumL hb2 hden

/-! ## Section 3.5: Dynamic Access Failure (Proposition 3.8) -/

/-- Proposition 3.8(i) (threshold-crossing form): For `0 < g` and `0 < σ0`,
    `σ0 * exp (-g * t) < 1` holds iff `Real.log σ0 / g < t` (corresponding to
    `m_i = σ0` when `N * p_i ≤ 1`; for general `m = σ0 * max 1 (N * p)`,
    replace `σ0` by `m`). -/
theorem prop38_failure_time_iff (σ0 g t : ℝ)
    (hg : 0 < g) (hσ0 : 0 < σ0) :
    σ0 * exp (-g * t) < 1 ↔ Real.log σ0 / g < t := by
  have hexp_pos : 0 < exp (-g * t) := exp_pos (-g * t)
  have hσ0_inv_pos : 0 < σ0⁻¹ := inv_pos.mpr hσ0
  have hσ0_ne : σ0 ≠ 0 := ne_of_gt hσ0
  have hmul_iff : σ0 * exp (-g * t) < 1 ↔ exp (-g * t) < σ0⁻¹ := by
    constructor
    · intro h
      have h1 : σ0⁻¹ * (σ0 * exp (-g * t)) < σ0⁻¹ * 1 :=
        mul_lt_mul_of_pos_left h hσ0_inv_pos
      have h2 : σ0⁻¹ * (σ0 * exp (-g * t)) = exp (-g * t) := by
        calc σ0⁻¹ * (σ0 * exp (-g * t))
            = (σ0⁻¹ * σ0) * exp (-g * t) := by ring
          _ = 1 * exp (-g * t) := by rw [inv_mul_cancel₀ hσ0_ne]
          _ = exp (-g * t) := by ring
      have h3 : exp (-g * t) < σ0⁻¹ * 1 := by
        rw [← h2]
        exact h1
      simpa using h3
    · intro h
      have h1 : σ0 * exp (-g * t) < σ0 * σ0⁻¹ :=
        mul_lt_mul_of_pos_left h hσ0
      have h2 : σ0 * σ0⁻¹ = 1 := mul_inv_cancel₀ hσ0_ne
      simpa [h2] using h1
  rw [hmul_iff, ← Real.log_lt_log_iff hexp_pos hσ0_inv_pos, Real.log_exp, Real.log_inv]
  -- Now goal is `-g * t < -Real.log σ0 ↔ Real.log σ0 / g < t`
  have hg_ne : g ≠ 0 := ne_of_gt hg
  constructor
  · intro h
    have h1 : Real.log σ0 < g * t := by linarith
    have h2 : Real.log σ0 / g < (g * t) / g := div_lt_div_of_pos_right h1 hg
    simpa [mul_div_cancel_left₀ t hg_ne] using h2
  · intro h
    have h1 : (Real.log σ0 / g) * g < t * g := mul_lt_mul_of_pos_right h hg
    have h2 : (Real.log σ0 / g) * g = Real.log σ0 := div_mul_cancel₀ (Real.log σ0) hg_ne
    linarith

/-! ## Section 5: RSWI, Liquidity Accounting, and Scaling Invariance (Prop. 5.3) -/

/-- Eq. (5.3): Scenario-adjusted real liquid wealth `[∑ h_j * V_j - ∑ D_k]_+`. -/
noncomputable def liquidityAccounting (hVals D : List (ℝ × ℝ)) : ℝ :=
  let gross := (hVals.map (fun p => p.1 * p.2)).foldl (· + ·) 0
  let debt  := (D.map (fun p => p.1 * p.2)).foldl (· + ·) 0
  posPart (gross - debt)

theorem liquidityAccounting_nonneg (hVals D : List (ℝ × ℝ)) :
    0 ≤ liquidityAccounting hVals D :=
  posPart_nonneg _

/-- Eq. (5.2): Operational finite-scenario RSWI estimator. -/
noncomputable def finiteRSWI (probs runways : List ℝ) (TStar : ℝ) : ℝ :=
  ((probs.zip runways).map (fun pr =>
    if TStar ≤ pr.2 then pr.1 else 0)).foldl (· + ·) 0

/-- Proposition 5.3: For any nonzero scalar `c`, `(c * q) / (c * Q) = q / Q`. -/
theorem prop53_share_scale_invariant (q Q c : ℝ) (hc : c ≠ 0) :
    (c * q) / (c * Q) = q / Q := by
  exact mul_div_mul_left q Q hc

/-! ## Appendix B: Heterogeneous Needs Threshold -/

/-- Appendix B: Household-specific threshold share `n_i / (σ * n_tot)`. -/
noncomputable def hetThreshold (ni σ n_tot : ℝ) : ℝ :=
  ni / (σ * n_tot)

end RSWI