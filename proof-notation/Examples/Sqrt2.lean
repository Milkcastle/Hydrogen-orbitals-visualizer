/-
√2 의 무리성, 산술 핵심(Th)만. Mathlib 없이 Lean 4 코어로. omega 미사용
(omega 는 Classical 을 끌어와 배지를 C 로 올린다: v0.2 첫 CI 에서 확인).
  Th : ¬ ∃ q p : ℕ, 0 < q ∧ p·p = 2·(q·q)
SPN 대응
  L2 parity_cases  : Nat.mod_two_eq_zero_or_one (코어)
  L4 even_of_sq    : 2 ∣ n² → 2 ∣ n
  L4 descent       : (p,q) 해 ⇒ (p/2, q/2) 해, 0 < q/2 < q
  L4 no_sol_below  : ∀ N, q < N → 해 없음   (N 에 대한 Ind)
  L1 Th
-/
import Lean2SPN

namespace SPN.Sqrt2

/-- [L4] n² 짝 ⇒ n 짝. -/
theorem even_of_sq (n : Nat) (h : n * n % 2 = 0) : n % 2 = 0 := by
  rcases Nat.mod_two_eq_zero_or_one n with h0 | h1
  · exact h0
  · have hm := Nat.mul_mod n n 2
    rw [h1] at hm
    rw [hm] at h
    exact absurd h (by decide)

/-- [L4] 무한강하 한 걸음: p² = 2q², q > 0 ⇒ (p/2)² = 2(q/2)², 0 < q/2 < q. -/
theorem descent (q p : Nat) (hq : 0 < q) (hpq : p * p = 2 * (q * q)) :
    0 < q / 2 ∧ q / 2 < q ∧ (p / 2) * (p / 2) = 2 * ((q / 2) * (q / 2)) := by
  have h3 : p * p % 2 = 0 := by
    rw [hpq]; exact Nat.mul_mod_right 2 _
  have h4 : p = 2 * (p / 2) := by
    have e := Nat.div_add_mod p 2
    rw [even_of_sq p h3, Nat.add_zero] at e
    exact e.symm
  have h5 : q * q = 2 * ((p / 2) * (p / 2)) := by
    have e : 2 * (p / 2) * (2 * (p / 2)) = 2 * (2 * ((p / 2) * (p / 2))) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm (p / 2) 2 (p / 2)]
    have h : 2 * (2 * ((p / 2) * (p / 2))) = 2 * (q * q) := by
      rw [← e, ← h4]; exact hpq
    exact (Nat.eq_of_mul_eq_mul_left (by decide) h).symm
  have h6 : q * q % 2 = 0 := by
    rw [h5]; exact Nat.mul_mod_right 2 _
  have h7 : q = 2 * (q / 2) := by
    have e := Nat.div_add_mod q 2
    rw [even_of_sq q h6, Nat.add_zero] at e
    exact e.symm
  have h8 : 0 < q / 2 ∧ q / 2 < q := by
    refine ⟨Nat.pos_of_ne_zero fun h0 => ?_, Nat.div_lt_self hq (by decide)⟩
    rw [h0, Nat.mul_zero] at h7
    exact Nat.lt_irrefl 0 (h7 ▸ hq)
  have h9 : (p / 2) * (p / 2) = 2 * ((q / 2) * (q / 2)) := by
    have e : 2 * (q / 2) * (2 * (q / 2)) = 2 * (2 * ((q / 2) * (q / 2))) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm (q / 2) 2 (q / 2)]
    have h : 2 * (2 * ((q / 2) * (q / 2))) = 2 * ((p / 2) * (p / 2)) := by
      rw [← e, ← h7]; exact h5
    exact (Nat.eq_of_mul_eq_mul_left (by decide) h).symm
  exact ⟨h8.1, h8.2, h9⟩

/-- [L4] q < N 인 해는 없다. N 에 대한 귀납. -/
theorem no_sol_below : ∀ N q p : Nat, q < N → 0 < q → p * p ≠ 2 * (q * q) := by
  intro N
  induction N with
  | zero => intro q p h; exact absurd h (Nat.not_lt_zero q)
  | succ N ih =>
    intro q p hN hq hpq
    have d := descent q p hq hpq
    have hlt : q / 2 < N := Nat.lt_of_lt_of_le d.2.1 (Nat.le_of_lt_succ hN)
    exact ih (q / 2) (p / 2) hlt d.1 d.2.2

/-- [L1] ¬∃ q p, 0 < q ∧ p² = 2q². -/
theorem Th : ¬ ∃ q p : Nat, 0 < q ∧ p * p = 2 * (q * q) :=
  fun h => h.elim fun q hq => hq.elim fun p hp =>
    no_sol_below (q + 1) q p (Nat.lt_succ_self q) hp.1 hp.2

end SPN.Sqrt2

#print axioms SPN.Sqrt2.Th
#spn SPN.Sqrt2.Th => "out/sqrt2.spn.json"
