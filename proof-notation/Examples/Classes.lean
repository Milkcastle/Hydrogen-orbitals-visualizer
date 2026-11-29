/- M1 분류기 점검용: 기대값을 주석에 적는다. -/
import Lean2SPN

namespace SPN.Classes
/-- 기대: Δ₀ -/
theorem d0 : ∀ x : Nat, x < 5 → x * 0 = 0 := fun x _ => Nat.mul_zero x
/-- 기대: Σ₁ -/
theorem s1 : ∃ m : Nat, m * m = 4 := ⟨2, rfl⟩
/-- 기대: Π₂ -/
theorem p2 : ∀ n : Nat, ∃ m, n < m := fun n => ⟨n + 1, Nat.lt_succ_self n⟩
/-- 기대: 비산술 (List) -/
theorem na : ∀ l : List Nat, l ++ [] = l := List.append_nil
end SPN.Classes

#spn SPN.Classes.d0 => "out/d0.spn.json"
#spn SPN.Classes.s1 => "out/s1.spn.json"
#spn SPN.Classes.p2 => "out/p2.spn.json"
#spn SPN.Classes.na => "out/na.spn.json"
