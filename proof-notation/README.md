# proof-notation · Lean2SPN

Lean 4 선언 → **SPN**(층위 증명 체계) JSON → 기호 위주 HTML.

```
lake build Lean2SPN
lake env lean Examples/Sqrt2.lean          # #spn … => "out/sqrt2.spn.json"
python3 render/spn_render.py out/sqrt2.spn.json --meta Examples/Sqrt2.meta.json -o out/sqrt2.spn.html
```

| 층 | Lean 에서 읽는 곳 |
|---|---|
| M0 | `collectAxioms`, Classical.* 도달 여부 → 배지 I / C / AC / ✗ |
| M1 | 진술 Expr 의 산술 위계 (σ/π) — `Lean2SPN/Meta.lean` `classify` |
| M2 | 로컬 증명의 ℕ 귀납 동기 분류 → IΣₙ, 서수 |
| M3–M5 | 반사 원리 표 조회, 고정 벽, 품질 벡터. `*.meta.json` 이 덮어쓸 수 있음 |
| L1 | `#spn` 대상 정리 |
| L2 | 커널 공리 + 로컬 `axiom` |
| L3 | 로컬 `def` |
| L4 | 대상이 전이적으로 쓰는 로컬 `theorem` |
| L5 | 증명항 척추: `λ` → Hyp/Var, `have`(letFun) → 중간 판단, 끝 항 → ∎ |

한계: L5 는 최상위 `have` 사슬만 펼친다. `obtain`/`match`/`induction` 내부는 한 스텝으로 접힌다.
배지는 형식 산출물의 강도다. Lean 에서 `em` 은 `choice` 에서 유도되므로 C 와 AC 는 Classical 상수 이름으로만 구분한다.
CI: `.github/workflows/lean2spn.yml` (Mathlib 불필요, 코어 Lean 4.15).
