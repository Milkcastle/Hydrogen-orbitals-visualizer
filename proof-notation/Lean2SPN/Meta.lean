/-
Lean2SPN.Meta: SPN 메타층(M1–M5) 자동 판정.

  M1  산술 위계   : 진술 Expr 를 σ/π 두 수로 분류 (Δ₀ / Σₙ / Πₙ / 비산술)
  M2  최소 이론   : 로컬 증명 안의 모든 Nat.rec 동기(motive)를 M1 로 분류 → IΣₙ
  M3  신뢰 사슬   : M1·M2 로 표 조회 (Π₁ ⇒ Con(T) 충분 …)
  M4  벽          : 고정 (Gödel II, Löb)
  M5  품질 벡터   : ⟨위계, T, |T|, 배지, 공리⟩

판정의 한계 (출력 JSON 의 "caveats" 에도 기록)
  · 라이브러리 정리의 귀납은 분석하지 않는다 (로컬 선언만).
  · 유계 양화는 `∀ x, x < t → …` / `∃ x, x < t ∧ …` (≤ 포함) 꼴만 인식한다.
  · 동기가 바깥 변수에 의존하면(loose bvar) "unknown" 으로 둔다.
-/
import Lean

namespace Lean2SPN
open Lean Meta

/-- σ = 속하는 가장 낮은 Σ 층, π = 가장 낮은 Π 층. -/
structure Lv where
  σ : Nat
  π : Nat
  deriving Inhabited, BEq

namespace Lv
def atom : Lv := ⟨0, 0⟩
def neg (a : Lv) : Lv := ⟨a.π, a.σ⟩
def join (a b : Lv) : Lv := ⟨max a.σ b.σ, max a.π b.π⟩
def imp (a b : Lv) : Lv := join a.neg b
def ex (a : Lv) : Lv := let s := max 1 (min a.σ (a.π + 1)); ⟨s, s + 1⟩
def all (a : Lv) : Lv := let p := max 1 (min a.π (a.σ + 1)); ⟨p + 1, p⟩
def isD0 (a : Lv) : Bool := a.σ == 0 && a.π == 0
/-- 귀납 강도: Σₙ 또는 Πₙ 인 가장 작은 n. -/
def level (a : Lv) : Nat := min a.σ a.π
def label (a : Lv) : String :=
  if a.isD0 then "Δ₀"
  else if a.σ < a.π then s!"Σ{a.σ}"
  else if a.π < a.σ then s!"Π{a.π}"
  else s!"Δ{a.σ}"
end Lv

def isNat (e : Expr) : Bool := e.consumeMData.isConstOf ``Nat

/-- `x < t` 또는 `x ≤ t` (t 에 x 없음) 인가. -/
def isBoundOn (x : Expr) (e : Expr) : Bool :=
  let e := e.consumeMData
  if (e.isAppOfArity ``LT.lt 4 || e.isAppOfArity ``LE.le 4) && isNat e.getAppArgs[0]! then
    let a := e.getAppArgs[2]!
    let t := e.getAppArgs[3]!
    a == x && !t.containsFVar x.fvarId!
  else false

def isNatAtom (e : Expr) : Bool :=
  let e := e.consumeMData
  e.isConstOf ``True || e.isConstOf ``False ||
  ((e.isAppOfArity ``Eq 3 || e.isAppOfArity ``Ne 3) && isNat e.getAppArgs[0]!) ||
  ((e.isAppOfArity ``LT.lt 4 || e.isAppOfArity ``LE.le 4 ||
    e.isAppOfArity ``GT.gt 4 || e.isAppOfArity ``GE.ge 4) && isNat e.getAppArgs[0]!)

/-- 산술 위계 판정. `none` = 비산술(ℕ 밖의 대상, 고차 양화 등). -/
partial def classify (e : Expr) : MetaM (Option Lv) := do
  let e := e.consumeMData
  if isNatAtom e then return some Lv.atom
  if e.isAppOfArity ``Not 1 then
    return (← classify e.appArg!).map Lv.neg
  if e.isAppOfArity ``And 2 || e.isAppOfArity ``Or 2 then
    let some a ← classify e.appFn!.appArg! | return none
    let some b ← classify e.appArg! | return none
    return some (a.join b)
  if e.isAppOfArity ``Iff 2 then
    let some a ← classify e.appFn!.appArg! | return none
    let some b ← classify e.appArg! | return none
    return some ((a.imp b).join (b.imp a))
  if e.isAppOfArity ``Exists 2 then
    let args := e.getAppArgs
    unless isNat args[0]! do return none
    match args[1]!.consumeMData with
    | .lam n ty b bi =>
      return ← withLocalDecl n bi ty fun x => do
        let body := b.instantiate1 x
        let some a ← classify body | return none
        -- 유계: ∃ x, x < t ∧ ψ  (ψ 가 Δ₀)
        let bnd := body.consumeMData.isAppOfArity ``And 2 &&
                   isBoundOn x body.consumeMData.appFn!.appArg!
        return some (if bnd && a.isD0 then Lv.atom else a.ex)
    | _ => return none
  match e with
  | .forallE n ty b bi =>
    if b.hasLooseBVars then
      unless isNat ty do return none
      withLocalDecl n bi ty fun x => do
        let body := b.instantiate1 x
        let some a ← classify body | return none
        -- 유계: ∀ x, x < t → ψ  (ψ 가 Δ₀)
        let bnd := match body.consumeMData with
          | .forallE _ dom rest _ => !rest.hasLooseBVars && isBoundOn x dom
          | _ => false
        return some (if bnd && a.isD0 then Lv.atom else a.all)
    else
      let some a ← classify ty | return none
      let some c ← classify b | return none
      return some (a.imp c)
  | _ => return none

/-- ℕ 귀납 소거자. `induction` 전술은 `Nat.rec` 이 아니라 `@[induction_eliminator]`
    (예: `Nat.rec` 의 `n + 1` 판본)을 쓸 수 있으므로 이름 목록으로 잡는다. -/
def natElims : List String :=
  ["rec", "recAux", "recOn", "recAuxOn", "brecOn", "strongRec", "strongRecOn",
   "strongRecOn'", "le_induction", "strong_induction_on", "case_strong_induction_on"]

/-- 이름 목록에 있거나, ℕ 위 동기(`fun n : ℕ => …`)를 첫 인자로 받는 Nat.* 재귀자/정의. -/
def lastStr : Name → String
  | .str _ s => s
  | _ => ""

def firstArgIsNatMotive (e : Expr) : Bool :=
  match e.getAppArgs[0]? with
  | some a =>
    match a.consumeMData with
    | .lam _ ty _ _ => isNat ty
    | _ => false
  | none => false

def isNatElim (env : Environment) (e : Expr) : Bool :=
  match e.getAppFn with
  | .const n _ =>
    let kindOk := match env.find? n with
      | some (.recInfo _) => true
      | some (.defnInfo _) => true
      | _ => false
    n.getPrefix == `Nat &&
    (natElims.contains (lastStr n) || (firstArgIsNatMotive e && kindOk))
  | _ => false

/-- e 안의 모든 ℕ 귀납 동기 (첫 인자 = motive). -/
partial def recApps (env : Environment) (e : Expr) (acc : Array Expr := #[]) : Array Expr :=
  let acc := if e.isApp && isNatElim env e && e.getAppNumArgs ≥ 1
             then acc.push e else acc
  match e with
  | .app f a => recApps env a (recApps env f acc)
  | .lam _ t b _ | .forallE _ t b _ => recApps env b (recApps env t acc)
  | .letE _ t v b _ => recApps env b (recApps env v (recApps env t acc))
  | .mdata _ b => recApps env b acc
  | .proj _ _ b => recApps env b acc
  | _ => acc

structure IndUse where
  decl   : String
  elim   : String
  motive : String
  cls    : String     -- "Π1", "Δ₀", "unknown" …
  level  : Option Nat
  deriving ToJson

def classifyMotive (m : Expr) : MetaM (String × Option Nat × String) := do
  let m := m.consumeMData
  if m.hasLooseBVars then return ("unknown (open motive)", none, "?")
  let s := toString (← ppExpr m)
  match m with
  | .lam n ty b bi =>
    withLocalDecl n bi ty fun x => do
      match ← classify (b.instantiate1 x) with
      | some lv => return (lv.label, some lv.level, s)
      | none => return ("non-arithmetic", none, s)
  | _ => return ("unknown", none, s)

def ordinalOf : Nat → String
  | 0 => "—  (IΔ₀: 서수 규약 의존, 기재 생략)"
  | 1 => "ω^ω"
  | n => s!"ω_{n + 1}  (ω 의 {n + 1}단 지수탑)"

def theoryOf : Nat → String
  | 0 => "IΔ₀"
  | n => s!"IΣ{n}"

def reflectionNeed (c : Option Lv) (T : String) : String × String :=
  match c with
  | none => (s!"Con(Lean) + 기호 해석의 정확성", "비산술 진술: 반사 원리 표 밖")
  | some lv =>
    if lv.isD0 then ("없음", "Δ₀: 계산으로 직접 확인")
    else if lv.σ ≥ 1 && lv.π == 1 then (s!"Con({T})", "EA ⊢ Con(T) ↔ RFN_Π₁(T)")
    else if lv.σ == 1 then (s!"Σ₁-건전성({T})", "Σ₁ 은 Con 으로 부족; 증인으로 직접 확인 가능")
    else if lv.π == 2 then (s!"1-Con({T})", "RFN_Π₂(T) ↔ 1-Con(T)")
    else (s!"건전성({T})", s!"{lv.label}: 고차 반사")

/-- M 층 JSON. `badge`, `axioms` 는 Basic 이 넘긴다. -/
def buildMeta (target : Name) (locals : Array Name) (badge : String) (axs : Array Name) :
    MetaM Json := do
  let env ← getEnv
  let ci ← getConstInfo target
  let cls ← classify ci.type
  -- M2: 로컬 정리들의 귀납 동기
  let mut uses : Array IndUse := #[]
  for c in locals do
    if let some (.thmInfo t) := env.find? c then
      for app in recApps env t.value do
        let (cl, lvl, s) ← classifyMotive app.getAppArgs[0]!
        -- 부분 적용(f a₁ … aₖ)도 같은 소거자로 잡히므로 (decl, motive) 로 중복 제거
        unless uses.any (fun u => u.decl == c.toString && u.motive == s) do
          uses := uses.push { decl := c.toString, elim := app.getAppFn.constName!.toString,
                              motive := s, cls := cl, level := lvl }
  let known := uses.filterMap (·.level)
  let unknown := uses.any (·.level.isNone)
  let n := known.foldl max 0
  let T := if uses.isEmpty then "IΔ₀ 이하 (로컬 귀납 없음)" else theoryOf n
  let ord := if uses.isEmpty then "—" else ordinalOf n
  let (need, why) := reflectionNeed cls (if uses.isEmpty then "IΔ₀" else theoryOf n)
  let clsLabel := (cls.map Lv.label).getD "비산술"
  let chain : List (List String) :=
    [ [s!"{need} ∧ □_T φ", "φ", why] ] ++
    (if n ≥ 1 then [[s!"PRA + TI({ord})", s!"Con({theoryOf n})", "서수 분석"]] else []) ++
    [ ["PRA + TI(ε₀)", "Con(PA)", "Gentzen 1936"],
      ["ZFC + ω 개의 도달불가능 기수", "Con(Lean)", "Carneiro 2019"] ]
  let caveats : List String :=
    ["라이브러리 정리의 귀납은 분석하지 않음 (로컬 선언만)"] ++
    (if unknown then ["동기 일부가 비산술/열린 식 → M2 는 하한"] else []) ++
    (if cls.isNone then ["진술이 산술 위계 밖 → M3 는 커널 무모순으로 후퇴"] else [])
  return Json.mkObj [
    ("class", Json.str clsLabel),
    ("min_theory", Json.str (if unknown then T ++ " (하한)" else T)),
    ("ordinal", Json.str ord),
    ("inductions", toJson uses),
    ("chain", toJson chain),
    ("walls", toJson ["T ⊬ Con(T)   ⇐ GL ⊢ ◇⊤ → ¬□◇⊤", "T ⊢ □φ → φ ⟺ T ⊢ φ   (Löb)"]),
    ("vector", Json.str ("⟨" ++ clsLabel ++ ", " ++ T ++ ", " ++ ord ++ ", " ++ badge ++ ", {" ++
                         ", ".intercalate (axs.toList.map toString) ++ "}⟩")),
    ("caveats", toJson caveats)]

end Lean2SPN
