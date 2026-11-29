/-
Lean2SPN: Lean 4 선언을 SPN(층위 증명 체계) JSON으로 추출한다.

  #spn Th              -- 정보창에 JSON 출력
  #spn Th => "out.json" -- 파일로도 저장

층 배정 규칙
  L1  : 대상 정리
  L2  : 로컬 axiom + 커널 공리(collectAxioms)
  L3  : 로컬 def
  L4  : 대상이 (전이적으로) 쓰는 로컬 theorem
  L5  : 각 theorem 증명항의 척추(spine)를 따라 읽은 스텝
        (λ = Hyp, letFun/have = 중간 판단, 마지막 항 = ∎)
강도 배지
  ✗  : sorryAx 의존
  AC : Classical.choice 계열에 도달
  C  : 그 밖의 Classical.* 에 도달 (em, byContradiction …)
  I  : Classical 에 도달하지 않음
  Lean 에서 em 은 choice 로부터 유도되므로, 배지는 "형식 산출물"의 강도이지
  수학적 내용의 최소 강도가 아니다.
-/
import Lean
import Lean2SPN.Meta

namespace Lean2SPN
open Lean Elab Command Meta

structure Step where
  name  : String
  kind  : String          -- "var" | "hyp" | "have" | "let" | "qed"
  stmt  : String
  deps  : Array String    -- 앞 스텝(지역 변수) 이름
  rules : Array String    -- 쓰인 라이브러리 정리
  deriving ToJson

structure Decl where
  name   : String
  layer  : String
  kind   : String
  stmt   : String
  doc    : Option String
  badge  : String
  axioms : Array String
  uses   : Array String   -- 로컬 선언 의존
  steps  : Array Step
  deriving ToJson

/-- 이 파일(현재 모듈)에서 선언된 사용자 상수인가. -/
def isLocal (env : Environment) (c : Name) : Bool :=
  (env.getModuleIdxFor? c).isNone && !c.isInternal &&
  (match c with
   | .str _ s => !(s.startsWith "proof_" || s.startsWith "match_" || s.startsWith "eq_")
   | _ => true) &&
  (env.find? c).isSome

def usedConsts (ci : ConstantInfo) : Array Name :=
  ci.type.getUsedConstants ++ ((ci.value?.map (·.getUsedConstants)).getD #[])

/-- 대상에서 전이적으로 도달하는 Classical.* 상수 (Classical 내부로는 내려가지 않음). -/
def classicalReach (env : Environment) (root : Name) (cap : Nat := 200000) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut found : NameSet := {}
  let mut work : Array Name := #[root]
  let mut n := 0
  while work.size > 0 do
    let c := work[work.size - 1]!
    work := work.pop
    if seen.contains c then continue
    seen := seen.insert c
    n := n + 1
    if n > cap then break
    if c.getRoot == `Classical then
      found := found.insert c
      continue
    if let some ci := env.find? c then
      for d in usedConsts ci do
        unless seen.contains d do work := work.push d
  return found

def choiceLike : List Name :=
  [``Classical.choice, ``Classical.choose, ``Classical.indefiniteDescription,
   ``Classical.epsilon, ``Classical.choose_spec, ``Classical.axiomOfChoice]

def badgeOf (env : Environment) (c : Name) (axs : Array Name) : String :=
  if axs.contains ``sorryAx then "✗" else
  let found := classicalReach env c
  if choiceLike.any found.contains then "AC"
  else if !found.isEmpty then "C" else "I"

def pp (e : Expr) : MetaM String := do
  return toString (← ppExpr (← instantiateMVars e))

/-- 현재 지역 문맥에서 e 가 참조하는 지역 변수 이름. -/
def fvarDeps (e : Expr) : MetaM (Array String) := do
  let lctx ← getLCtx
  return lctx.foldl (init := #[]) fun acc d =>
    if !d.isImplementationDetail && e.containsFVar d.fvarId
    then acc.push d.userName.eraseMacroScopes.toString else acc

/-- e 가 쓰는 라이브러리 정리(로컬 아님, theorem 만). 최대 `k` 개. -/
def ruleDeps (e : Expr) (k : Nat := 6) : MetaM (Array String) := do
  let env ← getEnv
  let mut out : Array String := #[]
  let mut extra := 0
  for c in e.getUsedConstants do
    match env.find? c with
    | some (.thmInfo _) =>
      if isLocal env c then
        out := out.push c.toString
      else if out.size < k then out := out.push c.toString
      else extra := extra + 1
    | _ => pure ()
  if extra > 0 then out := out.push s!"+{extra}"
  return out

partial def walk (e : Expr) (acc : Array Step) : MetaM (Array Step) := do
  let e := e.consumeMData
  match e with
  | .lam n ty body bi =>
    let kind := if ← isProp ty then "hyp" else "var"
    let s : Step := { name := n.eraseMacroScopes.toString, kind, stmt := ← pp ty, deps := #[], rules := #[] }
    withLocalDecl n bi ty fun x => walk (body.instantiate1 x) (acc.push s)
  | .letE n ty v body _ =>
    let s : Step := { name := n.eraseMacroScopes.toString, kind := "let",
                      stmt := s!"{← pp ty} := {← pp v}", deps := ← fvarDeps v, rules := ← ruleDeps v }
    withLetDecl n ty v fun x => walk (body.instantiate1 x) (acc.push s)
  | _ =>
    if e.isAppOfArity ``letFun 4 then
      let args := e.getAppArgs
      let ty := args[0]!
      let v  := args[2]!
      match args[3]!.consumeMData with
      | .lam n _ b bi =>
        let s : Step := { name := n.eraseMacroScopes.toString, kind := "have",
                          stmt := ← pp ty, deps := ← fvarDeps v, rules := ← ruleDeps v }
        return ← withLocalDecl n bi ty fun x => walk (b.instantiate1 x) (acc.push s)
      | _ => pure ()
    let ty ← inferType e
    return acc.push { name := "∎", kind := "qed", stmt := ← pp ty,
                      deps := ← fvarDeps e, rules := ← ruleDeps e }

/-- 대상에서 전이적으로 도달하는 로컬 선언(대상 포함), 의존 순서. -/
partial def localClosure (env : Environment) (root : Name) : StateM (NameSet × Array Name) Unit := do
  let (seen, _) ← get
  if seen.contains root then return
  modify fun (s, o) => (s.insert root, o)
  if let some ci := env.find? root then
    for d in usedConsts ci do
      if isLocal env d && d != root then localClosure env d
  modify fun (s, o) => (s, o.push root)

def mkDecl (target c : Name) : MetaM Decl := do
  let env ← getEnv
  let ci ← getConstInfo c
  let axs ← collectAxioms c
  let (kind, layer) := match ci with
    | .thmInfo _   => ("theorem", if c == target then "L1" else "L4")
    | .defnInfo _  => ("def", "L3")
    | .axiomInfo _ => ("axiom", "L2")
    | _            => ("other", "L3")
  let steps ← match ci with
    | .thmInfo t => walk t.value #[]
    | _ => pure #[]
  let uses := (usedConsts ci).filter (fun d => isLocal env d && d != c) |>.map (·.toString)
  return { name := c.toString, layer, kind, stmt := ← pp ci.type,
           doc := ← findDocString? env c, badge := badgeOf env c axs,
           axioms := axs.map (·.toString), uses, steps }

def build (target : Name) : MetaM Json := do
  let env ← getEnv
  let ((), (_, order)) := (localClosure env target).run ({}, #[])
  let decls ← order.mapM (mkDecl target)
  let axs ← collectAxioms target
  let badge := badgeOf env target axs
  let auto ← buildMeta target order badge axs
  return Json.mkObj [
    ("format", Json.str "SPN/0.3"),
    ("target", toJson target.toString),
    ("meta", Json.mkObj [
      ("kernel", Json.str "Lean 4 · CIC (impredicative Prop · inductive types · universes)"),
      ("axioms", toJson (axs.map (·.toString))),
      ("badge", toJson badge),
      ("auto", auto)]),
    ("decls", toJson decls)]

syntax (name := spnCmd) "#spn " ident (" => " str)? : command

@[command_elab spnCmd] def elabSpn : CommandElab := fun stx => do
  match stx with
  | `(#spn $id:ident $[=> $out]?) =>
    let n ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id
    let j ← liftTermElabM <| build n
    logInfo m!"{j.pretty}"
    if let some p := out then
      let fp : System.FilePath := p.getString
      if let some dir := fp.parent then IO.FS.createDirAll dir
      IO.FS.writeFile fp j.pretty
  | _ => throwUnsupportedSyntax

end Lean2SPN
