import Std
set_option autoImplicit false
namespace Growth

-- Universal conditional statements. No axioms about a concrete numeric type.
variable {R : Type} [Add R] [Mul R] [Zero R] [LT R]
  [Std.Associative (α := R) (· + ·)] [Std.Commutative (α := R) (· + ·)]
  [Std.Associative (α := R) (· * ·)] [Std.Commutative (α := R) (· * ·)]

structure Laws (R : Type) [Add R] [Mul R] [Zero R] [LT R] : Prop where
  dist : ∀ a b c : R, (a+b)*c = a*c + b*c
  zeroMul : ∀ a : R, 0*a = 0
  addZero : ∀ a : R, a+0 = a
  mulPos : ∀ a b : R, 0 < a → 0 < b → 0 < a*b
  square : ∀ a : R, a ≠ 0 → 0 < a*a
  improve : ∀ a b : R, a+b < a ↔ b < 0

variable (L : Laws R)
include L

-- All old predictions and the entire old kernel on the zero set of q.
omit [Std.Associative (α := R) (· + ·)] [Std.Commutative (α := R) (· + ·)] [Std.Associative (α := R) (· * ·)] [Std.Commutative (α := R) (· * ·)] in
theorem silent (p q : R) : p + 0*q = p := by
  rw [L.zeroMul, L.addZero]

omit [Std.Associative (α := R) (· + ·)] [Std.Commutative (α := R) (· + ·)] in
theorem oldResponse (k rate q : R) : k + rate*(0*q) = k := by
  rw [L.zeroMul, show rate*0 = 0*rate by ac_rfl, L.zeroMul, L.addZero]

omit [Std.Associative (α := R) (· + ·)] [Std.Commutative (α := R) (· + ·)] [Std.Associative (α := R) (· * ·)] [Std.Commutative (α := R) (· * ·)] in
theorem opens (rate q : R) (hr : 0 < rate) (hq : q ≠ 0) :
    0 < rate*(q*q) := L.mulPos _ _ hr (L.square q hq)

-- Two branches with features x and c*x become one with feature x.
theorem mergeValue (a b c x : R) :
    (a+b*c)*x = a*x+b*(c*x) := by
  rw [L.dist]
  ac_rfl

theorem mergeKernel (r s c x y : R) :
    (r+s*(c*c))*(x*y) = r*(x*y)+s*((c*x)*(c*y)) := by
  rw [L.dist]
  ac_rfl

-- The merge commutes with a delta step for ANY common error e.
theorem mergeStep (a b r s c x e : R) :
    (a+r*e*x)+(b+s*e*(c*x))*c =
    (a+b*c)+(r+s*(c*c))*e*x := by
  simp only [L.dist]
  ac_rfl

-- Signed increment d is added to prediction-minus-target error e.
theorem better (e d : R) :
    (e+d)*(e+d) < e*e ↔ (e+e+d)*d < 0 := by
  have h : (e+d)*(e+d) = e*e + (e+e+d)*d := by
    rw [L.dist e d, show e*(e+d) = (e+d)*e by ac_rfl, show d*(e+d) = (e+d)*d by ac_rfl]
    simp only [L.dist]
    ac_rfl
  rw [h, L.improve]

-- Aligned signal annihilation, stated as equality before subtraction.
omit L [Add R] [Zero R] [LT R] [Std.Associative (α := R) (· + ·)] [Std.Commutative (α := R) (· + ·)] in
theorem aligned (u a b : R) : b*(u*a) = a*(u*b) := by ac_rfl

-- Local branch split. u, v are additive inverses to p, q respectively.
theorem splitValue (a x p u : R) (hu : p+u=0) :
    a*(x+p)+a*(x+u) = (a+a)*x := by
  have h : (x+p)+(x+u) = (x+x)+(p+u) := by ac_rfl
  calc
    _ = ((x+p)+(x+u))*a := by rw [L.dist]; ac_rfl
    _ = (a+a)*x := by rw [h,hu,L.addZero,L.dist,L.dist]; ac_rfl

theorem splitKernel (x y p q u v : R) (hu : p+u=0) (hv : q+v=0)
    (negprod : u*v=p*q) :
    (x+p)*(y+q)+(x+u)*(y+v) = (x*y+x*y)+(p*q+p*q) := by
  have right (a b c : R) : a*(b+c) = a*b+a*c := by
    rw [show a*(b+c)=(b+c)*a by ac_rfl,L.dist]; ac_rfl
  calc
    _ = ((x*y+x*y)+(p*q+u*v))+((p+u)*y+(q+v)*x) := by
      simp only [L.dist,right]
      ac_rfl
    _ = _ := by rw [negprod,hu,hv,L.zeroMul,L.zeroMul,L.addZero,L.addZero]

#print axioms splitValue
#print axioms splitKernel
#print axioms silent
#print axioms oldResponse
#print axioms opens
#print axioms mergeValue
#print axioms mergeKernel
#print axioms mergeStep
#print axioms better
#print axioms aligned
end Growth

-- Even perfect past evidence cannot decide necessity in two worlds
-- that return exactly the same history and require opposite choices.
theorem indistinguishable {H : Type} (choose : H → Bool) (h₁ h₂ : H)
    (same : h₁ = h₂) : ¬ (choose h₁ = true ∧ choose h₂ = false) := by
  rintro ⟨ht, hf⟩
  rw [same, hf] at ht
  contradiction

-- A missing global certificate cannot be replaced by a local observation.
-- Query e2, visible branch e1 in both worlds. Remote branch 0 or e2.
theorem local_rank_obstruction (choose : (Int × Int) → Bool) :
    ¬ (∀ remote : Int × Int, choose (1,0) = decide (remote.2 = 0)) := by
  intro h
  have a := h (0,0)
  have b := h (0,1)
  simp at a b
  rw [a] at b
  contradiction

#print axioms indistinguishable
#print axioms local_rank_obstruction

-- Integer inequalities also apply after clearing common rational denominators.
-- A strictly dominant row cannot annihilate a nonzero maximal coefficient.
theorem rowWitness (diag others : Int)
    (lo : -diag < others) (hi : others < diag) :
    diag + others ≠ 0 ∧ -diag + others ≠ 0 := by omega

-- Insertion spends only the affected row's absolute overlap.
theorem spend (diag used overlap : Int)
    (budget : overlap < diag - used) :
    used + overlap < diag := by omega

-- Local addition of a branch cannot shrink its response quadratic form.
theorem addPSD (base gain dot : Int) (h : 0 ≤ gain) :
    base ≤ base + gain * (dot * dot) := by
  have sq : 0 ≤ dot * dot := by
    by_cases pos : 0 ≤ dot
    · exact Int.mul_nonneg pos pos
    · have hn : 0 ≤ -dot := by omega
      have t := Int.mul_nonneg hn hn
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at t
      exact t
  have h2 := Int.mul_nonneg h sq
  omega

-- Pairwise test with a different downstream example. Strict improvement
-- iff the signed cross signal exceeds the squared response penalty.
theorem creditThreshold (cross penalty : Int) :
    0 < cross + cross - penalty ↔ penalty < 2 * cross := by omega

#print axioms rowWitness
#print axioms spend
#print axioms addPSD
#print axioms creditThreshold
