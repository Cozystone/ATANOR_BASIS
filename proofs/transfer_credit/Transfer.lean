import Std
set_option autoImplicit false
namespace Transfer
-- Integer polynomial identities. For finite rational weights use common units.
-- R is label minus baseline prediction, d the extra prediction.
theorem gain (R d : Int) :
    R*R - (R-d)*(R-d) = 2*(R*d) - d*d := by
  simp only [Int.sub_mul, Int.mul_sub, Int.mul_comm d R]
  omega

theorem nonnegativeSignal (a : Int) : 0 ≤ a*a := by
  by_cases p : 0 ≤ a
  · exact Int.mul_nonneg p p
  · have hn : 0 ≤ -a := by omega
    have h := Int.mul_nonneg hn hn
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at h
    exact h

-- same is the benefit term, penalty includes the old kernel. No sign
-- assumption on the penalty. counts n and b are scaled total and cut mass.
theorem lower (same penalty n b : Int) (hs : 0 ≤ same) (hb : 0 ≤ b) :
    (n-b)*same - n*penalty ≤ n*(same-penalty) := by
  have h := Int.mul_nonneg hb hs
  rw [Int.sub_mul,Int.mul_sub]
  omega

-- Adjacent positivity is sufficient but not necessary.
theorem falseNegative :
    (100-1 : Int)*200 - 100*199 < 0 ∧ (0 : Int) < 200-199 := by decide

-- A list contains one defect per possible cut position, not observations.
-- Weight b is the mass of a boundary at any one transition.
def defect (base b : Int) : List Int → Int
  | [] => 0
  | c :: cs => b*(c-base) + defect base b cs

def spaced (n base b : Int) (cuts : List Int) : Int :=
  n*base + defect base b cuts

-- Explicit mixture of no cut and each possible one-cut event.
theorem oneCutMixture (n base b : Int) (cs : List Int) :
    spaced n base b cs =
    (n - (cs.length : Int)*b)*base + b*cs.sum := by
  unfold spaced
  induction cs with
  | nil => simp [defect]
  | cons c cs ih =>
    simp only [defect,List.length_cons,Int.natCast_add,Int.natCast_one,List.sum_cons,
      Int.add_mul,Int.one_mul,Int.mul_add,Int.mul_sub,Int.sub_mul] at *
    omega

-- Sum over all possible single extra gaps, one additional boundary
-- opportunity at that gap only. This is NOT a sum over independent trials.
def skips (ordinary base b : Int) : List Int → Int
  | [] => 0
  | c :: cs => ordinary + b*(c-base) + skips ordinary base b cs

theorem skipSum (ordinary base b : Int) (cs : List Int) :
    skips ordinary base b cs =
      (cs.length : Int)*ordinary + defect base b cs := by
  induction cs with
  | nil => simp [skips,defect]
  | cons c cs ih =>
    simp only [skips,defect,ih,List.length_cons,Int.natCast_add,Int.natCast_one,
      Int.add_mul,Int.one_mul]
    omega

theorem restore (n base b : Int) (cs : List Int) :
    ((cs.length : Int)+1)*spaced n base b cs -
      skips (spaced n base b cs) base b cs = n*base := by
  rw [skipSum,Int.add_mul,Int.one_mul]
  unfold spaced
  omega

theorem doubleDefect (base b : Int) (cs : List Int) :
    defect base (2*b) cs = 2*defect base b cs := by
  induction cs with
  | nil => simp [defect]
  | cons c cs ih =>
    simp only [defect,ih,Int.mul_add,Int.mul_assoc]

theorem restoreDouble (n base b : Int) (cs : List Int) :
    2*spaced n base b cs - spaced n base (2*b) cs = n*base := by
  unfold spaced
  rw [doubleDefect]
  omega

-- 8-tap intercept: sum weights 1, first moment 0. No measured data.
def taps (f : Int → Int) : Int :=
  14*f 1 + 11*f 2 + 8*f 3 + 5*f 4 + 2*f 5 - f 6 - 4*f 7 - 7*f 8

theorem intercept (a b : Int) :
    taps (fun i => a-i*b) = 28*a := by
  simp only [taps]
  omega

theorem whiteVariance :
    (14^2+11^2+8^2+5^2+2^2+1^2+4^2+7^2 : Int)*28 = 17*28^2 := by decide

-- With two or more cuts, the affine mixture need not hold:
-- if independent laws switch every tick with probability 1/2,
-- survival probabilities at lags 1 and 2 are 1/2 and 1/4.
theorem biasCounterexample : (2*2-1 : Int) ≠ 4 := by decide

#print axioms oneCutMixture
#print axioms gain
#print axioms nonnegativeSignal
#print axioms lower
#print axioms falseNegative
#print axioms skipSum
#print axioms restore
#print axioms doubleDefect
#print axioms restoreDouble
#print axioms intercept
#print axioms whiteVariance
#print axioms biasCounterexample
end Transfer
