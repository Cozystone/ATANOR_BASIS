import Std
set_option autoImplicit false
namespace SelfCredit

-- Conditional pair means scaled to integers. No stationarity required.
def tri (a b c : Int) := a+b-c
theorem noCut (g : Int) : tri g g g = g := by unfold tri; omega
theorem firstCut (g h : Int) : tri h g h = g := by unfold tri; omega
theorem lastCut (g h : Int) : tri g h h = g := by unfold tri; omega
theorem coupled (a b c d e f : Int) :
    tri a b c - tri d e f = tri (a-d) (b-e) (c-f) := by unfold tri; omega

-- Pair scores of a common candidate cancel baseline squared error.
theorem pairedGain (r u v : Int) :
    (r-u)*(r-u)-(r-v)*(r-v) = (v-u)*(2*r-u-v) := by
  simp only [Int.mul_sub, Int.sub_mul, Int.mul_left_comm u 2, Int.mul_left_comm v 2,
    Int.mul_comm v u, Int.mul_comm r u, Int.mul_comm r v]
  omega

-- In 0-based indices the reflection stays across cut k.
theorem reflection (n k i j : Int) (hi : 0 ≤ i) (hik : i < k)
    (hj : k ≤ j) (hjn : j < n) :
    let a := k-1-i
    let b := n+k-1-j
    0 ≤ a ∧ a < k ∧ k ≤ b ∧ b < n ∧
    (n-2*(j-i)) + (n-2*(b-a)) = 0 := by
  dsimp; omega

-- Accumulating one pair into the two streaming traces.
theorem traceStep (n j i t s z : Int) :
    (n-2*j)*(t+z)+2*(s+i*z) =
    (n-2*j)*t+2*s+(n-2*(j-i))*z := by
  simp only [Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_assoc]
  omega

def edges : List (Nat × Nat) :=
  (List.range 8).flatMap fun j => (List.range j).map fun i => (i,j)

def weight (e : Nat × Nat) : Int := 8 - 2*((e.2 : Int)-(e.1 : Int))
def across (k : Nat) (e : Nat × Nat) : Bool := e.1 < k && k ≤ e.2
def cutSum (k : Nat) := ((edges.filter (across k)).map weight).sum
theorem mass : (edges.map weight).sum = 56 := by decide +kernel
theorem zeroCuts : (List.range 9).map cutSum = [0,0,0,0,0,0,0,0,0] := by decide +kernel
theorem energy : (edges.map (fun e => weight e * weight e)).sum = 448 := by decide +kernel
theorem twoCutsFail : tri 0 0 0 ≠ 1 := by decide
-- If X is chosen to agree with first sign, immediate X*sign=1 in both
-- worlds; averaged over an independent later sign it is zero.
theorem selectionBias :
    (1 : Int)*1+(-1)*(-1) = 2 ∧ (1 : Int)*1+1*(-1)+(-1)*1+(-1)*(-1) = 0 := by decide

#print axioms noCut
#print axioms firstCut
#print axioms lastCut
#print axioms coupled
#print axioms pairedGain
#print axioms reflection
#print axioms traceStep
#print axioms mass
#print axioms zeroCuts
#print axioms energy
#print axioms twoCutsFail
#print axioms selectionBias
end SelfCredit
