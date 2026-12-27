import Lean.Elab.Tactic.Omega

namespace AllocationCheck

-- T conditional passes and u fresh label-free passes cost T+u.
-- The three coverage inequalities encode successively weaker requirements.
theorem everyRound (T u : Nat) (budget : T + u ≤ 16) (cover : T ≤ u) :
    T ≤ 8 ∧ (T = 8 → u = 8) := by omega

theorem freshSuffix (T u : Nat) (budget : T + u ≤ 16) (cover : T / 2 ≤ u) :
    T ≤ 11 ∧ (T = 11 → u = 5) := by omega

theorem oneStepSuffix (T u : Nat) (budget : T + u ≤ 16) (cover : T / 2 ≤ 2*u) :
    T ≤ 13 ∧ (T = 13 → u = 3) := by omega

-- A refresh at r serves the current step and at most the next step.
def serves (r t : Nat) : Prop := r ≤ t ∧ t ≤ r + 1

def coversTail (a b c : Nat) : Prop :=
  ∀ t : Nat, 8 ≤ t → t ≤ 13 → serves a t ∨ serves b t ∨ serves c t

theorem uniquePlan (a b c : Nat) (ha : 8 ≤ a) (hab : a < b) (hbc : b < c)
    (hc : c ≤ 13) : coversTail a b c ↔ (a = 8 ∧ b = 10 ∧ c = 12) := by
  constructor
  · intro h
    have h8 := h 8 (by decide) (by decide)
    have h10 := h 10 (by decide) (by decide)
    have h11 := h 11 (by decide) (by decide)
    have h12 := h 12 (by decide) (by decide)
    have h13 := h 13 (by decide) (by decide)
    unfold serves at h8 h10 h11 h12 h13
    omega
  · intro h t lo hi
    unfold serves
    omega

#print axioms everyRound
#print axioms freshSuffix
#print axioms oneStepSuffix
#print axioms uniquePlan
end AllocationCheck
