"""Z3 checks over chemprop numeric/index logic. Each check prints PROVED or a counterexample."""
from z3 import *

def report(name, s, goal_negated):
    s.add(goal_negated)
    r = s.check()
    if r == unsat: print(f"[PROVED] {name}")
    elif r == sat: print(f"[COUNTEREXAMPLE] {name}: {s.model()}")
    else: print(f"[UNKNOWN] {name}")

# ---------------------------------------------------------------------------------------------
# 1. NoamLike scheduler (chemprop/schedulers.py). LambdaLR: lr(step) = init_lr * lr_lambda(step)
#    exponent piece: max_lr * r**k with r = (final/max)**(1/c). We model r symbolically with the
#    defining facts r >= 0 and r**c == final/max (c>=1 integer), which is all the code relies on.
init, mx, fin = Reals("init_lr max_lr final_lr")
w, c, step = Ints("warmup cooldown step")
def lam(step_, r, rk):
    # rk stands for r**(step-w)
    return If(step_ < w, (step_ * ((mx - init) / ToReal(w))) / init + 1,
              If(step_ < w + c, (mx * rk) / init, fin / init))
valid = And(init > 0, mx > 0, fin > 0, w >= 1, c >= 1)

# 1a: lr at end of warmup equals max_lr (boundary continuity), r**0 == 1
s = Solver(); report("scheduler: lr(warmup_steps) == max_lr", s, Not(Implies(valid, init * lam(w, Real("r"), RealVal(1)) == mx)))
# 1b: during warmup lr stays within [min(init,max), max(init,max)]
s = Solver(); lr = init * lam(step, Real("r"), Real("rk"))
report("scheduler: warmup lr bounded by init/max", s,
       Not(Implies(And(valid, step >= 0, step < w), And(lr >= If(init < mx, init, mx), lr <= If(init < mx, mx, init)))))
# 1c: the CLI accepts any float for --init-lr. Is the lambda well-defined for every accepted value?
s = Solver(); report("scheduler: lr_lambda never divides by zero for CLI-accepted inputs (init_lr >= 0)", s,
       And(init >= 0, mx > 0, fin > 0, w >= 1, init == 0))
# 1d: final_lr == 0 (also accepted). With r = 0**(1/c) = 0, python gives r**0 == 1 and r**k == 0 for k>=1.
#     Property expected by the docstring: the decay is gradual, i.e. lr(w+1) >= final + (max-final)/2 when c is large.
r = Real("r")
s = Solver()
s.add(init > 0, mx > 0, fin == 0, w >= 1, c >= 10, r == 0)
lr_w1 = init * lam(w + 1, r, r)  # r**1
report("scheduler: with final_lr=0 the decay is gradual (lr(w+1) >= max_lr/2 for cooldown>=10)", s, Not(lr_w1 >= mx / 2))

# ---------------------------------------------------------------------------------------------
# 2. MulticlassMCC (nn/metrics.py) compute():
#      cov_ytyp = c*s - p.t ; cov_ypyp = s^2 - p.p ; cov_ytyt = s^2 - t.t ; MCC = cov_ytyp/sqrt(x) (0 if x==0)
#    sklearn uses s = total sample weight = sum_k p_k = sum_k t_k. chemprop computes s from the *soft*
#    probabilities, which equals sum_k p_k only in exact arithmetic.
C = 3
p = [Real(f"p{k}") for k in range(C)]; t = [Real(f"t{k}") for k in range(C)]
cc, sv = Reals("c s")
base = [x >= 0 for x in p + t] + [cc >= 0, Sum(p) == Sum(t), cc <= Sum(p)]
base += [cc <= p[k] + t[k] for k in range(C)]  # trivial consistency
dot = lambda a, b: Sum([a[i] * b[i] for i in range(C)])
cov_pp = sv * sv - dot(p, p); cov_tt = sv * sv - dot(t, t); cov_pt = cc * sv - dot(p, t)
s = Solver(); s.add(*base, sv == Sum(p))
report("MCC: with s == sum(p) the variance terms are non-negative (sqrt well-defined)", s, Not(And(cov_pp >= 0, cov_tt >= 0)))
eps = Real("eps")
s = Solver(); s.add(*base, Sum(p) == 1, sv == Sum(p) - eps, eps > 0, eps < 1e-7)
report("MCC: with s = sum(p) - tiny rounding error, variance stays non-negative", s, Not(cov_pp >= 0))
# |MCC|<=1 when s is perturbed: search for |cov_pt| > sqrt(x) i.e. cov_pt^2 > cov_pp*cov_tt with x>0
s = Solver(); s.add(*base, Sum(p) == 1, sv == Sum(p) - eps, eps > 0, eps < 1e-7, cov_pp * cov_tt > 0)
report("MCC: with tiny rounding error in s, |MCC| <= 1 still holds", s, Not(cov_pt * cov_pt <= cov_pp * cov_tt))

# ---------------------------------------------------------------------------------------------
# 3. MultiHotBondFeaturizer.__call__ (featurizers/bond.py):
#       bt_bit, size = one_hot_index(bond_type, bond_types)   # bt_bit in [0, n], size = n+1
#       if bt_bit != size: x[i + bt_bit] = 1
n, bt = Ints("n bt_bit")
s = Solver(); s.add(n >= 0, bt >= 0, bt <= n)
report("bond featurizer: guard `bt_bit != size` is always True, so it never filters unknown bond types", s, Not(bt != n + 1))
# consequence: unknown bond type writes bit i+n, which is the 'conjugated' slot (later overwritten)
s = Solver(); s.add(n >= 1, bt == n)
i0 = 1; conj_slot = i0 + (n + 1) - 1
report("bond featurizer: unknown-type bit lands inside the bond-type block", s, Not(i0 + bt < conj_slot))

# ---------------------------------------------------------------------------------------------
# 4. MultiHotAtomFeaturizer: degrees/num_Hs/chiral_tags use identity maps {i: i}; the written index is
#    offset + choices.get(v, len(choices)) which must stay inside the block [offset, offset+len+1).
#    Model a user-supplied `degrees` list of length L with minimum value lo (contiguous range lo..lo+L-1).
L, lo, v = Ints("L lo v")
idx = If(And(v >= lo, v < lo + L), v, L)  # {i: i}.get(v, L)
s = Solver(); s.add(L >= 1, lo >= 0, v >= 0)
report("atom featurizer: identity-mapped one-hot index stays inside its block for any choices list", s,
       Not(And(idx >= 0, idx <= L)))
