"""Benchmark tables for voidro-lab. Run: python3 -m benchmarks.bench

Census tables use scaled-integer arithmetic (costs and distribution
numerators are integers), which is exact; means/shares are Fractions.
Floats appear only when printing approximations (marked ~).
"""

import random
import time
from fractions import Fraction as F
from itertools import product

from voidrolab.core import (
    decompose,
    dro_value,
    expected,
    expected_value_of_information,
    l1_ball_grid,
    mixed_dro_value,
    optimal_value,
    same_value_witness,
    simplex_grid,
    stochastic_bounds,
    sup_optimal_value,
    worst_l1_ball,
    worst_value,
)


def grid_numerators(m, denom, center_num, radius_num):
    """Numerator tuples q (sum=denom) with L1(q, center) <= radius_num."""
    out = []
    for q in product(range(denom + 1), repeat=m):
        if sum(q) != denom:
            continue
        if sum(abs(a - b) for a, b in zip(q, center_num)) <= radius_num:
            out.append(q)
    return out


def census(n, m, values, denom, center_num, radius_num):
    """Exact census over all n x m cost matrices with entries in values.

    p0 = center_num/denom; P = grid distributions within L1 radius
    radius_num/denom. Returns aggregate dict of Fractions/counts.
    """
    P = grid_numerators(m, denom, center_num, radius_num)
    total_n = 0
    comp_sum = [F(0)] * 3
    comp_pos = [0] * 3
    share_sum = [F(0)] * 3
    n_positive_total = 0
    disagree = 0
    same_value = 0
    ties = 0
    tie_spread_positive = 0
    max_comp = [F(0)] * 3
    for flat in product(values, repeat=n * m):
        rows = [flat[i * m:(i + 1) * m] for i in range(n)]
        nominal = [sum(c * p for c, p in zip(row, center_num)) for row in rows]
        v_n = min(nominal)
        nominal_opts = [i for i, v in enumerate(nominal) if v == v_n]
        worst = []
        vstar = [None] * len(P)
        for x, row in enumerate(rows):
            w = None
            for qi, q in enumerate(P):
                dot = sum(c * p for c, p in zip(row, q))
                if w is None or dot > w:
                    w = dot
                if vstar[qi] is None or dot < vstar[qi]:
                    vstar[qi] = dot
            worst.append(w)
        v_dro = min(worst)
        sup_v = max(vstar)
        x_n = nominal_opts[0]
        sup_n = worst[x_n]
        # All quantities below are scaled by denom.
        comps = [F(sup_n - v_dro, denom), F(v_dro - sup_v, denom),
                 F(sup_v - v_n, denom)]
        total = F(sup_n - v_n, denom)
        assert sum(comps) == total
        assert comps[0] >= 0 and comps[1] >= 0
        total_n += 1
        for i in range(3):
            comp_sum[i] += comps[i]
            if comps[i] > 0:
                comp_pos[i] += 1
            if comps[i] > max_comp[i]:
                max_comp[i] = comps[i]
        if total > 0:
            n_positive_total += 1
            for i in range(3):
                share_sum[i] += comps[i] / total
        if worst[x_n] != v_dro:
            disagree += 1
        if sup_v == v_dro:
            same_value += 1
        if len(nominal_opts) > 1:
            ties += 1
            spread = max(worst[i] for i in nominal_opts) - \
                min(worst[i] for i in nominal_opts)
            if spread > 0:
                tie_spread_positive += 1
    return {
        "n": total_n, "P_size": len(P),
        "mean_comp": [c / total_n for c in comp_sum],
        "comp_pos": comp_pos, "max_comp": max_comp,
        "mean_share": [s / n_positive_total if n_positive_total else F(0)
                       for s in share_sum],
        "n_positive_total": n_positive_total,
        "disagree": disagree, "same_value": same_value,
        "ties": ties, "tie_spread_positive": tie_spread_positive,
    }


def fmt(x):
    return "%s (~%.4f)" % (x, float(x))


def table1_census_3x3():
    print("== 1. Census 3 decisions x 3 scenarios, costs {0,1,2,3}, "
          "p0 uniform, P = L1 ball radius 1 on denominator-6 grid ==")
    r = census(3, 3, (0, 1, 2, 3), 6, (2, 2, 2), 6)
    print("matrices", r["n"], "|P|", r["P_size"])
    names = ["switch", "know", "ambiguity"]
    for i, name in enumerate(names):
        print("%-10s mean %s  positive %d/%d  max %s  mean share %s" % (
            name, fmt(r["mean_comp"][i]), r["comp_pos"][i], r["n"],
            r["max_comp"][i], fmt(r["mean_share"][i])))
    print("total>0:", r["n_positive_total"],
          " nominal decision not DRO-optimal:", r["disagree"],
          " same-value witness in P:", r["same_value"])
    print("nominal ties:", r["ties"],
          " of which tie-breaking changes supN:", r["tie_spread_positive"])


def table2_radius():
    print("\n== 2. Radius sweep, census 2x2 costs {0,1,2,3}, p0=(1/2,1/2), "
          "denominator-8 grid ==")
    for radius_num in (0, 2, 4, 8, 12, 16):
        r = census(2, 2, (0, 1, 2, 3), 8, (4, 4), radius_num)
        print("radius %-5s |P|=%d mean switch/know/amb = %s / %s / %s"
              "  disagree %d/%d same-value %d" % (
                  F(radius_num, 8), r["P_size"],
                  fmt(r["mean_comp"][0]), fmt(r["mean_comp"][1]),
                  fmt(r["mean_comp"][2]), r["disagree"], r["n"],
                  r["same_value"]))


def table3_grid_vs_continuous():
    print("\n== 3. Grid ambiguity vs continuous L1 ball (radius 1, p0 "
          "uniform, all 64 cost rows over 3 scenarios, costs {0,1,2,3}) ==")
    p0 = [F(1, 3)] * 3
    rows = list(product((0, 1, 2, 3), repeat=3))
    cont = [worst_l1_ball(row, p0, F(1))[0] for row in rows]
    for denom in (3, 6, 12, 24):
        P = l1_ball_grid(p0, denom, F(1))
        gaps = [c - max(expected(row, q) for q in P)
                for row, c in zip(rows, cont)]
        print("radius 1   denom %-3d |P|=%-3d mean gap %s  max gap %s  "
              "exact %d/64" % (denom, len(P), fmt(sum(gaps) / len(gaps)),
                               max(gaps), sum(1 for g in gaps if g == 0)))
    # Misaligned radius: movable mass radius/2 = 1/4 is not a multiple of
    # the denominator-6 grid step 1/6, so the grid ball misses the vertex.
    cont_half = [worst_l1_ball(row, p0, F(1, 2))[0] for row in rows]
    for denom in (6, 12):
        P = l1_ball_grid(p0, denom, F(1, 2))
        gaps = [c - max(expected(row, q) for q in P)
                for row, c in zip(rows, cont_half)]
        print("radius 1/2 denom %-3d |P|=%-3d mean gap %s  max gap %s  "
              "exact %d/64" % (denom, len(P), fmt(sum(gaps) / len(gaps)),
                               max(gaps), sum(1 for g in gaps if g == 0)))


def table4_bounds():
    print("\n== 4. Stochastic-problem bounds on the switch gain, census "
          "3x2 costs {0,1,2,3}, p0=(1/2,1/2), P denominator-4 radius 1 ==")
    p0 = (F(1, 2), F(1, 2))
    P = l1_ball_grid(p0, 4, F(1))
    choices = ["q=p0", "q=worst-for-nominal", "q=supV-oracle"]
    slack = {c: F(0) for c in choices}
    lower_gap = {c: F(0) for c in choices}
    certify = {c: 0 for c in choices}
    true_small = 0
    n = 0
    for flat in product((0, 1, 2, 3), repeat=6):
        costs = [flat[0:2], flat[2:4], flat[4:6]]
        d = decompose(costs, p0, P)
        _, worst_qs = worst_value(costs, d["x_nominal"], P)
        qs = {"q=p0": p0, "q=worst-for-nominal": worst_qs[0],
              "q=supV-oracle": d["sup_vstar_qs"][0]}
        tol = d["v_nominal"] / 100
        if d["switch"] <= tol:
            true_small += 1
        for c in choices:
            b = stochastic_bounds(costs, p0, P, qs[c])
            slack[c] += b["upper_slack"]
            lower_gap[c] += b["switch"] - b["lower"]
            if b["upper"] <= tol:
                certify[c] += 1
        n += 1
    print("matrices", n, "true switch <= 1% of nominal cost:", true_small)
    for c in choices:
        print("%-20s mean upper slack %s  mean lower gap %s  "
              "certifies <=1%%: %d" % (c, fmt(slack[c] / n),
                                       fmt(lower_gap[c] / n), certify[c]))


def table5_mixed():
    print("\n== 5. Mixed decisions, census 2x2 costs {0,1,2,3}, "
          "P = denominator-2 simplex ==")
    P = simplex_grid(2, 2)
    p0 = (F(1, 2), F(1, 2))
    for denom in (1, 2, 4, 8):
        gap_sum = F(0)
        exact = 0
        n = 0
        for flat in product((0, 1, 2, 3), repeat=4):
            costs = [flat[0:2], flat[2:4]]
            sup_v, _ = sup_optimal_value(costs, P)
            v_mixed, _ = mixed_dro_value(costs, P, denom)
            gap_sum += v_mixed - sup_v
            if v_mixed == sup_v:
                exact += 1
            n += 1
        print("mixing denom %-2d mean (mixed DRO - supV) %s  exact %d/%d" % (
            denom, fmt(gap_sum / n), exact, n))


def table6_same_value_finer():
    print("\n== 6. Same-value witness: q in P vs q in finer grid inside "
          "the same ball, census 2x3 costs {0,1,2}, radius 1 ==")
    p0 = [F(1, 3)] * 3
    P = l1_ball_grid(p0, 6, F(1))
    P_fine = l1_ball_grid(p0, 12, F(1))
    in_p = in_fine = n = 0
    for flat in product((0, 1, 2), repeat=6):
        costs = [flat[0:3], flat[3:6]]
        v_dro, _, _ = dro_value(costs, P)
        if same_value_witness(costs, P):
            in_p += 1
        if any(optimal_value(costs, q)[0] == v_dro for q in P_fine):
            in_fine += 1
        n += 1
    print("matrices", n, "|P|", len(P), "|P_fine|", len(P_fine),
          " witness in P:", in_p, " witness in finer grid:", in_fine)


def table7_p0_outside():
    print("\n== 7. p0 outside P: census 2x2 costs {0,1,2,3}, p0=(1,0) ==")
    p0 = (F(1), F(0))
    for label, P in [("P={(0,1)}", [(F(0), F(1))]),
                     ("P=ball around (0,1) r=1/2",
                      l1_ball_grid((F(0), F(1)), 2, F(1, 2)))]:
        neg = 0
        amb_sum = F(0)
        amb_min = None
        n = 0
        for flat in product((0, 1, 2, 3), repeat=4):
            costs = [flat[0:2], flat[2:4]]
            d = decompose(costs, p0, P)
            amb_sum += d["ambiguity"]
            if d["ambiguity"] < 0:
                neg += 1
            if amb_min is None or d["ambiguity"] < amb_min:
                amb_min = d["ambiguity"]
            n += 1
        print("%-28s ambiguity negative %d/%d  mean %s  min %s" % (
            label, neg, n, fmt(amb_sum / n), amb_min))


def table8_evpi_vs_know():
    print("\n== 8. Prior-average EVPI vs worst-case know part, census "
          "2x3 costs {0,1,2}, uniform prior over P (radius 1, denom 6) ==")
    p0 = [F(1, 3)] * 3
    P = l1_ball_grid(p0, 6, F(1))
    prior = [F(1, len(P))] * len(P)
    know_sum = evpi_sum = F(0)
    evpi_gt = equal = n = 0
    for flat in product((0, 1, 2), repeat=6):
        costs = [flat[0:3], flat[3:6]]
        d = decompose(costs, p0, P)
        r = expected_value_of_information(costs, P, prior)
        know_sum += d["know"]
        evpi_sum += r["evpi"]
        if r["evpi"] > d["know"]:
            evpi_gt += 1
        if r["evpi"] == d["know"]:
            equal += 1
        n += 1
    print("matrices", n, "mean know", fmt(know_sum / n),
          "mean EVPI", fmt(evpi_sum / n),
          "EVPI>know:", evpi_gt, "equal:", equal)


def table9_invariances():
    print("\n== 9. Invariances and perturbations, census 2x2 costs {0,1,2}, "
          "p0=(1/2,1/2), P denominator-2 simplex ==")
    p0 = (F(1, 2), F(1, 2))
    P = simplex_grid(2, 2)
    scenario_shift_changed = dominated_changed = n = 0
    for flat in product((0, 1, 2), repeat=4):
        costs = [list(flat[0:2]), list(flat[2:4])]
        d = decompose(costs, p0, P)
        shifted = [[row[0], row[1] + 2] for row in costs]
        d2 = decompose(shifted, p0, P)
        if any(d[k] != d2[k] for k in ("switch", "know", "ambiguity")):
            scenario_shift_changed += 1
        # Add a decision dominated by decision 0 (cost +1 everywhere).
        costs3 = costs + [[costs[0][0] + 1, costs[0][1] + 1]]
        d3 = decompose(costs3, p0, P)
        if any(d[k] != d3[k] for k in ("switch", "know", "ambiguity")):
            dominated_changed += 1
        n += 1
    print("matrices", n,
          " scenario-shift (0,+2) changes components:", scenario_shift_changed,
          " adding dominated decision changes components:", dominated_changed)


def table10_scaling():
    print("\n== 10. Random scaling (seed 20261224, costs uniform 0..9, "
          "2000 samples each; P = {p0} + half-shrunk vertices) ==")
    rng = random.Random(20261224)
    for size in (2, 3, 4, 6, 8):
        m = size
        p0 = tuple(F(1, m) for _ in range(m))
        P = [p0]
        for i in range(m):
            q = list(p0)
            q = [v / 2 for v in q]
            q[i] += F(1, 2)
            P.append(tuple(q))
        share = [F(0)] * 3
        pos = 0
        disagree = 0
        samples = 2000
        for _ in range(samples):
            costs = [[rng.randint(0, 9) for _ in range(m)]
                     for _ in range(size)]
            d = decompose(costs, p0, P)
            if d["total"] > 0:
                pos += 1
                for i, k in enumerate(("switch", "know", "ambiguity")):
                    share[i] += d[k] / d["total"]
            if d["x_nominal"] not in d["dro_optima"]:
                disagree += 1
        print("decisions=scenarios=%d mean share switch/know/amb = "
              "%s / %s / %s  disagree %d/%d" % (
                  size, fmt(share[0] / pos), fmt(share[1] / pos),
                  fmt(share[2] / pos), disagree, samples))


def main():
    start = time.time()
    table1_census_3x3()
    table2_radius()
    table3_grid_vs_continuous()
    table4_bounds()
    table5_mixed()
    table6_same_value_finer()
    table7_p0_outside()
    table8_evpi_vs_know()
    table9_invariances()
    table10_scaling()
    print("\nTotal bench time: %.1f s" % (time.time() - start))


if __name__ == "__main__":
    main()
