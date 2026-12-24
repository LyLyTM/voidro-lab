import unittest
from fractions import Fraction as F

from voidrolab.core import (
    all_cost_matrices,
    decompose,
    dro_value,
    expected,
    expected_value_of_information,
    l1_ball_grid,
    l1_distance,
    mixed_dro_value,
    optimal_value,
    same_value_witness,
    simplex_grid,
    stochastic_bounds,
    sup_optimal_value,
    worst_l1_ball,
    worst_value,
)

HALF = (F(1, 2), F(1, 2))
P2 = simplex_grid(2, 2)  # (1,0), (1/2,1/2), (0,1)


class TestBasics(unittest.TestCase):
    def test_expected_exact(self):
        self.assertEqual(expected([1, 2], [F(1, 3), F(2, 3)]), F(5, 3))

    def test_optimal_value_ties(self):
        v, opts = optimal_value([[0, 2], [1, 1]], HALF)
        self.assertEqual(v, F(1))
        self.assertEqual(opts, (0, 1))

    def test_worst_and_dro(self):
        self.assertEqual(worst_value([[0, 2], [1, 1]], 0, P2)[0], F(2))
        v, opts, worst = dro_value([[0, 2], [1, 1]], P2)
        self.assertEqual((v, opts, worst), (F(1), (1,), (F(2), F(1))))

    def test_simplex_grid_counts(self):
        self.assertEqual(len(simplex_grid(2, 2)), 3)
        self.assertEqual(len(simplex_grid(3, 6)), 28)
        for q in simplex_grid(3, 4):
            self.assertEqual(sum(q), 1)

    def test_l1_ball_grid_contains_center_on_grid(self):
        p0 = [F(1, 3)] * 3
        ball = l1_ball_grid(p0, 6, F(1))
        self.assertIn(tuple(p0), ball)
        for q in ball:
            self.assertLessEqual(l1_distance(p0, q), 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            optimal_value([[1, 2]], [F(1, 2), F(1, 3)])
        with self.assertRaises(ValueError):
            decompose([[1]], [F(1)], [])


class TestDecomposition(unittest.TestCase):
    def test_switch_only_and_tie_breaking(self):
        # Nominal tie between a fragile and a robust decision: choosing the
        # fragile one makes the whole excess a switch gain; choosing the
        # robust one makes the excess vanish.
        costs = [[0, 2], [1, 1]]
        d = decompose(costs, HALF, P2)
        self.assertEqual((d["switch"], d["know"], d["ambiguity"], d["total"]),
                         (F(1), F(0), F(0), F(1)))
        d_best = decompose(costs, HALF, P2, "best_worst")
        self.assertEqual(d_best["total"], F(0))
        d_worst = decompose(costs, HALF, P2, "worst_worst")
        self.assertEqual(d_worst["total"], F(1))

    def test_know_only(self):
        # Symmetric gamble: no decision beats another in the worst case,
        # but knowing q would halve the cost.
        d = decompose([[0, 3], [3, 0]], HALF, P2)
        self.assertEqual((d["switch"], d["know"], d["ambiguity"], d["total"]),
                         (F(0), F(3, 2), F(0), F(3, 2)))

    def test_ambiguity_and_switch(self):
        costs = [[2, 2], [0, 3]]
        p0 = (F(1), F(0))
        P = [(F(1), F(0)), (F(0), F(1))]
        d = decompose(costs, p0, P)
        self.assertEqual((d["switch"], d["know"], d["ambiguity"], d["total"]),
                         (F(1), F(0), F(2), F(3)))

    def test_singleton_ambiguity_all_zero(self):
        d = decompose([[0, 5], [3, 1]], HALF, [HALF])
        self.assertEqual((d["switch"], d["know"], d["ambiguity"], d["total"]),
                         (F(0), F(0), F(0), F(0)))

    def test_p0_outside_ambiguity_can_make_third_part_negative(self):
        # p0 is the expensive scenario for every decision, but P only
        # contains the cheap one: supV < vN.
        costs = [[5, 0], [6, 1]]
        p0 = (F(1), F(0))
        d = decompose(costs, p0, [(F(0), F(1))])
        self.assertFalse(d["p0_in_ambiguity"])
        self.assertEqual(d["ambiguity"], F(-5))
        self.assertGreaterEqual(d["switch"], 0)
        self.assertGreaterEqual(d["know"], 0)

    def test_census_nonnegative_and_telescoping(self):
        p0 = [F(1, 3)] * 3
        P = l1_ball_grid(p0, 3, F(1))
        seen = 0
        for costs in all_cost_matrices(2, 3, (0, 1, 2)):
            d = decompose(costs, p0, P)
            self.assertGreaterEqual(d["switch"], 0)
            self.assertGreaterEqual(d["know"], 0)
            self.assertGreaterEqual(d["ambiguity"], 0)
            self.assertEqual(
                d["switch"] + d["know"] + d["ambiguity"], d["total"])
            seen += 1
        self.assertEqual(seen, 3 ** 6)


class TestContinuousBall(unittest.TestCase):
    def test_worst_l1_ball_exact(self):
        # Move 1/4 of mass from cost 0 to cost 4 (L1 budget 1/2).
        v, q = worst_l1_ball([0, 4], HALF, F(1, 2))
        self.assertEqual(v, F(3))
        self.assertEqual(q, (F(1, 4), F(3, 4)))

    def test_worst_l1_ball_saturates_at_max(self):
        v, q = worst_l1_ball([0, 4], HALF, F(2))
        self.assertEqual(v, F(4))
        self.assertEqual(q, (F(0), F(1)))

    def test_grid_underestimates_continuous(self):
        row = [0, 1, 4]
        p0 = [F(1, 3)] * 3
        cont, _ = worst_l1_ball(row, p0, F(1))
        grid = max(expected(row, q) for q in l1_ball_grid(p0, 3, F(1)))
        self.assertGreaterEqual(cont, grid)


class TestMixedAndBounds(unittest.TestCase):
    def test_mixing_kills_know_part(self):
        costs = [[0, 3], [3, 0]]
        sup_v, _ = sup_optimal_value(costs, P2)
        self.assertEqual(sup_v, F(3, 2))
        v_mixed, w = mixed_dro_value(costs, P2, 2)
        self.assertEqual(v_mixed, sup_v)
        self.assertEqual(w, (F(1, 2), F(1, 2)))
        v_pure, _, _ = dro_value(costs, P2)
        self.assertEqual(v_pure, F(3))

    def test_stochastic_bound_slack_at_least_know(self):
        costs = [[0, 3], [3, 0]]
        for q in P2:
            b = stochastic_bounds(costs, HALF, P2, q)
            self.assertGreaterEqual(b["upper"], b["switch"])
            self.assertGreaterEqual(b["upper_slack"], b["know"])
            self.assertLessEqual(b["lower"], b["switch"])
        # q attaining supV makes the slack exactly the know part.
        b = stochastic_bounds(costs, HALF, P2, HALF)
        self.assertEqual(b["upper_slack"], b["know"])

    def test_same_value_witness(self):
        # Robust decision is optimal at q=(0,1) and that q is its worst:
        # v*(q) = 1 = vDRO.
        self.assertIn((F(0), F(1)), same_value_witness([[0, 2], [1, 1]], P2))
        # Symmetric gamble: no single q in P reaches the DRO value 3.
        self.assertEqual(same_value_witness([[0, 3], [3, 0]], P2), ())

    def test_same_value_witness_may_need_convex_hull(self):
        # No q in P={vertices} has v*(q)=vDRO=2, but the midpoint of P
        # (in conv(P), not in P) does: all three decisions cost 2 there.
        costs = [[2, 2], [3, 1], [1, 3]]
        P = [(F(1), F(0)), (F(0), F(1))]
        self.assertEqual(dro_value(costs, P)[0], F(2))
        self.assertEqual(same_value_witness(costs, P), ())
        self.assertEqual(optimal_value(costs, HALF)[0], F(2))

    def test_evpi(self):
        costs = [[0, 3], [3, 0]]
        prior = [F(1, 3)] * 3
        r = expected_value_of_information(costs, P2, prior)
        self.assertEqual(r["expected_dro_cost"], F(3, 2))
        self.assertEqual(r["expected_optimal_cost"], F(1, 2))
        self.assertEqual(r["evpi"], F(1))
        # Worst-case know part (3/2) exceeds the prior-average EVPI (1).
        d = decompose(costs, HALF, P2)
        self.assertGreater(d["know"], r["evpi"])

    def test_constant_shift_invariance(self):
        costs = [[0, 2], [1, 1]]
        shifted = [[c + 7 for c in row] for row in costs]
        d1 = decompose(costs, HALF, P2)
        d2 = decompose(shifted, HALF, P2)
        for k in ("switch", "know", "ambiguity", "total"):
            self.assertEqual(d1[k], d2[k])

    def test_scaling(self):
        costs = [[0, 3], [3, 0]]
        scaled = [[c * 2 for c in row] for row in costs]
        d1 = decompose(costs, HALF, P2)
        d2 = decompose(scaled, HALF, P2)
        self.assertEqual(d2["know"], 2 * d1["know"])


if __name__ == "__main__":
    unittest.main()
