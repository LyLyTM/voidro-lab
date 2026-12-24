"""Exact-arithmetic lab for the value of information in DRO.

Self-defined finite model (inspired only by the abstract of
arXiv:2612.39687; this module does not reproduce the authors' taxonomy,
bounds, or experiments):

- finitely many decisions ``x`` and scenarios ``s``;
- a cost matrix ``C[x][s]`` of exact ``Fraction`` values;
- a nominal distribution ``p0`` over scenarios;
- an ambiguity set ``P`` given as an explicit finite list of distributions
  (typically a grid inside an L1 ball around ``p0``).

Quantities, all exact:

- ``vN``      nominal optimal value ``min_x E_p0[C_x]``;
- ``xN``      a nominal-optimal decision (tie-breaking matters, see below);
- ``supN``    worst-case expected cost of ``xN`` over ``P``;
- ``vDRO``    ``min_x sup_{q in P} E_q[C_x]``;
- ``supV``    ``sup_{q in P} v*(q)`` where ``v*(q) = min_x E_q[C_x]`` is the
  optimal value of the single stochastic problem with distribution ``q``.

The excess ``supN - vN`` telescopes into three parts:

- switch    = supN - vDRO     (gain from switching to the DRO decision)
- know      = vDRO - supV     (gain from knowing the true distribution)
- ambiguity = supV - vN       (caused by the ambiguity set alone)

``switch >= 0`` and ``know >= 0`` always. ``ambiguity >= 0`` holds when
``p0`` belongs to ``P`` (then ``supV >= v*(p0) = vN``); if ``p0`` is outside
``P`` the third part can be negative, which the census exhibits.

Standard library only. ``float`` is never used here.
"""

from fractions import Fraction
from itertools import product

F = Fraction


def _check_costs(costs):
    if not costs or not costs[0]:
        raise ValueError("cost matrix must be non-empty")
    width = len(costs[0])
    for row in costs:
        if len(row) != width:
            raise ValueError("cost matrix rows must share one width")
    return len(costs), width


def _check_dist(q, width):
    if len(q) != width:
        raise ValueError("distribution width mismatch")
    if any(v < 0 for v in q):
        raise ValueError("distribution entries must be nonnegative")
    if sum(q) != 1:
        raise ValueError("distribution must sum to 1")


def expected(row, q):
    """Exact expected cost of one decision row under distribution q."""
    return sum((F(c) * F(p) for c, p in zip(row, q)), F(0))


def optimal_value(costs, q):
    """(v*(q), tuple of optimal decisions) for one stochastic problem."""
    _check_costs(costs)
    _check_dist(q, len(costs[0]))
    vals = [expected(row, q) for row in costs]
    best = min(vals)
    return best, tuple(i for i, v in enumerate(vals) if v == best)


def worst_value(costs, x, ambiguity):
    """(sup_{q in P} E_q[C_x], tuple of attaining distributions)."""
    _check_costs(costs)
    if not ambiguity:
        raise ValueError("ambiguity set must be non-empty")
    vals = [expected(costs[x], q) for q in ambiguity]
    best = max(vals)
    return best, tuple(q for q, v in zip(ambiguity, vals) if v == best)


def dro_value(costs, ambiguity):
    """(vDRO, tuple of DRO-optimal decisions, tuple of per-decision worst)."""
    _check_costs(costs)
    worst = tuple(worst_value(costs, x, ambiguity)[0]
                  for x in range(len(costs)))
    best = min(worst)
    return best, tuple(i for i, v in enumerate(worst) if v == best), worst


def sup_optimal_value(costs, ambiguity):
    """(sup_{q in P} v*(q), tuple of attaining distributions)."""
    if not ambiguity:
        raise ValueError("ambiguity set must be non-empty")
    vals = [optimal_value(costs, q)[0] for q in ambiguity]
    best = max(vals)
    return best, tuple(q for q, v in zip(ambiguity, vals) if v == best)


def decompose(costs, p0, ambiguity, nominal_choice="first"):
    """Three-part decomposition of supN - vN, all exact Fractions.

    ``nominal_choice`` selects among nominal-optimal decisions:
    ``"first"`` (lowest index), ``"best_worst"`` (smallest worst-case cost),
    or ``"worst_worst"`` (largest worst-case cost). The components depend
    on this choice whenever the nominal problem has ties.
    """
    _check_costs(costs)
    _check_dist(p0, len(costs[0]))
    if not ambiguity:
        raise ValueError("ambiguity set must be non-empty")
    v_n, nominal_opts = optimal_value(costs, p0)
    worst = tuple(worst_value(costs, x, ambiguity)[0]
                  for x in range(len(costs)))
    if nominal_choice == "first":
        x_n = nominal_opts[0]
    elif nominal_choice == "best_worst":
        x_n = min(nominal_opts, key=lambda x: (worst[x], x))
    elif nominal_choice == "worst_worst":
        x_n = max(nominal_opts, key=lambda x: (worst[x], -x))
    else:
        raise ValueError("unknown nominal_choice: %r" % (nominal_choice,))
    sup_n = worst[x_n]
    v_dro = min(worst)
    dro_opts = tuple(i for i, v in enumerate(worst) if v == v_dro)
    sup_v, sup_v_qs = sup_optimal_value(costs, ambiguity)
    switch = sup_n - v_dro
    know = v_dro - sup_v
    ambiguity_part = sup_v - v_n
    total = sup_n - v_n
    assert switch + know + ambiguity_part == total
    return {
        "v_nominal": v_n,
        "nominal_optima": nominal_opts,
        "x_nominal": x_n,
        "sup_nominal": sup_n,
        "v_dro": v_dro,
        "dro_optima": dro_opts,
        "sup_vstar": sup_v,
        "sup_vstar_qs": sup_v_qs,
        "switch": switch,
        "know": know,
        "ambiguity": ambiguity_part,
        "total": total,
        "p0_in_ambiguity": tuple(F(v) for v in p0) in
        [tuple(F(v) for v in q) for q in ambiguity],
    }


def simplex_grid(n, denom):
    """All distributions on n scenarios with denominator ``denom``."""
    if n < 1 or denom < 1:
        raise ValueError("need n >= 1 and denom >= 1")
    out = []

    def rec(left, slots, prefix):
        if slots == 1:
            out.append(tuple(F(v, denom) for v in prefix + [left]))
            return
        for v in range(left + 1):
            rec(left - v, slots - 1, prefix + [v])

    rec(denom, n, [])
    return out


def l1_distance(p, q):
    return sum((abs(F(a) - F(b)) for a, b in zip(p, q)), F(0))


def l1_ball_grid(p0, denom, radius):
    """Grid distributions (denominator ``denom``) within L1 ``radius`` of p0.

    Note p0 itself is included only when it lies on the grid.
    """
    return [q for q in simplex_grid(len(p0), denom)
            if l1_distance(p0, q) <= F(radius)]


def worst_l1_ball(row, p0, radius):
    """Exact sup of E_q[row] over the *continuous* L1 ball around p0.

    Greedy mass transfer: moving ``delta`` of probability from a cheapest
    scenario to a most expensive one costs ``2*delta`` of L1 budget, so the
    total movable mass is ``radius/2``. Returns (value, attaining q).
    """
    _check_dist(p0, len(row))
    radius = F(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    q = [F(v) for v in p0]
    budget = radius / 2
    order_desc = sorted(range(len(row)), key=lambda s: (-F(row[s]), s))
    order_asc = sorted(range(len(row)), key=lambda s: (F(row[s]), s))
    for hi in order_desc:
        for lo in order_asc:
            if budget == 0:
                break
            if F(row[hi]) <= F(row[lo]) or hi == lo:
                continue
            delta = min(budget, q[lo])
            if delta > 0:
                q[lo] -= delta
                q[hi] += delta
                budget -= delta
        if budget == 0:
            break
    return expected(row, q), tuple(q)


def mixed_dro_value(costs, ambiguity, denom):
    """DRO value when the decision may mix (weights on a denominator grid).

    Returns (value, attaining weight tuple). With ``denom`` large this
    approaches the minimax value ``sup_{q in conv(P)} v*(q)``.
    """
    _check_costs(costs)
    best = None
    best_w = None
    for w in simplex_grid(len(costs), denom):
        mixed_row = [sum((w[x] * F(costs[x][s]) for x in range(len(costs))),
                         F(0))
                     for s in range(len(costs[0]))]
        val = max(expected(mixed_row, q) for q in ambiguity)
        if best is None or val < best:
            best, best_w = val, w
    return best, best_w


def stochastic_bounds(costs, p0, ambiguity, q):
    """Bounds on the switch gain from one stochastic problem at ``q``.

    Upper bound: ``switch <= supN - v*(q)`` because ``vDRO >= v*(q)``.
    Its slack is ``vDRO - v*(q) >= know``, with equality iff ``q`` attains
    ``supV`` -- so the know part limits how tight this bound can be.
    Lower bound: the q-optimal decision ``x_q`` is a candidate for DRO, so
    ``switch >= supN - sup_{P} E[C_{x_q}]`` (clipped at 0). This needs only
    worst-case evaluation of one decision, not a DRO solve over all x.
    """
    dec = decompose(costs, p0, ambiguity)
    v_star_q, opts_q = optimal_value(costs, q)
    upper = dec["sup_nominal"] - v_star_q
    cand_worst = min(worst_value(costs, x, ambiguity)[0] for x in opts_q)
    lower = max(F(0), dec["sup_nominal"] - cand_worst)
    return {
        "switch": dec["switch"],
        "upper": upper,
        "upper_slack": upper - dec["switch"],
        "lower": lower,
        "know": dec["know"],
        "vstar_q": v_star_q,
    }


def same_value_witness(costs, ambiguity):
    """Distributions q in P with v*(q) == vDRO (single stochastic problem
    already has the DRO optimal value). Empty tuple if none in P."""
    v_dro, _, _ = dro_value(costs, ambiguity)
    return tuple(q for q in ambiguity
                 if optimal_value(costs, q)[0] == v_dro)


def expected_value_of_information(costs, ambiguity, prior):
    """EVPI-style quantities under a prior ``prior`` over the list P.

    Returns exact Fractions: expected cost of the DRO decision when q is
    drawn from the prior but unknown, expected optimal value when q is
    revealed before choosing, and their difference. Contrast with the
    worst-case ``know`` part, which needs no prior.
    """
    if len(prior) != len(ambiguity):
        raise ValueError("prior must weight every distribution in P")
    _check_dist(prior, len(ambiguity))
    _, dro_opts, _ = dro_value(costs, ambiguity)
    x_d = dro_opts[0]
    exp_dro = sum((F(mu) * expected(costs[x_d], q)
                   for mu, q in zip(prior, ambiguity)), F(0))
    exp_opt = sum((F(mu) * optimal_value(costs, q)[0]
                   for mu, q in zip(prior, ambiguity)), F(0))
    return {
        "expected_dro_cost": exp_dro,
        "expected_optimal_cost": exp_opt,
        "evpi": exp_dro - exp_opt,
    }


def all_cost_matrices(n_decisions, n_scenarios, values):
    """Yield every cost matrix with entries in ``values`` (tuples of tuples)."""
    for flat in product(values, repeat=n_decisions * n_scenarios):
        yield tuple(
            tuple(flat[i * n_scenarios:(i + 1) * n_scenarios])
            for i in range(n_decisions))
