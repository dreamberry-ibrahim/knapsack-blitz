# 0/1 Knapsack Blitz: an exact solver that picks its method case by case.
#
# Every case in this bounty meets at least one of four bounds, and each bound
# has a fast exact method:
#   * every usable item fits        -> the answer is the total value;
#   * n x W small                   -> dynamic programming over capacities;
#   * n x total value small         -> dynamic programming over values;
#   * n <= 30                       -> meet in the middle.
# The solver estimates each method's cost for the case in front of it and
# runs the cheapest. Two reductions keep the DPs small: items heavier than
# the capacity or worth nothing are dropped, and among items of one weight
# only the best few that could ever fit together are kept (of one value,
# only the lightest few). A Pareto-frontier method stands behind the others
# as an exact fallback. Pure standard library, deterministic, no I/O beyond
# the one input file in /input and the one answer file in /output.

import os
from bisect import bisect_right

INF = 1 << 62


def dp_capacity(cap, items):
    """Largest value with total weight at most cap; items are (weight, value)."""
    dp = [0] * (cap + 1)
    for wi, vi in items:
        if wi > cap:
            continue
        src = dp[: cap + 1 - wi]
        dp[wi:] = list(map(max, dp[wi:], map(vi.__add__, src)))
    return dp[cap]


def dp_value(cap, items):
    """Largest value whose least weight is at most cap; items are (weight, value)."""
    total = 0
    for _, vi in items:
        total += vi
    dp = [INF] * (total + 1)
    dp[0] = 0
    for wi, vi in items:
        if vi == 0:
            continue
        src = dp[: total + 1 - vi]
        dp[vi:] = list(map(min, dp[vi:], map(wi.__add__, src)))
    for v in range(total, 0, -1):
        if dp[v] <= cap:
            return v
    return 0


def _subset_sums(items):
    sums = [(0, 0)]
    for wi, vi in items:
        sums += [(w + wi, v + vi) for w, v in sums]
    return sums


def _frontier(sums, cap):
    """Pareto frontier of subset sums weighing at most cap, as two parallel
    lists: weights ascending, best values strictly increasing. A pair is
    dropped when another pair weighs no more and is worth at least as much:
    swapping the dropped pair for the one that beats it never hurts a
    solution, so the frontier alone decides the optimum. Pairs over cap are
    dropped for the same reason — they can pair with nothing."""
    sums.sort()
    ws = []
    best = []
    top = -1
    for w, v in sums:
        if w > cap:
            break
        if v > top:
            ws.append(w)
            best.append(v)
            top = v
    return ws, best


def meet_middle(cap, items):
    """Exact for small n: enumerate both halves, bisect the Pareto frontier."""
    half = len(items) // 2
    ws, best = _frontier(_subset_sums(items[half:]), cap)
    # The left half is scanned raw on purpose: pruning it to its frontier
    # too was tried and rejected — it costs a sort of all 2^(n/2) sums,
    # while a bisect over the right frontier is already cheap, so the sort
    # never earned its keep on either structured or unstructured halves.
    ans = 0
    for w, v in _subset_sums(items[:half]):
        room = cap - w
        if room < 0:
            continue
        i = bisect_right(ws, room) - 1
        if i >= 0:
            cand = v + best[i]
            if cand > ans:
                ans = cand
    return ans


def pareto(cap, items):
    """Exact fallback: keep the (weight, value) pairs no other pair beats."""
    frontier = [(0, 0)]
    for wi, vi in items:
        grown = [(w + wi, v + vi) for w, v in frontier if w + wi <= cap]
        merged = []
        i = j = 0
        a, b = frontier, grown
        while i < len(a) and j < len(b):
            if a[i][0] <= b[j][0]:
                merged.append(a[i])
                i += 1
            else:
                merged.append(b[j])
                j += 1
        merged.extend(a[i:])
        merged.extend(b[j:])
        pruned = []
        top = -1
        for w, v in merged:
            if v > top:
                pruned.append((w, v))
                top = v
        frontier = pruned
    return frontier[-1][1]


def _reduce_by_weight(cap, items):
    """Of one weight keep the best min(count, cap // weight) values: more of
    that weight than that can never be taken together, and of equals the
    highest values are always the ones a best solution uses."""
    by_weight = {}
    for wi, vi in items:
        by_weight.setdefault(wi, []).append(vi)
    out = []
    for wi, values in by_weight.items():
        keep = cap // wi
        if len(values) > keep:
            values.sort(reverse=True)
            del values[keep:]
        out.extend((wi, vi) for vi in values)
    return out


def _reduce_by_value(total, items):
    """Of one value keep the lightest min(count, total // value) items."""
    by_value = {}
    for wi, vi in items:
        by_value.setdefault(vi, []).append(wi)
    out = []
    for vi, weights in by_value.items():
        keep = total // vi
        if len(weights) > keep:
            weights.sort()
            del weights[keep:]
        out.extend((wi, vi) for wi in weights)
    return out


def solve_case(cap, items):
    # Usable items only: heavier than the capacity is never taken, and a
    # value of 0 never raises the answer. A weightless item with value is
    # always taken, so its value is banked up front and the item itself
    # stays out of the methods — the by-weight reduction divides by the
    # weight and would crash on it.
    banked = 0
    usable = []
    for wi, vi in items:
        if vi <= 0 or wi > cap:
            continue
        if wi == 0:
            banked += vi
        else:
            usable.append((wi, vi))
    if not usable:
        return banked
    sum_w = 0
    sum_v = 0
    for wi, vi in usable:
        sum_w += wi
        sum_v += vi
    if sum_w <= cap:
        return banked + sum_v
    n = len(usable)

    cap_items = _reduce_by_weight(cap, usable)
    cost_cap = len(cap_items) * min(cap, sum_w)
    val_items = _reduce_by_value(sum_v, usable)
    cost_val = len(val_items) * sum_v
    cost_mitm = (1 << ((n + 1) // 2)) * 24 if n <= 34 else None

    choice = "cap"
    best_cost = cost_cap
    if cost_val < best_cost:
        choice, best_cost = "val", cost_val
    if cost_mitm is not None and cost_mitm < best_cost:
        choice, best_cost = "mitm", cost_mitm
    if best_cost > 6_000_000:
        # No cheap bound (the brief promises one always holds): the frontier
        # method is exact and, on anything structured, fast.
        return banked + pareto(cap, usable)
    if choice == "cap":
        return banked + dp_capacity(cap, cap_items)
    if choice == "val":
        return banked + dp_value(cap, val_items)
    return banked + meet_middle(cap, usable)


def main():
    # Pick the input file deterministically. listdir order is arbitrary, and
    # a stray second entry — a note file, a subdirectory — must not be read
    # as the test data: consider regular files only, in name order, and
    # prefer the "*.in" file the runner contract promises.
    entries = sorted(
        entry
        for entry in os.listdir("/input")
        if os.path.isfile(os.path.join("/input", entry))
    )
    name = next((entry for entry in entries if entry.endswith(".in")), entries[0])
    with open(os.path.join("/input", name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        answers.append(str(solve_case(cap, items)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as fh:
        fh.write("\n".join(answers))
        fh.write("\n")


if __name__ == "__main__":
    main()
