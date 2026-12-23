"""Label-free score replay and video-disjoint model selection for LVBench C."""

import numpy as np
from memory_rank import THRESHOLDS, best, coarse, route, smooth, z

# First candidate wins exact training ties. All C1 variants share B's shortlist.
C1 = ("fusion", "token", "head", "context", "fine", "head70", "context70")
C2 = (
    "multi",
    "smooth_multi",
    "multi_mean",
    "multi_local",
    "multi_visual",
    "multi_coarse",
    "multi_rrf",
    "multi_short",
    "multi_fine",
)


def gate_reason(tail, final_k, first_hit):
    """First missing evidence rank is 1-based, or 0 if absent in the first three."""
    cap = sum(tail <= t for t in THRESHOLDS)
    if not 0 <= final_k <= cap or first_hit not in range(4):
        raise ValueError("Inconsistent gate trace")
    if not first_hit:
        reason = "no_top3_hit"
    elif cap == 0:
        reason = "tail_reject"
    elif cap < first_hit:
        reason = "tail_truncate"
    elif final_k < first_hit:
        reason = "gain_reject" if final_k == 0 else "gain_truncate"
    else:
        reason = "adopted"
    return cap, reason


def rank_candidates(s, cold):
    """Return ranks, confidence signals and tail. No labels, intervals or answers."""
    order, tail, _, context = route(s, cold)
    pool = np.flatnonzero(cold)
    short = s["short"]
    lang, image, _ = coarse(s)
    ctx, tok, head = z(context[short]), z(s["token"]), z(s["head"])
    fine = 0.5 * ctx + 0.25 * tok + 0.25 * head

    def local(score):
        return short[np.lexsort((short, -score))]

    orders = {
        "fusion": order,
        "token": local(s["token"]),
        "head": local(s["head"]),
        "context": short,
        "fine": local(tok + head),
        "head70": local(0.7 * head + 0.15 * (ctx + tok)),
        "context70": local(0.7 * ctx + 0.15 * (tok + head)),
    }
    # Full-history alternatives can retrieve items outside B's shortlist.
    multi = s["multi"].astype(float)
    for name in ("mean", "local", "visual", "multi"):
        orders[name] = best(s["original_mean" if name == "mean" else name], pool)
    m = z(multi)
    orders["smooth_multi"] = best(smooth(m), pool)
    for name, val in (
        ("mean", s["original_mean"]),
        ("local", s["local"]),
        ("visual", s["visual"]),
        ("coarse", context),
    ):
        orders["multi_" + name] = best(0.75 * m + 0.25 * z(val), pool)

    # Equal reciprocal rank fusion over the two reconstructed top-96 lists.
    # A missing list entry contributes zero, never an invented token/head score.
    rrf = np.zeros(len(cold))
    for name in ("multi", "fusion"):
        ids = orders[name][:96]
        rrf[ids] += 1.0 / (10 + np.arange(1, len(ids) + 1))
    orders["multi_rrf"] = best(rrf, pool)
    orders["multi_short"] = local(multi[short])
    orders["multi_fine"] = local(0.75 * z(multi[short]) + 0.25 * z(fine))

    first = order[0]
    sorted_scores = np.sort(fine)[::-1]
    neighbors = [j for j in (first - 1, first + 1) if 0 <= j < len(context)]
    confidence = {
        "1-tail": 1 - tail,
        "peak": sorted_scores[0],
        "margin12": sorted_scores[0] - sorted_scores[1],
        "top3_z": z(sorted_scores)[:3].mean(),
        "language": lang[first],
        "visual": image[first],
        "nearby": context[neighbors].mean(),
        "token_head": len(set(orders["token"][:3]) & set(orders["head"][:3])) / 3,
    }
    return orders, confidence, tail


def video_folds(videos, seed):
    vids = np.unique(videos)
    if len(vids) < 2:
        raise ValueError("At least two complete videos required")
    rng = np.random.default_rng(seed)
    rng.shuffle(vids)
    mapping = {v: j % min(5, len(vids)) for j, v in enumerate(vids)}
    return np.array([mapping[v] for v in videos])


def auc(scores, y):
    """Mann-Whitney AUROC with half credit for ties."""
    pos, neg = scores[y], scores[~y]
    if not len(pos) or not len(neg):
        return None
    diff = pos[:, None] - neg
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def fit_confidence(x, y, test):
    """Fixed L2 logistic model, fitted only on training rows. Intercept unpenalized."""
    if len(np.unique(y)) == 1:
        p = (y.sum() + 1) / (len(y) + 2)
        return np.full(len(x), p), np.full(len(test), p)
    mu = x.mean(0)
    std = np.maximum(x.std(0), 1e-6)

    def design(values):
        return np.column_stack(
            [np.ones(len(values)), np.clip((values - mu) / std, -6, 6)]
        )

    def sigmoid(logits):
        return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))

    a = design(x)
    penalty = np.diag([0.0] + [10.0] * x.shape[1])
    w = np.zeros(a.shape[1])
    for _ in range(40):
        p = sigmoid(a @ w)
        h = a.T @ (a * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(h, a.T @ (p - y) + penalty @ w)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return sigmoid(a @ w), sigmoid(design(test) @ w)


def crossfit(folds, x, hits):
    """Training objective is question-weighted Hit@3. Never optimize on QA answers."""
    n = len(folds)
    prediction = np.zeros(n)
    accept = {q: np.zeros(n, dtype=bool) for q in (10, 25)}
    selections = {key: [""] * n for key in ("c1_oof", "c2_oof")}
    log = []
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        train_p, prediction[test] = fit_confidence(
            x[train], hits["fusion"][train], x[test]
        )
        entry = {"fold": int(fold), "train": int(train.sum()), "test": int(test.sum())}
        for q, flags in accept.items():
            cutoff = float(np.quantile(train_p, 1 - q / 100))
            flags[test] = prediction[test] > cutoff
            entry[f"cut{q}"] = cutoff
        for key, candidates in (("c1_oof", C1), ("c2_oof", C2)):
            wins = {name: int(hits[name][train].sum()) for name in candidates}
            winner = max(wins, key=wins.get)
            entry[key] = winner
            entry[key + "_train_hits"] = wins
            for i in np.flatnonzero(test):
                selections[key][i] = winner
        log.append(entry)
    return prediction, accept, selections, log
