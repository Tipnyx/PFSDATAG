"""Reproducible GA and validation selection with batched exact chain decoding."""
from __future__ import annotations

from itertools import product
from collections import defaultdict

import numpy as np

from .core import TOL, chains


class _Step:
    """Compressed transitions for all chains at a given depth.

    Prefix scores have shape (states, models). Pool every source row once by
    endpoint identity, so a chain with many candidates needs no K×K matrix.
    Each row's null state comes first, then its non-null candidates.
    """

    def __init__(self, transitions, reverse):
        source, starts, nulls, destinations, rows = [], [], [], [], []
        groups, begins, matches, gather = [], [], [], []
        src_end, dst_end = (0, 1) if reverse else (1, 0)
        for idx, ((left, old), (right, new)) in enumerate(transitions):
            starts.append(len(source))
            source.extend(range(left, left + len(old) + 1))
            nulls.append(right)
            by_endpoint = defaultdict(list)
            for j, c in enumerate(old, 1):
                by_endpoint[tuple(c["link"][src_end])].append(left + j)
            pool = {}
            for key, entries in by_endpoint.items():
                pool[key] = len(begins)
                begins.append(len(groups))
                groups.extend(entries)
            for j, c in enumerate(new, 1):
                key = tuple(c["link"][dst_end])
                if key in pool:
                    matches.append(len(destinations))
                    gather.append(pool[key])
                destinations.append(right + j)
                rows.append(idx)
        self.source, self.starts, self.nulls, self.dst, self.rows = map(
            np.asarray, (source, starts, nulls, destinations, rows))
        self.groups, self.begins, self.matches, self.gather = [
            np.asarray(a, dtype=np.intp) for a in (groups, begins, matches, gather)
        ]

    def advance(self, dp, lam):
        best = np.maximum.reduceat(dp[self.source], self.starts, axis=0)
        fallback = np.maximum(dp[self.source[self.starts]], best - lam)
        gain = fallback[self.rows]
        if self.matches.size:
            shared = np.maximum.reduceat(dp[self.groups], self.begins, axis=0)
            gain[self.matches] = np.maximum(gain[self.matches], shared[self.gather])
        dp[self.dst] += gain
        dp[self.nulls] += best


def _segments(seq):
    """Remove conflict-free links, whose objective is fully separable."""
    part = []
    for start, candidates in seq:
        if part:
            previous = part[-1][1]
            all_match = (
                not previous or not candidates or
                len({tuple(c["link"][1]) for c in previous}
                    | {tuple(c["link"][0]) for c in candidates}) == 1
            )
            if all_match:
                yield part
                part = []
        part.append((start, candidates))
    if part:
        yield part


class _Batch:
    """Freeze geometry and evaluator alignment for a single split.

    Truth is used only to count correct predictions. Missed dimensions remain
    in their building's denominator even if no corresponding row was detected.
    """

    def __init__(self, cases):
        features, flags, truth_ids, row_ids, mass = [], [], [], [], []
        starts, segments = [], []
        n_buildings = 0
        self.n_labels = 0
        self.active = np.zeros(5, dtype=int)
        self.n_detected = 0
        for prepared, truth in cases:
            n = sum(1 for v, dims in truth.items() if not v.startswith("_")
                    for gt in dims.values() if gt.get("pair"))
            if not n:
                continue
            n_buildings += 1
            self.n_labels += n
            for v, records in prepared.items():
                labels = truth.get(v, {})
                for seq in chains(records):
                    chain = []
                    for row in seq:
                        candidates = row["candidates"]
                        chain.append((len(features), candidates))
                        gt = labels.get(row["dim"]["id"], {}).get("pair")
                        if gt:
                            row_ids.append(len(starts))
                            mass.append(1.0 / n)
                            truth_ids.append(-1)
                            self.active += row["active"]
                            self.n_detected += 1
                        starts.append(len(features))
                        features.append([None] * 5)
                        flags.append(0)
                        for c in candidates:
                            if gt and tuple(c["pair"]) == tuple(gt):
                                truth_ids[-1] = len(features)
                            features.append(c["f"])
                            flags.append(c["H"])
                    segments.extend(s for s in _segments(chain) if len(s) > 1)
        if not n_buildings:
            raise ValueError("该数据分区没有可评价的对象对真值，无法训练或选参。")
        self.n_buildings = n_buildings
        self.mass = np.asarray(mass) / n_buildings
        self.labels = np.asarray(truth_ids, dtype=np.intp)
        self.rows = np.asarray(row_ids, dtype=np.intp)
        self.starts = np.asarray(starts, dtype=np.intp)
        self.sizes = np.diff(np.append(self.starts, len(features)))
        if self.starts.size:
            array = np.asarray(features, dtype=np.float64)
            self.mask = np.isfinite(array).astype(float)
            self.mask[self.starts, 0] = 1.0  # null scores overwritten below
            self.f = np.nan_to_num(array)
            self.support = np.asarray(flags, dtype=np.bool_)
        self.steps = []
        for rev in (False, True):
            levels = defaultdict(list)
            for seg in segments:
                items = seg[::-1] if rev else seg
                for k, edge in enumerate(zip(items, items[1:])):
                    levels[k].append(edge)
            self.steps.append([_Step(edges, rev) for edges in levels.values()])

    def evaluate(self, weights, eta=0, lam=0.15, beta=0.6):
        """Return macro accuracy and wrong accepted count for each model."""
        weights = np.atleast_2d(np.asarray(weights, dtype=float))
        if not self.rows.size:
            return np.zeros(len(weights)), np.zeros(len(weights), dtype=int)
        local = np.einsum("sf,mf->sm", self.f, weights)
        local /= np.einsum("sf,mf->sm", self.mask, weights)
        if np.any(eta):
            local[self.support] += eta * (1 - local[self.support])
        local[self.starts] = beta
        if self.steps[0] and np.any(lam):
            left, right = local.copy(), local.copy()
            for steps, dp in zip(self.steps, (left, right)):
                for step in steps:
                    step.advance(dp, lam)
            local = left + right - local

        # Sum prefix and suffix maxima through each state. Only a unique
        # optimum is accepted. The same 1e-9 absolute tolerance as core.py
        # is used on the total score, not each edge or rounded local score.
        optimum = np.maximum.reduceat(local, self.starts, axis=0)
        alive = local >= np.repeat(optimum - TOL, self.sizes, axis=0)
        unique = np.add.reduceat(alive, self.starts, axis=0)[self.rows] == 1
        accepted = unique & ~alive[self.starts[self.rows]]
        correct = accepted & (self.labels >= 0)[:, None] & alive[self.labels]
        return np.einsum("r,rm->m", self.mass, correct), (accepted & ~correct).sum(axis=0)


def _search(batch, rng, count, updates):
    population = rng.uniform(0.01, 1.0, size=(count, 5))
    history = []
    for generation in range(updates + 1):
        normalized = population / population.sum(axis=1, keepdims=True)
        fitness, _ = batch.evaluate(normalized, eta=0, lam=0.15, beta=0.6)
        order = np.argsort(-fitness, kind="stable")
        best = order[0]
        history.append({
            "generation": generation, "best": float(fitness[best]),
            "mean": float(fitness.mean()),
            **{f"w{k}": float(w) for k, w in enumerate(normalized[best], start=1)},
        })
        if generation == updates:
            return normalized[best].tolist(), history

        # Preserve the two elites, including the earliest incumbent on ties.
        n = count - 2
        tournaments = rng.integers(count, size=(2 * n, 3))
        idx = tournaments[np.arange(2 * n), fitness[tournaments].argmax(axis=1)]
        a, b = np.split(population[idx], 2)
        gamma = rng.random((n, 1))
        kids = gamma * a + (1 - gamma) * b
        mutation = rng.random(kids.shape) < 0.2
        kids += mutation * rng.normal(0, 0.1, kids.shape)
        population = np.vstack([population[order[:2]], np.clip(kids, 0.01, 1)])


def _validate(batch, weights):
    settings = list(product((0., .1, .25, .5, .75), (0., .05, .15, .30),
                            (.45, .55, .60, .65, .75)))
    grid = []
    for offset in range(0, len(settings), 20):
        chunk = settings[offset:offset+20]
        accuracy, wrong = batch.evaluate([weights] * len(chunk), *np.asarray(chunk).T)
        for (eta, lam, beta), acc, errors in zip(chunk, accuracy, wrong):
            grid.append({"eta": eta, "lam": lam, "beta": beta, "accuracy": float(acc),
                         "wrong": int(errors)})

    def rank(row):
        return (-round(row["accuracy"], 14), row["wrong"], row["eta"], row["lam"], -row["beta"])

    winner = min(grid, key=rank)
    positive = min((r for r in grid if r["eta"] > 0), key=rank)
    return grid, winner, positive


def fit(train_cases, val_cases, seed=42, smoke=False):
    """Learn five weights with eta=0, then choose parameters on validation only."""
    training = _Batch(train_cases)
    weights, history = _search(training, np.random.default_rng(seed),
                               8 if smoke else 32, 3 if smoke else 50)
    validation = _Batch(val_cases)
    grid, winner, positive = _validate(validation, weights)
    return {
        "seed": int(seed), "weights": weights,
        "eta": winner["eta"], "lam": winner["lam"], "beta": winner["beta"],
        "positive_eta": positive["eta"], "positive": positive,
        "history": history, "grid": grid, "val_accuracy": winner["accuracy"],
        "n_train_labels": training.n_labels, "n_train_buildings": training.n_buildings,
        "activation": (training.active / training.n_labels).tolist(),
        "n_val_labels": validation.n_labels, "n_val_buildings": validation.n_buildings,
    }
