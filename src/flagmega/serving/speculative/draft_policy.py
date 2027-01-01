# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose a speculative window using observed acceptance and round costs."""

import os
from bisect import bisect_right
from math import isfinite

BRANCH_STEPS = ((0, 1), (0, 2), (1, 1), (2, 1))
CONFIDENCE_EDGES = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
_LONG_CONTEXT_START = 8192


def adaptive_window_enabled(target):
    return (getattr(target, "supports_adaptive_verify", False)
            and os.environ.get("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1") != "0")


class DraftPolicy:
    """Estimate conditional acceptance from reached draft positions."""

    _SCALE_ALPHA = 0.20
    _BASE_ALPHA = 0.15
    _PRIOR_WEIGHT = 1.5
    _STALE_ROUNDS = 64
    _SPIKE_RATIO = 1.25
    _ZERO_MISS_SLOPE = 0.075
    _LONG_CONTEXT_SLOPE = 0.085
    _SIBLING_THRESHOLD = 0.12
    _TREE_COST_FACTOR = 1.015

    def __init__(self, *, max_width):
        if type(max_width) is not int or max_width < 1:
            raise ValueError("Expected a positive verify width.")
        env_width = int(os.environ.get("FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH", "10"))
        if env_width < 1:
            raise ValueError("FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH must be positive.")
        self._width_cap = min(env_width, max_width)
        self._context_length = 0
        self._max_width = max_width
        self._cpu_cold_enabled = False
        self._off_card_fraction = 0.0
        self.scale = None
        self._relative = [1.0] * max_width
        self._samples = [0] * max_width
        self._last_seen = [-self._STALE_ROUNDS] * max_width
        self._trials = [0.0] * (len(CONFIDENCE_EDGES) + 1)
        self._successes = self._trials.copy()
        self._rounds = 0

    def on_new_request(self):
        """Reset request-local acceptance while retaining recent width costs."""
        self._trials[:] = [0.0] * len(self._trials)
        self._successes[:] = self._trials

    def _reset_costs(self):
        self.scale = None
        self._relative[:] = [1.0] * self._max_width
        self._samples[:] = [0] * self._max_width
        self._last_seen[:] = [self._rounds - self._STALE_ROUNDS] * self._max_width

    def on_context_change(self, length, off_card_fraction, *, cpu_cold_enabled=False):
        if length < 0 or not 0 <= off_card_fraction <= 1:
            raise ValueError("Expected a nonnegative context and an off-card fraction in [0, 1].")
        regime_changed = (length >= _LONG_CONTEXT_START) != (self._context_length >= _LONG_CONTEXT_START)
        if (regime_changed or cpu_cold_enabled != self._cpu_cold_enabled
                or abs(off_card_fraction - self._off_card_fraction) >= 0.125):
            self._reset_costs()
        self._context_length = length
        self._cpu_cold_enabled = cpu_cold_enabled
        self._off_card_fraction = off_card_fraction

    def _slope(self):
        if self._context_length >= _LONG_CONTEXT_START:
            return self._LONG_CONTEXT_SLOPE
        if self._cpu_cold_enabled:
            return self._ZERO_MISS_SLOPE
        weight = min(1.0, self._off_card_fraction * 2.5)
        return self._ZERO_MISS_SLOPE + weight * (0.055 - self._ZERO_MISS_SLOPE)

    def _shape(self, index):
        return 1.0 + self._slope() * index

    def seed_cost(self, width, elapsed_ms):
        """Record a steady-state warmup launch at this width."""
        if not isfinite(elapsed_ms) or elapsed_ms <= 0:
            return
        index = width - 1
        shape = self._shape(index)
        if self.scale is not None and elapsed_ms > self._SPIKE_RATIO * self.scale * self.base[index]:
            return
        if index == 0 or self.scale is None:
            self.scale = elapsed_ms / shape
        self._relative[index] = min(1.35, max(0.75, elapsed_ms / (self.scale * shape)))
        self._samples[index] = 1
        self._last_seen[index] = self._rounds

    def _fresh(self, index):
        return self._rounds - self._last_seen[index] < self._STALE_ROUNDS

    @property
    def base(self):
        slope = self._slope()
        anchors = {}
        previous_index = 0
        previous_cost = 0.5
        for index, samples in enumerate(self._samples):
            if self._fresh(index):
                weight = samples / (samples + self._PRIOR_WEIGHT)
                cost = (1.0 + slope * index) * (1.0 + weight * (self._relative[index] - 1.0))
                min_slope = slope / 2 if anchors else slope
                previous_cost = max(cost, previous_cost + min_slope * (index - previous_index))
                previous_index = index
                anchors[index] = previous_cost
        if not anchors:
            return [1.0 + slope * index for index in range(self._max_width)]
        observed = list(anchors)
        values = []
        for index in range(self._max_width):
            right = bisect_right(observed, index)
            if right == 0 or right == len(observed):
                nearest = observed[0 if right == 0 else -1]
                cost = anchors[nearest] + (index - nearest) * slope
            else:
                left_index, right_index = observed[right - 1:right + 1]
                fraction = (index - left_index) / (right_index - left_index)
                cost = anchors[left_index] + fraction * (anchors[right_index] - anchors[left_index])
            values.append(cost)
        return values

    @property
    def cost_ms(self):
        scale = 1.0 if self.scale is None else self.scale
        return [scale * cost for cost in self.base]

    def probability(self, confidence):
        bucket = bisect_right(CONFIDENCE_EDGES, confidence)
        return (10.0 * confidence + self._successes[bucket]) / (10.0 + self._trials[bucket])

    def limit_width(self, limit, *, context_len=None):
        length = self._context_length if context_len is None else context_len
        cap = min(self._width_cap, 8) if length >= _LONG_CONTEXT_START else self._width_cap
        return min(limit, cap)

    def choose(self, confidences, limit):
        limit = self.limit_width(limit)
        joint = expected = 1.0
        base = self.base
        best_width, best_rate = 1, 1.0 / base[0]
        prefix_probabilities = []
        for width in range(2, limit + 1):
            joint *= self.probability(confidences[width - 2])
            prefix_probabilities.append(joint)
            expected += joint
            rate = expected / base[width - 1]
            if rate > best_rate:
                best_width, best_rate = width, rate
        if (best_width < limit and not self._fresh(best_width)
                and prefix_probabilities[best_width - 1] >= 0.35):
            return best_width + 1
        return best_width

    def choose_tree(self, draft, confidences, top_ids, top_probs, branches, limit):
        """Return tokens, parents and depths in verify order for the best prefix of the tree."""
        chain_probabilities = [self.probability(conf) for conf in confidences]
        limit = min(self.limit_width(limit), len(draft) + 1)
        width = self.choose(confidences, limit)
        best = (draft[:width - 1], list(range(width - 1)), list(range(1, width)))
        costs = self.cost_ms
        expected = joint = 1.0
        for chance in chain_probabilities[:width - 1]:
            joint *= chance
            expected += joint
        best_rate = expected / costs[width - 1]

        # The anchor has implicit candidate index zero. Candidates are listed
        # parent first so their marginal acceptance probabilities compose.
        chain_count = min(limit - 1, len(draft))
        candidates = [(index, draft[index], chain_probabilities[index]) for index in range(chain_count)]
        children = dict(zip(BRANCH_STEPS, branches, strict=False))
        expanded = {}
        for step, siblings in enumerate((3, 2, 2, 2, 1)[:min(chain_count, len(top_ids))]):
            alternate_mass = sum(top_probs[step][1:])
            if alternate_mass <= 0:
                continue
            factor = min(1.0, (1.0 - chain_probabilities[step]) / alternate_mass)
            for rank in range(1, siblings + 1):
                token = top_ids[step][rank]
                chance = factor * top_probs[step][rank]
                if token < 0 or token == draft[step] or chance < self._SIBLING_THRESHOLD:
                    continue
                sibling = len(candidates) + 1
                candidates.append((step, token, chance))
                child, child_chance = children.get((step, rank), (-1, 0.0))
                if child >= 0:
                    candidates.append((sibling, child, self.probability(child_chance)))
                    expanded[sibling] = len(candidates)

        marginal = [1.0]
        for parent, _, chance in candidates:
            marginal.append(marginal[parent] * chance)
        available = set(range(1, len(marginal)))
        selected = {0}
        best_nodes = None
        expected = 1.0
        has_branch = has_non_root = False
        pair_scores = {i: max(marginal[i], 0.5 * (marginal[i] + marginal[child]))
                       for i, child in expanded.items()}
        while available and len(selected) < limit:
            eligible = (i for i in available if candidates[i - 1][0] in selected)
            scores = pair_scores if len(selected) + 2 <= limit else {}
            index = max(eligible, key=lambda i: (scores.get(i, marginal[i]), -i), default=None)
            if index is None or marginal[index] <= 0:
                break
            parent, _, _ = candidates[index - 1]
            has_branch |= index > chain_count
            has_non_root |= parent != 0
            available.remove(index)
            selected.add(index)
            expected += marginal[index]
            rate = expected / (costs[len(selected) - 1] * (self._TREE_COST_FACTOR if has_branch else 1.0))
            # All-zero parents are reserved for the contiguous verify ABI.
            if has_branch and has_non_root and rate > best_rate:
                best_rate = rate
                best_nodes = selected.copy()
        if best_nodes is None:
            return best
        # Pack the primary chain contiguously. Its accepted prefix can publish
        # without copying KV rows even when the verify window contains siblings.
        slots = {0: 0}
        tokens, parents, depths = [], [], [0]
        for index in sorted(best_nodes - {0}):
            parent, token, _ = candidates[index - 1]
            slots[index] = len(slots)
            parent_slot = slots[parent]
            tokens.append(token)
            parents.append(parent_slot)
            depths.append(depths[parent_slot] + 1)
        return tokens, parents, depths[1:]

    def observe(self, confidences, accepted, elapsed_ms, width=None):
        cost_index = len(confidences) if width is None else width - 1
        if isfinite(elapsed_ms) and elapsed_ms > 0:
            base = self.base[cost_index]
            scale_sample = elapsed_ms / base
            if self.scale is None:
                self.scale = scale_sample
                scale_ratio = 1.0
            else:
                scale_ratio = min(2.0, max(0.5, scale_sample / self.scale))
            if elapsed_ms <= self._SPIKE_RATIO * self.scale * base:
                relative_sample = min(2.0, max(0.5, elapsed_ms / (self.scale * self._shape(cost_index))))
                if not self._fresh(cost_index):
                    self._samples[cost_index] = 0
                    self._relative[cost_index] = base / self._shape(cost_index)
                self._relative[cost_index] += self._BASE_ALPHA * (relative_sample - self._relative[cost_index])
                self._samples[cost_index] += 1
                self._last_seen[cost_index] = self._rounds + 1
            self.scale *= 1.0 + self._SCALE_ALPHA * (scale_ratio - 1.0)
        self._rounds += 1
        # Positions after the first rejection were conditioned on a rejected prefix.
        for index, confidence in enumerate(confidences[:accepted + 1]):
            bucket = bisect_right(CONFIDENCE_EDGES, confidence)
            self._trials[bucket] = 0.98 * self._trials[bucket] + 1.0
            self._successes[bucket] = 0.98 * self._successes[bucket] + (index < accepted)
