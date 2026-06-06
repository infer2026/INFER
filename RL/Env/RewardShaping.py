"""Configurable terminal-reward shaping for the ExploreKit hierarchical RL.

The default config reproduces the historical reward exactly:
``100 * clip(RRE_AUC, 0, 100) + 5 * sign(RRE_AUC)``.

Ablatable extensions (see plans/generalization_improvement_plan.md, section L):
  * L1  multi-metric RRE blend (AUC + log-loss + F1) -- densifies the signal
        because log-loss/F1 move even when the AUC ranking ties.
  * L2  delta over a per-dataset rolling baseline (zero-mean, dataset-fair).
  * L7  per-dataset z-scored reward (scale-free across datasets).
  * L3  novelty bonus on a feature fingerprint (gated on a positive RRE).

When L2 or L7 is enabled the reward becomes *signed*; the Outer env must then
stop clamping negative inner scores to zero (see ``signed_rewards``).
"""

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Hashable, Tuple

from RL.Env.FeaturesCache.DatasetScoreCache import ScoreMetrics

_EPS = 1e-6


@dataclass
class RewardShapingConfig:
    # L1 -- multi-metric blend
    multi_metric: bool = False
    weight_auc: float = 1.0
    weight_logloss: float = 1.0
    weight_f1: float = 1.0
    # When True the Inner "is-improving" trigger uses the blended delta instead
    # of raw AUC (densifies the Inner's intermediate IMPROVE_SCORE signal).
    blend_inner_improve: bool = False

    # L2 -- per-dataset rolling-baseline subtraction
    rolling_baseline: bool = False
    sma_window: int = 50

    # L7 -- per-dataset z-score
    zscore: bool = False

    # L3 -- novelty bonus
    novelty: bool = False
    novelty_beta: float = 0.3

    # scaling of the (clipped) RRE in the un-centered path
    max_clip: float = 100.0
    rre_scale: float = 100.0
    sign_bonus: float = 5.0

    @property
    def signed_rewards(self) -> bool:
        """Centering modes emit zero-mean (possibly negative) rewards."""
        return self.rolling_baseline or self.zscore

    @property
    def requires_full_metrics(self) -> bool:
        return self.multi_metric or self.blend_inner_improve

    def is_default(self) -> bool:
        return not (self.multi_metric or self.blend_inner_improve
                    or self.rolling_baseline or self.zscore or self.novelty)

    def describe(self) -> str:
        if self.is_default():
            return "reward_shaping=default(AUC RRE, 100*clip+5*sign)"
        parts = []
        if self.multi_metric:
            parts.append(f"L1_multi_metric(w={self.weight_auc}/{self.weight_logloss}/{self.weight_f1})")
        if self.blend_inner_improve:
            parts.append("L1_blend_inner_improve")
        if self.rolling_baseline:
            parts.append(f"L2_rolling_baseline(window={self.sma_window})")
        if self.zscore:
            parts.append("L7_zscore")
        if self.novelty:
            parts.append(f"L3_novelty(beta={self.novelty_beta})")
        return "reward_shaping=" + "+".join(parts)


class _RunningMeanStd:
    """Welford running mean/variance for a single dataset stream."""
    __slots__ = ("count", "mean", "m2")

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def mean_std(self) -> Tuple[float, float]:
        if self.count < 2:
            return self.mean, 1.0
        return self.mean, math.sqrt(self.m2 / (self.count - 1))


class TerminalRewardShaper:
    """Stateful shaper shared across episodes (holds per-dataset running stats)."""

    def __init__(self, config: RewardShapingConfig = None):
        self.config = config or RewardShapingConfig()
        self._sma: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=self.config.sma_window))
        self._rms: Dict[str, _RunningMeanStd] = defaultdict(_RunningMeanStd)
        self._novelty_count: Dict[Hashable, int] = defaultdict(int)

    @property
    def signed_rewards(self) -> bool:
        return self.config.signed_rewards

    @property
    def requires_full_metrics(self) -> bool:
        return self.config.requires_full_metrics

    # region improvement decision (Inner intermediate reward)
    @staticmethod
    def _rre(error_baseline: float, error_new: float) -> float:
        """Relative error reduction with the same guards as the legacy code."""
        if error_new < _EPS:
            return 1.0
        if error_baseline < _EPS:
            return 1.0
        return (error_baseline - error_new) / error_baseline

    def blended_rre(self, baseline: ScoreMetrics, new: ScoreMetrics) -> float:
        """Weighted mean of per-metric RREs. With multi_metric off this is just
        the AUC RRE, reproducing the historical reward."""
        rres, weights = [], []

        rres.append(self._rre(1.0 - baseline.auc, 1.0 - new.auc))
        weights.append(self.config.weight_auc)

        if self.config.multi_metric:
            if not (math.isnan(baseline.logloss) or math.isnan(new.logloss)):
                # log-loss is already an error: lower is better.
                rres.append(self._rre(baseline.logloss, new.logloss))
                weights.append(self.config.weight_logloss)
            if not (math.isnan(baseline.f1) or math.isnan(new.f1)):
                rres.append(self._rre(1.0 - baseline.f1, 1.0 - new.f1))
                weights.append(self.config.weight_f1)

        total_weight = sum(weights)
        if total_weight <= 0:
            return 0.0
        return sum(r * w for r, w in zip(rres, weights)) / total_weight

    def is_improving(self, baseline: ScoreMetrics, new: ScoreMetrics) -> bool:
        """Whether to grant the Inner's intermediate IMPROVE_SCORE."""
        if self.config.blend_inner_improve:
            return self.blended_rre(baseline, new) > 0.0
        return new.auc > baseline.auc
    # endregion

    def terminal_reward(self, baseline: ScoreMetrics, new: ScoreMetrics,
                        dataset_name: str, fingerprint: Hashable = None) -> float:
        """Final reward returned to the Outer agent for one generated feature."""
        rre = self.blended_rre(baseline, new)

        if self.config.rolling_baseline:
            window = self._sma[dataset_name]
            baseline_sma = (sum(window) / len(window)) if window else 0.0
            window.append(rre)
            reward = self.config.rre_scale * (rre - baseline_sma)
        elif self.config.zscore:
            rms = self._rms[dataset_name]
            mean, std = rms.mean_std()
            rms.update(rre)
            reward = self.config.rre_scale * ((rre - mean) / (std + _EPS))
        else:
            clipped = max(0.0, min(rre, self.config.max_clip))
            sign = (rre > 0) - (rre < 0)
            reward = self.config.rre_scale * clipped + self.config.sign_bonus * sign

        if self.config.novelty and rre > 0.0 and fingerprint is not None:
            count = self._novelty_count[fingerprint]
            reward += self.config.novelty_beta / math.sqrt(count + 1)
            self._novelty_count[fingerprint] = count + 1

        return float(reward)
