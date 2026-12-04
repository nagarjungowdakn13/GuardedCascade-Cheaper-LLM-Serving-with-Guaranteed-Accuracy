"""Synthetic cascades with a known data-generating process, used to *test* the guarantees.

Synthetic data is only for verifying statistical properties of the calibration code. It is
never a substitute for, or presented as, results on real models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from guardedcascade.calibration.cascade import CascadeData, vs_largest_loss

BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class SyntheticCascade:
    """Latent difficulty ``d ~ U(0,1)``; stage ``k`` is correct iff ``q_k - d + ε_k > 0``.

    Confidence scores are ``sigmoid(sharpness · (q_k - d) + η_k)``: informative but noisy.
    """

    qualities: tuple[float, ...] = (0.45, 0.65, 0.85)
    costs: tuple[float, ...] = (1.0, 3.0, 14.0)
    model_noise: float = 0.10
    score_noise: float = 1.0
    sharpness: float = 6.0

    def __post_init__(self) -> None:
        if len(self.qualities) != len(self.costs) or len(self.qualities) < 2:
            raise ValueError("need matching qualities/costs for >= 2 stages")

    def sample_with_truth(self, n: int, rng: np.random.Generator) -> tuple[CascadeData, BoolArray]:
        return self.sample_given_difficulty(rng.random(n), rng)

    def sample_given_difficulty(
        self, difficulty: npt.ArrayLike, rng: np.random.Generator
    ) -> tuple[CascadeData, BoolArray]:
        """Sample with caller-chosen latent difficulties (used to simulate covariate shift)."""
        q = np.asarray(self.qualities)
        k = q.size
        d = np.asarray(difficulty, dtype=np.float64)[:, None]
        n = d.shape[0]
        margin = q[None, :] - d
        correct = (margin + rng.normal(0, self.model_noise, (n, k))) > 0
        logits = self.sharpness * margin[:, :-1] + rng.normal(0, self.score_noise, (n, k - 1))
        scores = 1.0 / (1.0 + np.exp(-logits))
        cost = np.asarray(self.costs)[None, :] * rng.lognormal(0.0, 0.1, (n, k))
        data = CascadeData.from_arrays(scores, vs_largest_loss(correct), cost)
        return data, correct

    def sample(self, n: int, rng: np.random.Generator) -> CascadeData:
        return self.sample_with_truth(n, rng)[0]
