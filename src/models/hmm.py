"""Discrete hidden Markov model over item indices.

The model is intentionally self-contained (no ``hmmlearn`` dependency): it
fits ``A``, ``B`` and the initial distribution with Baum-Welch EM, using
scaled forward-backward. Emissions are categorical items, so ``B`` has shape
``(n_states, n_items)``; this is fine for the stage-4 catalogs (up to 20k
items). For million-item catalogs emissions should be pooled over categories
or clusters.

The emission prior is the training popularity distribution, which keeps
unused states well-defined and makes the model fall back gracefully on items
that are rare within a state.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.evaluation.states import forward_backward, forward_filter, viterbi
from src.models.base import (
    ModelError,
    SequenceBatch,
    SequenceRecommender,
    popularity_from_batch,
)

_EPS = 1e-12


class DiscreteHMM(SequenceRecommender):
    """Categorical HMM with EM fitting, Viterbi decoding and filtering."""

    name = "hmm"

    def __init__(
        self,
        n_items: int | None = None,
        *,
        n_states: int = 4,
        n_iter: int = 50,
        tol: float = 1e-4,
        transition_alpha: float = 0.1,
        emission_alpha: float = 0.1,
        n_restarts: int = 1,
        seed: int = 42,
        init_distinguishability: float = 0.9,
    ) -> None:
        if int(n_states) <= 0:
            raise ModelError("n_states must be positive")
        if int(n_iter) <= 0:
            raise ModelError("n_iter must be positive")
        if float(tol) < 0.0:
            raise ModelError("tol must be non-negative")
        if float(transition_alpha) <= 0.0 or float(emission_alpha) <= 0.0:
            raise ModelError("Smoothing priors must be positive")
        if int(n_restarts) <= 0:
            raise ModelError("n_restarts must be positive")
        if not 0.0 <= float(init_distinguishability) <= 1.0:
            raise ModelError("init_distinguishability must be in [0, 1]")
        super().__init__(
            n_items=n_items,
            n_states=int(n_states),
            n_iter=int(n_iter),
            tol=float(tol),
            transition_alpha=float(transition_alpha),
            emission_alpha=float(emission_alpha),
            n_restarts=int(n_restarts),
            seed=int(seed),
            init_distinguishability=float(init_distinguishability),
        )
        self.initial_: np.ndarray | None = None
        self.transition_: np.ndarray | None = None
        self.emission_: np.ndarray | None = None
        self.popularity_: np.ndarray | None = None
        self.log_likelihood_: float | None = None
        self.log_likelihood_history_: list[float] = []
        self.n_iter_run_: int = 0

    @property
    def n_states(self) -> int:
        return int(self.params["n_states"])

    def _initialize(
        self, rng: np.random.Generator, popularity: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_states = self.n_states
        n_items = popularity.size
        order = rng.permutation(n_items)
        blocks = np.array_split(order, n_states)
        specific = np.zeros((n_states, n_items), dtype=float)
        for state, block in enumerate(blocks):
            weights = 1.0 / (np.arange(block.size) + 1.0)
            specific[state, block] = weights / weights.sum()
        distance = float(self.params["init_distinguishability"])
        emission = (1.0 - distance) * popularity[None, :] + distance * specific
        emission /= emission.sum(axis=1, keepdims=True)

        if n_states == 1:
            transition = np.ones((1, 1), dtype=float)
        else:
            transition = np.full((n_states, n_states), 0.1 / (n_states - 1), dtype=float)
            np.fill_diagonal(transition, 0.9)
        initial = np.full(n_states, 1.0 / n_states, dtype=float)
        return transition, emission, initial

    def _em(
        self,
        batch: SequenceBatch,
        transition: np.ndarray,
        emission: np.ndarray,
        initial: np.ndarray,
        popularity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], int, float]:
        n_states = self.n_states
        n_items = batch.n_items
        transition_alpha = float(self.params["transition_alpha"])
        emission_alpha = float(self.params["emission_alpha"])
        tolerance = float(self.params["tol"])
        history: list[float] = []
        previous = -np.inf
        total = -np.inf
        iterations = 0

        for iteration in range(int(self.params["n_iter"])):
            initial_counts = np.zeros(n_states, dtype=float)
            transition_counts = np.zeros((n_states, n_states), dtype=float)
            emission_counts = np.zeros((n_states, n_items), dtype=float)
            total = 0.0
            for sequence in batch.sequences:
                probabilities = emission[:, sequence].T
                gamma, expected_transitions, log_likelihood = forward_backward(
                    initial, transition, probabilities, eps=_EPS
                )
                initial_counts += gamma[0]
                transition_counts += expected_transitions
                for step, item in enumerate(sequence.tolist()):
                    emission_counts[:, item] += gamma[step]
                total += log_likelihood

            initial = initial_counts + transition_alpha
            initial /= initial.sum()
            transition = transition_counts + transition_alpha
            transition /= transition.sum(axis=1, keepdims=True)
            emission = emission_counts + emission_alpha * popularity[None, :]
            row_sums = emission.sum(axis=1, keepdims=True)
            empty = row_sums[:, 0] <= 0.0
            if empty.any():
                emission[empty] = popularity[None, :]
                row_sums = emission.sum(axis=1, keepdims=True)
            emission /= row_sums

            history.append(float(total))
            iterations = iteration + 1
            if np.isfinite(previous) and total - previous < tolerance:
                break
            previous = total

        return transition, emission, initial, history, iterations, float(total)

    def _fit(self, batch: SequenceBatch) -> None:
        if self.n_states > batch.n_items:
            raise ModelError("n_states cannot exceed the number of items")
        _, popularity = popularity_from_batch(batch, smoothing=1.0)
        self.popularity_ = popularity

        best: tuple[float, np.ndarray, np.ndarray, np.ndarray, list[float], int] | None = None
        for restart in range(int(self.params["n_restarts"])):
            rng = np.random.default_rng(int(self.params["seed"]) + restart)
            transition, emission, initial = self._initialize(rng, popularity)
            result = self._em(batch, transition, emission, initial, popularity)
            transition, emission, initial, history, iterations, total = result
            if best is None or total > best[0]:
                best = (total, transition, emission, initial, history, iterations)
        assert best is not None
        total, transition, emission, initial, history, iterations = best
        self.transition_ = transition
        self.emission_ = emission
        self.initial_ = initial
        self.log_likelihood_ = total
        self.log_likelihood_history_ = history
        self.n_iter_run_ = iterations

    def _log_parameters(self) -> tuple[np.ndarray, np.ndarray]:
        self._require_fitted()
        assert self.initial_ is not None and self.transition_ is not None
        return np.log(np.clip(self.initial_, _EPS, None)), np.log(
            np.clip(self.transition_, _EPS, None)
        )

    def _log_emissions(self, items: np.ndarray) -> np.ndarray:
        assert self.emission_ is not None
        return np.log(np.clip(self.emission_[:, items].T, _EPS, None))

    def predict_state_posteriors(self, history: Sequence[int]) -> np.ndarray:
        """Filtered posterior ``P(s_t | history)`` for every history position."""

        items = self.history_array(history)
        if items.size == 0:
            assert self.initial_ is not None
            return self.initial_[None, :].copy()
        log_initial, log_transition = self._log_parameters()
        posteriors, _ = forward_filter(log_initial, log_transition, self._log_emissions(items))
        return posteriors

    def predict_state(self, history: Sequence[int]) -> int:
        posteriors = self.predict_state_posteriors(history)
        return int(np.argmax(posteriors[-1]))

    def predict_state_path(self, history: Sequence[int], *, method: str = "viterbi") -> np.ndarray:
        items = self.history_array(history)
        if items.size == 0:
            return np.empty(0, dtype=np.int64)
        if method == "viterbi":
            log_initial, log_transition = self._log_parameters()
            return viterbi(log_initial, log_transition, self._log_emissions(items))
        if method == "filter":
            return np.argmax(self.predict_state_posteriors(items), axis=1)
        raise ModelError("method must be 'viterbi' or 'filter'")

    def predict_scores(self, history: Sequence[int]) -> np.ndarray:
        self._require_fitted()
        assert self.emission_ is not None and self.initial_ is not None
        items = self.history_array(history)
        if items.size == 0:
            return self.initial_ @ self.emission_
        posteriors = self.predict_state_posteriors(items)
        return posteriors[-1] @ self.emission_


HMM = DiscreteHMM


def build_hmm(**params: object) -> SequenceRecommender:
    return DiscreteHMM(**params)  # type: ignore[arg-type]
