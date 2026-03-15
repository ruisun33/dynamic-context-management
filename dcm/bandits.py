"""Primal-Dual Thompson Sampling implementation."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .episode import Episode
from .tokenizer import count_tokens


@dataclass
class BetaPosterior:
    """Beta distribution posterior for Bernoulli rewards."""

    alpha: float = 1.0
    beta: float = 1.0

    def sample(self) -> float:
        """Sample from posterior."""
        return np.random.beta(self.alpha, self.beta)

    def mean(self) -> float:
        """Posterior mean."""
        return self.alpha / (self.alpha + self.beta)

    def update(self, success: bool):
        """Update posterior with Bernoulli observation."""
        if success:
            self.alpha += 1
        else:
            self.beta += 1

    def update_bernoulli(self, success: int):
        """Update with 0/1 success indicator."""
        self.alpha += success
        self.beta += (1 - success)


@dataclass
class PDTSConfig:
    """Configuration for Primal-Dual Thompson Sampling."""

    budget_max: int  # Hard cap B_max (model context limit)
    budget_target: int  # Soft target B_bar (average budget)
    dual_lr: float = 0.001  # Learning rate for dual variable
    success_threshold: float = 0.5  # Threshold to binarize reward
    normalize_cost: bool = True  # Normalize cost violation by B_max
    lambda_init: float = 0.0  # Initial dual variable
    lambda_max: float = 10.0  # Cap on dual variable
    seed: int = 0

    def __post_init__(self):
        if self.budget_target > self.budget_max:
            raise ValueError("budget_target must be <= budget_max")


class PrimalDualTS:
    """
    Primal-Dual Thompson Sampling for constrained context policy selection.

    Maintains:
    - Per-(bucket, arm) Beta posteriors for reward estimation
    - Dual variable lambda for budget constraint enforcement

    The algorithm balances exploration (Thompson Sampling) with
    budget constraints (Lagrangian penalty).
    """

    def __init__(self, arms: List[str], cfg: PDTSConfig):
        """
        Initialize PD-TS.

        Args:
            arms: List of policy/arm names
            cfg: Configuration object
        """
        self.arms = arms
        self.cfg = cfg

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

        # Dual variable (shadow price for tokens)
        self.lmbda = cfg.lambda_init

        # Posteriors: bucket -> arm -> BetaPosterior
        # Use dict instead of defaultdict to avoid lambda pickling issues
        self.posteriors: Dict[str, Dict[str, BetaPosterior]] = {}

        # Statistics
        self.arm_counts: Counter = Counter()
        self.bucket_counts: Counter = Counter()

        # History for analysis
        self.lambda_history: List[float] = []
        self.usage_history: List[int] = []
        self.reward_history: List[float] = []
        self.arm_history: List[str] = []
        self.bucket_history: List[str] = []

    def bucketize(self, episode: Episode) -> str:
        """
        Map episode to a discrete bucket.

        Override this method for custom bucketing strategies.

        Args:
            episode: The episode to bucketize

        Returns:
            Bucket identifier string
        """
        ev_toks = count_tokens(episode.evidence)
        q_toks = count_tokens(episode.question)

        # Coarse evidence buckets
        if ev_toks < 500:
            evb = "ev_small"
        elif ev_toks < 2000:
            evb = "ev_med"
        else:
            evb = "ev_large"

        # Question length bucket
        qb = "q_short" if q_toks < 50 else "q_long"

        return f"{evb}|{qb}"

    def _get_bucket_posteriors(self, bucket: str) -> Dict[str, BetaPosterior]:
        """Get posteriors for a bucket, initializing if needed."""
        if bucket not in self.posteriors:
            self.posteriors[bucket] = {a: BetaPosterior(1.0, 1.0) for a in self.arms}
        return self.posteriors[bucket]

    def choose_arm(
        self,
        bucket: str,
        arm_costs: Dict[str, int],
        deterministic: bool = False,
    ) -> str:
        """
        Select policy arm using Thompson Sampling with Lagrangian penalty.

        Args:
            bucket: Context bucket identifier
            arm_costs: Dict mapping arm names to token costs
            deterministic: If True, use posterior mean instead of sampling

        Returns:
            Selected arm name
        """
        # Filter to feasible arms (under hard cap)
        feasible = [a for a, c in arm_costs.items() if c <= self.cfg.budget_max]

        if not feasible:
            # Fallback: pick minimum-cost arm
            return min(arm_costs, key=lambda a: arm_costs[a])

        best_arm, best_score = None, float("-inf")
        posteriors = self._get_bucket_posteriors(bucket)

        for arm in feasible:
            # Sample or use mean for reward estimate
            if deterministic:
                mu = posteriors[arm].mean()
            else:
                mu = posteriors[arm].sample()

            # Compute cost violation
            cost = arm_costs[arm]
            violation = cost - self.cfg.budget_target

            if self.cfg.normalize_cost:
                violation = violation / max(1, self.cfg.budget_max)

            # Lagrangian score: reward - lambda * cost_violation
            score = mu - self.lmbda * violation

            if score > best_score:
                best_score = score
                best_arm = arm

        return best_arm

    def update(
        self,
        bucket: str,
        arm: str,
        reward: float,
        tokens_used: int,
    ):
        """
        Update posteriors and dual variable after observing outcome.

        Args:
            bucket: Context bucket identifier
            arm: Selected arm name
            reward: Observed reward (e.g., F1 score)
            tokens_used: Actual token count used
        """
        # Primal update: binarize reward and update posterior
        success = 1 if reward >= self.cfg.success_threshold else 0
        posteriors = self._get_bucket_posteriors(bucket)
        posteriors[arm].update_bernoulli(success)

        # Dual update: based ONLY on token usage (not reward)
        # Gradient ascent on dual problem
        new_lambda = self.lmbda + self.cfg.dual_lr * (tokens_used - self.cfg.budget_target)
        self.lmbda = max(0.0, min(self.cfg.lambda_max, new_lambda))

        # Update statistics
        self.arm_counts[arm] += 1
        self.bucket_counts[bucket] += 1

        # Record history
        self.lambda_history.append(self.lmbda)
        self.usage_history.append(tokens_used)
        self.reward_history.append(reward)
        self.arm_history.append(arm)
        self.bucket_history.append(bucket)

    def get_arm_stats(self) -> Dict[str, Dict]:
        """Get per-arm statistics across all buckets."""
        stats = {}
        for arm in self.arms:
            total_alpha = 0
            total_beta = 0
            for bucket_posts in self.posteriors.values():
                if arm in bucket_posts:
                    total_alpha += bucket_posts[arm].alpha - 1  # Subtract prior
                    total_beta += bucket_posts[arm].beta - 1
            stats[arm] = {
                "count": self.arm_counts[arm],
                "successes": int(total_alpha),
                "failures": int(total_beta),
                "empirical_mean": total_alpha / max(1, total_alpha + total_beta),
            }
        return stats

    def summary(self) -> Dict:
        """Get summary statistics for the run."""
        return {
            "n_episodes": len(self.reward_history),
            "lambda_final": self.lmbda,
            "lambda_mean": float(np.mean(self.lambda_history)) if self.lambda_history else 0,
            "avg_tokens": float(np.mean(self.usage_history)) if self.usage_history else 0,
            "avg_reward": float(np.mean(self.reward_history)) if self.reward_history else 0,
            "arm_counts": dict(self.arm_counts),
            "bucket_counts": dict(self.bucket_counts),
            "arm_stats": self.get_arm_stats(),
        }


class FixedPolicyBaseline:
    """Baseline that always selects the same policy (no learning)."""

    def __init__(self, policy_name: str):
        self.policy_name = policy_name
        self.usage_history: List[int] = []
        self.reward_history: List[float] = []

    def choose_arm(self, bucket: str, arm_costs: Dict[str, int]) -> str:
        return self.policy_name

    def update(self, bucket: str, arm: str, reward: float, tokens_used: int):
        self.usage_history.append(tokens_used)
        self.reward_history.append(reward)

    def summary(self) -> Dict:
        return {
            "policy": self.policy_name,
            "n_episodes": len(self.reward_history),
            "avg_tokens": float(np.mean(self.usage_history)) if self.usage_history else 0,
            "avg_reward": float(np.mean(self.reward_history)) if self.reward_history else 0,
        }


class RandomPolicyBaseline:
    """Baseline that randomly selects among feasible policies."""

    def __init__(self, arms: List[str], budget_max: int, seed: int = 0):
        self.arms = arms
        self.budget_max = budget_max
        self.rng = random.Random(seed)
        self.usage_history: List[int] = []
        self.reward_history: List[float] = []

    def choose_arm(self, bucket: str, arm_costs: Dict[str, int]) -> str:
        feasible = [a for a, c in arm_costs.items() if c <= self.budget_max]
        if not feasible:
            return min(arm_costs, key=lambda a: arm_costs[a])
        return self.rng.choice(feasible)

    def update(self, bucket: str, arm: str, reward: float, tokens_used: int):
        self.usage_history.append(tokens_used)
        self.reward_history.append(reward)

    def summary(self) -> Dict:
        return {
            "policy": "random",
            "n_episodes": len(self.reward_history),
            "avg_tokens": float(np.mean(self.usage_history)) if self.usage_history else 0,
            "avg_reward": float(np.mean(self.reward_history)) if self.reward_history else 0,
        }
