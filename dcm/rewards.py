"""
Reward functions for evaluating model predictions.

Supports:
- Exact Match (EM)
- F1 Score (token-level)
- LLM-as-Judge (semantic evaluation)
"""

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from collections import Counter


class RewardFunction(ABC):
    """
    Abstract base class for reward functions.

    All reward functions should:
    1. Take prediction and gold answer
    2. Return a score between 0.0 and 1.0
    3. Optionally return metadata about the evaluation
    """

    @abstractmethod
    def compute(
        self,
        prediction: str,
        gold_answer: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Compute reward for a prediction.

        Args:
            prediction: Model's predicted answer
            gold_answer: Ground truth answer
            **kwargs: Additional context (question, evidence, etc.)

        Returns:
            Dict with:
            - score: Float between 0.0 and 1.0
            - correct: Boolean indicating if prediction is correct
            - metadata: Additional evaluation details
        """
        pass

    def normalize_answer(self, text: str) -> str:
        """
        Normalize answer text for comparison.

        - Lowercase
        - Remove articles (a, an, the)
        - Remove punctuation
        - Remove extra whitespace
        """
        text = text.lower()

        # Remove articles
        text = re.sub(r'\b(a|an|the)\b', ' ', text)

        # Remove punctuation
        text = re.sub(r'[^\w\s]', ' ', text)

        # Normalize whitespace
        text = ' '.join(text.split())

        return text


class ExactMatchReward(RewardFunction):
    """
    Exact Match (EM) reward function.

    Returns 1.0 if prediction exactly matches gold answer (after normalization).
    Returns 0.0 otherwise.
    """

    def __init__(self, normalize: bool = True):
        """
        Args:
            normalize: Whether to normalize text before comparison
        """
        self.normalize = normalize

    def compute(
        self,
        prediction: str,
        gold_answer: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Compute exact match reward."""
        if self.normalize:
            pred_normalized = self.normalize_answer(prediction)
            gold_normalized = self.normalize_answer(gold_answer)
        else:
            pred_normalized = prediction.strip()
            gold_normalized = gold_answer.strip()

        correct = pred_normalized == gold_normalized

        return {
            "score": 1.0 if correct else 0.0,
            "correct": correct,
            "metadata": {
                "prediction_normalized": pred_normalized,
                "gold_normalized": gold_normalized,
                "method": "exact_match"
            }
        }


class F1ScoreReward(RewardFunction):
    """
    Token-level F1 Score reward function.

    Computes precision and recall at token level,
    then returns F1 score (harmonic mean).
    """

    def __init__(self, normalize: bool = True):
        """
        Args:
            normalize: Whether to normalize text before tokenization
        """
        self.normalize = normalize

    def compute(
        self,
        prediction: str,
        gold_answer: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Compute F1 score reward."""
        if self.normalize:
            pred_text = self.normalize_answer(prediction)
            gold_text = self.normalize_answer(gold_answer)
        else:
            pred_text = prediction.strip()
            gold_text = gold_answer.strip()

        # Tokenize
        pred_tokens = pred_text.split()
        gold_tokens = gold_text.split()

        # Handle empty cases
        if not pred_tokens and not gold_tokens:
            return {
                "score": 1.0,
                "correct": True,
                "metadata": {
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "method": "f1_score"
                }
            }

        if not pred_tokens or not gold_tokens:
            return {
                "score": 0.0,
                "correct": False,
                "metadata": {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "method": "f1_score"
                }
            }

        # Count tokens
        pred_counter = Counter(pred_tokens)
        gold_counter = Counter(gold_tokens)

        # Compute overlap
        common = pred_counter & gold_counter
        num_common = sum(common.values())

        # Compute precision and recall
        precision = num_common / len(pred_tokens) if pred_tokens else 0.0
        recall = num_common / len(gold_tokens) if gold_tokens else 0.0

        # Compute F1
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0

        return {
            "score": f1,
            "correct": f1 >= 0.5,  # Consider correct if F1 >= 0.5
            "metadata": {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "pred_tokens": len(pred_tokens),
                "gold_tokens": len(gold_tokens),
                "common_tokens": num_common,
                "method": "f1_score"
            }
        }


class LLMJudgeReward(RewardFunction):
    """
    LLM-as-Judge reward function.

    Uses a strong LLM (e.g., GPT-4, Claude) to semantically evaluate
    whether the prediction correctly answers the question.
    """

    def __init__(
        self,
        llm_backend: Any,
        judge_prompt_template: Optional[str] = None,
        max_tokens: int = 150,
        temperature: float = 0.0
    ):
        """
        Args:
            llm_backend: LLM backend for judging (should be strong model)
            judge_prompt_template: Custom prompt template for judging
            max_tokens: Max tokens for judge response
            temperature: Temperature for judge LLM (0.0 for deterministic)
        """
        self.llm = llm_backend
        self.judge_prompt_template = judge_prompt_template or self._default_prompt_template()
        self.max_tokens = max_tokens
        self.temperature = temperature

    def _default_prompt_template(self) -> str:
        """Default judge prompt template."""
        return """You are an expert judge evaluating answer quality for question-answering tasks.

Question: {question}

Gold Answer: {gold_answer}

Predicted Answer: {prediction}

Task: Determine if the predicted answer correctly answers the question, compared to the gold answer.

Consider:
1. Semantic equivalence (same meaning, different wording is OK)
2. Factual correctness (key facts must match)
3. Completeness (covers main points of gold answer)

Respond with ONLY ONE of these verdicts followed by a brief explanation (1-2 sentences):
- CORRECT: Prediction correctly answers the question
- PARTIAL: Prediction is partially correct but incomplete or imprecise
- INCORRECT: Prediction is wrong or unrelated

Format:
VERDICT: [CORRECT/PARTIAL/INCORRECT]
REASON: [Your 1-2 sentence explanation]"""

    def compute(
        self,
        prediction: str,
        gold_answer: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Compute LLM judge reward."""
        question = kwargs.get("question", "")

        # Format judge prompt
        prompt = self.judge_prompt_template.format(
            question=question,
            gold_answer=gold_answer,
            prediction=prediction
        )

        try:
            # Get judge response
            response = self.llm.generate(
                prompt,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature
            )

            # Parse verdict
            verdict, score = self._parse_verdict(response)

            return {
                "score": score,
                "correct": score >= 0.8,  # Consider correct if score >= 0.8
                "metadata": {
                    "verdict": verdict,
                    "judge_response": response,
                    "method": "llm_judge"
                }
            }

        except Exception as e:
            # Fallback to F1 if LLM judge fails
            print(f"Warning: LLM judge failed ({e}), falling back to F1 score")
            fallback = F1ScoreReward()
            return fallback.compute(prediction, gold_answer, **kwargs)

    def _parse_verdict(self, response: str) -> tuple[str, float]:
        """
        Parse LLM judge response to extract verdict and score.

        Returns:
            (verdict, score) where score is:
            - CORRECT: 1.0
            - PARTIAL: 0.5
            - INCORRECT: 0.0
        """
        response_upper = response.upper()

        # Look for verdict in response
        if "VERDICT:" in response_upper:
            verdict_line = [line for line in response.split('\n') if 'VERDICT:' in line.upper()]
            if verdict_line:
                verdict_text = verdict_line[0].split(':', 1)[1].strip()
            else:
                verdict_text = response_upper
        else:
            verdict_text = response_upper

        # Determine verdict and score
        if "CORRECT" in verdict_text and "INCORRECT" not in verdict_text:
            return "CORRECT", 1.0
        elif "PARTIAL" in verdict_text:
            return "PARTIAL", 0.5
        elif "INCORRECT" in verdict_text:
            return "INCORRECT", 0.0
        else:
            # Fallback: check if response contains positive indicators
            positive_words = ["yes", "correct", "right", "accurate", "valid"]
            negative_words = ["no", "wrong", "incorrect", "inaccurate", "invalid"]

            response_lower = response.lower()
            has_positive = any(word in response_lower for word in positive_words)
            has_negative = any(word in response_lower for word in negative_words)

            if has_positive and not has_negative:
                return "CORRECT", 1.0
            elif has_negative and not has_positive:
                return "INCORRECT", 0.0
            else:
                return "PARTIAL", 0.5


class HybridReward(RewardFunction):
    """
    Hybrid reward combining multiple reward functions.

    Uses EM/F1 for fast evaluation, with optional LLM judge
    for borderline cases.
    """

    def __init__(
        self,
        use_llm_judge_for_borderline: bool = True,
        llm_backend: Optional[Any] = None,
        f1_threshold: float = 0.3
    ):
        """
        Args:
            use_llm_judge_for_borderline: Use LLM judge for F1 scores in [threshold, 0.8]
            llm_backend: LLM backend for judging
            f1_threshold: F1 threshold below which answer is definitely wrong
        """
        self.use_llm_judge_for_borderline = use_llm_judge_for_borderline
        self.f1_threshold = f1_threshold

        self.em_reward = ExactMatchReward()
        self.f1_reward = F1ScoreReward()
        self.llm_judge = None

        if use_llm_judge_for_borderline and llm_backend:
            self.llm_judge = LLMJudgeReward(llm_backend)

    def compute(
        self,
        prediction: str,
        gold_answer: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Compute hybrid reward."""
        # Try exact match first (fastest)
        em_result = self.em_reward.compute(prediction, gold_answer)
        if em_result["correct"]:
            em_result["metadata"]["method"] = "hybrid_em"
            return em_result

        # Try F1 score
        f1_result = self.f1_reward.compute(prediction, gold_answer)
        f1_score = f1_result["score"]

        # Definitely wrong (low F1)
        if f1_score < self.f1_threshold:
            f1_result["metadata"]["method"] = "hybrid_f1_low"
            return f1_result

        # Definitely correct (high F1)
        if f1_score >= 0.8:
            f1_result["metadata"]["method"] = "hybrid_f1_high"
            return f1_result

        # Borderline case - use LLM judge if available
        if self.use_llm_judge_for_borderline and self.llm_judge:
            llm_result = self.llm_judge.compute(prediction, gold_answer, **kwargs)
            llm_result["metadata"]["f1_score"] = f1_score
            llm_result["metadata"]["method"] = "hybrid_llm_judge"
            return llm_result

        # No LLM judge - return F1 result
        f1_result["metadata"]["method"] = "hybrid_f1_borderline"
        return f1_result


# Factory function
def get_reward_function(
    reward_type: str = "f1",
    llm_backend: Optional[Any] = None,
    **kwargs
) -> RewardFunction:
    """
    Factory function to create reward function.

    Args:
        reward_type: Type ("em", "f1", "llm_judge", "hybrid")
        llm_backend: LLM backend for LLM judge
        **kwargs: Additional arguments for reward function

    Returns:
        Reward function instance
    """
    if reward_type == "em" or reward_type == "exact_match":
        return ExactMatchReward(**kwargs)
    elif reward_type == "f1" or reward_type == "f1_score":
        return F1ScoreReward(**kwargs)
    elif reward_type == "llm_judge":
        if llm_backend is None:
            raise ValueError("llm_backend required for llm_judge reward")
        return LLMJudgeReward(llm_backend, **kwargs)
    elif reward_type == "hybrid":
        return HybridReward(llm_backend=llm_backend, **kwargs)
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")


# Example usage
if __name__ == "__main__":
    # Test Exact Match
    em = ExactMatchReward()
    result = em.compute("Paris", "paris")
    print(f"EM Test: {result}")

    # Test F1 Score
    f1 = F1ScoreReward()
    result = f1.compute("The capital is Paris", "Paris, France")
    print(f"F1 Test: {result}")

    # Test Hybrid (without LLM judge)
    hybrid = HybridReward(use_llm_judge_for_borderline=False)
    result = hybrid.compute("Paris is the capital", "Paris")
    print(f"Hybrid Test: {result}")
