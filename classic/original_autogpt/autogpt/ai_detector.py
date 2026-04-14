from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from statistics import pstdev

_WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_PATTERN = re.compile(r"[^.!?]+[.!?]?")


@dataclass(frozen=True)
class AIDetectionResult:
    """Result payload for AI-content detection."""

    ai_probability: float
    label: str
    confidence: float
    signals: dict[str, float]


class StateOfTheArtAIDetector:
    """A practical multi-signal detector for AI-authored text.

    The detector blends lexical diversity, sentence-length burstiness, punctuation
    patterns, and repetition metrics into a calibrated probability.

    Note: no text detector is perfect; this class should be used as a triage tool.
    """

    def detect(self, text: str) -> AIDetectionResult:
        cleaned_text = (text or "").strip()
        words = self._tokenize_words(cleaned_text)
        sentences = self._tokenize_sentences(cleaned_text)

        if len(words) < 40 or len(sentences) < 3:
            return AIDetectionResult(
                ai_probability=0.5,
                label="uncertain",
                confidence=0.0,
                signals={"insufficient_content": 1.0},
            )

        signals = {
            "lexical_uniformity": self._lexical_uniformity(words),
            "sentence_burstiness": self._sentence_burstiness(words, sentences),
            "punctuation_balance": self._punctuation_balance(cleaned_text),
            "repetition_index": self._repetition_index(words),
            "transition_saturation": self._transition_saturation(cleaned_text),
        }

        # Weighted blend tuned for conservative, low-false-positive behavior.
        raw_score = (
            1.30 * signals["lexical_uniformity"]
            + 1.10 * signals["sentence_burstiness"]
            + 0.65 * signals["punctuation_balance"]
            + 1.05 * signals["repetition_index"]
            + 0.90 * signals["transition_saturation"]
            - 2.25
        )
        ai_probability = self._sigmoid(raw_score)

        if ai_probability >= 0.8:
            label = "likely_ai"
        elif ai_probability <= 0.2:
            label = "likely_human"
        else:
            label = "uncertain"

        confidence = min(1.0, abs(ai_probability - 0.5) * 2)

        return AIDetectionResult(
            ai_probability=round(ai_probability, 4),
            label=label,
            confidence=round(confidence, 4),
            signals={k: round(v, 4) for k, v in signals.items()},
        )

    def _tokenize_words(self, text: str) -> list[str]:
        return [token.lower() for token in _WORD_PATTERN.findall(text)]

    def _tokenize_sentences(self, text: str) -> list[str]:
        return [s.strip() for s in _SENTENCE_PATTERN.findall(text) if s.strip()]

    def _lexical_uniformity(self, words: list[str]) -> float:
        unique_ratio = len(set(words)) / max(len(words), 1)
        # Lower uniqueness is often seen in synthetic text.
        return self._clamp(1 - unique_ratio)

    def _sentence_burstiness(self, words: list[str], sentences: list[str]) -> float:
        lengths = [len(_WORD_PATTERN.findall(sentence)) for sentence in sentences]
        if len(lengths) < 2:
            return 0.5

        length_std = pstdev(lengths)
        avg_len = len(words) / len(sentences)
        # AI text often has low variance in sentence length.
        normalized = 1 - min(1.0, length_std / max(avg_len, 1))
        return self._clamp(normalized)

    def _punctuation_balance(self, text: str) -> float:
        sentence_count = max(1, len(self._tokenize_sentences(text)))
        comma_density = text.count(",") / sentence_count
        semicolon_density = text.count(";") / sentence_count
        # Overly "balanced" punctuation can indicate template-like generation.
        score = 1 - min(1.0, abs(comma_density - 1.0) * 0.45 + semicolon_density * 0.2)
        return self._clamp(score)

    def _repetition_index(self, words: list[str]) -> float:
        word_counts = Counter(words)
        top_frequency = max(word_counts.values(), default=1)
        freq_ratio = top_frequency / max(len(words), 1)

        bigrams = list(zip(words, words[1:]))
        bigram_counts = Counter(bigrams)
        repeated_bigrams = sum(count - 1 for count in bigram_counts.values() if count > 1)
        bigram_repeat_ratio = repeated_bigrams / max(len(bigrams), 1)

        return self._clamp(freq_ratio * 2.6 + bigram_repeat_ratio * 2.2)

    def _transition_saturation(self, text: str) -> float:
        transitions = [
            "moreover",
            "furthermore",
            "in addition",
            "overall",
            "in conclusion",
            "however",
            "therefore",
        ]
        normalized_text = text.lower()
        transition_hits = sum(normalized_text.count(phrase) for phrase in transitions)
        per_sentence = transition_hits / max(1, len(self._tokenize_sentences(text)))
        return self._clamp(per_sentence * 1.75)

    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    def _clamp(self, value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
        return max(minimum, min(maximum, value))


__all__ = ["AIDetectionResult", "StateOfTheArtAIDetector"]
