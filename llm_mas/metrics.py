from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punctuation(value: str) -> str:
        punctuation = set(string.punctuation)
        return "".join(character for character in value if character not in punctuation)

    return white_space_fix(remove_articles(remove_punctuation(text.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    special_answers = {"yes", "no", "noanswer"}
    if (
        normalized_prediction in special_answers
        or normalized_ground_truth in special_answers
    ) and normalized_prediction != normalized_ground_truth:
        return 0.0, 0.0, 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1, precision, recall


def answer_metrics(prediction: str, ground_truth: str) -> dict[str, float]:
    f1, precision, recall = f1_score(prediction, ground_truth)
    return {
        "em": exact_match_score(prediction, ground_truth),
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def selected_title_recall(selected_titles: list[str], supporting_facts: list[list]) -> float:
    gold_titles = {str(fact[0]) for fact in supporting_facts}
    if not gold_titles:
        return 1.0
    selected = set(selected_titles)
    return len(selected & gold_titles) / len(gold_titles)

