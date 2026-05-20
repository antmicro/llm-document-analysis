# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module listing available metrics for evaluation.
"""

from enum import Enum

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)


class DeepevalMetric(str, Enum):
    """
    Available deepeval metrics.
    """

    answer_relevancy = ("answer-relevancy",)
    faithfulness = ("faithfulness",)
    contextual_precision = ("contextual-precision",)
    contextual_recall = ("contextual-recall",)
    contextual_relevancy = ("contextual-relevancy",)


DEEPEVAL_METRICS = {
    DeepevalMetric.answer_relevancy: AnswerRelevancyMetric,
    DeepevalMetric.faithfulness: FaithfulnessMetric,
    DeepevalMetric.contextual_precision: ContextualPrecisionMetric,
    DeepevalMetric.contextual_recall: ContextualRecallMetric,
    DeepevalMetric.contextual_relevancy: ContextualRelevancyMetric,
}


class ComparisonMetric(str, Enum):
    """
    Available comparison metrics.
    """

    comprehensiveness = ("comprehensiveness",)
    diversity = ("diversity",)
    directness = ("directness",)
    empowerment = ("empowerment",)
    correctness = ("correctness",)


COMPARISON_METRICS = {
    ComparisonMetric.comprehensiveness: "How much detail does the answer provide to cover all the aspects and details of the question?",  # noqa: E501
    ComparisonMetric.diversity: "How varied and rich is the answer in providing different perspectives and insights on the question?",  # noqa: E501
    ComparisonMetric.directness: "How specifically and clearly does the answer address the question?",  # noqa: E501
    ComparisonMetric.empowerment: "How well does the answer help the reader understand and make informed judgements about the topic without being misled or making fallacious assumptions?",  # noqa: E501
    ComparisonMetric.correctness: " ".join(
        [
            "How well does this answer match expected response?",
            "The answer can be more verbose and provide additional details not included in expected response.",  # noqa: E501
            "Your job is to check if verifiable facts and figures stated in the answer are correct.",  # noqa: E501
        ]
    ),
}


comparison_prompt = """---Role---

You are a helpful assistant responsible for grading two answers to a question that are provided by two different models.

---Goal---
Given a question and two answers (Answer 1 and Answer 2), assess which answer is better according to the following measure:

{metric}

Your assessment should include two parts:
- Winner: either 1 (if Answer 1 is better) and 2 (if Answer 2 is better) or 0 if they are fundamentally similar and the differences are immaterial.
- Reasoning: a short explanation of why you chose the winner with respect to the measure described above.

Format your response as a JSON object with the following structure:
{{
"winner": <1, 2, or 0>,
"reasoning": "Answer 1 is better because <your reasoning>."
}}

---Question---
{question}

---Expected response---
{expected_response}

---Answer 1---
{answer1}

---Answer 2---
{answer2}

Assess which answer is better according to the following measure:
{metric}

Output:
"""  # noqa: E501
