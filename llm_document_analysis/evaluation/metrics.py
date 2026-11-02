# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module listing available metrics for evaluation.
"""

from enum import Enum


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


GRADES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


grading_prompt = """---Role---

You are a helpful assistant responsible for grading an answer to a question against the expected response.

---Goal---
Check whether the verifiable facts and figures stated in the expected response appear in the answer and are correct.
The answer can be more verbose and provide additional details not included in the expected response.

Grade the answer as one of:
- correct: it states all facts of the expected response and contradicts none of them.
- partial: it states some facts of the expected response, misses others and contradicts none of them.
- incorrect: it contradicts any fact of the expected response, states none of them or does not answer.

Format your response as a JSON object with the following structure:
{{
"reasoning": "<a short explanation of the grade>",
"grade": "<correct, partial or incorrect>"
}}

---Question---
{question}

---Expected response---
{expected_response}

---Answer---
{answer}

Grade the answer as correct, partial or incorrect.

Output:
"""  # noqa: E501
