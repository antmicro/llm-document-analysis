# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module listing metrics available in deepval.
"""

from enum import Enum

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)


class Metric(str, Enum):
    """
    Available deepeval metrics.
    """

    answer_relevancy = ("answer-relevancy",)
    faithfulness = ("faithfulness",)
    contextual_precision = ("contextual-precision",)
    contextual_recall = ("contextual-recall",)
    contextual_relevancy = ("contextual-relevancy",)


METRICS = {
    Metric.answer_relevancy: AnswerRelevancyMetric,
    Metric.faithfulness: FaithfulnessMetric,
    Metric.contextual_precision: ContextualPrecisionMetric,
    Metric.contextual_recall: ContextualRecallMetric,
    Metric.contextual_relevancy: ContextualRelevancyMetric,
}
