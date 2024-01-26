# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing tests verifying if average response time of a server
is similar among different users.
"""
import logging

import pytest

from llm_document_analysis.tests.test_multiuser_access.scenario import (
    Action,
    ActionType,
)
from llm_document_analysis.tests.test_multiuser_access.wrappers import (
    adjust_timeout,
    run_processes,
    time_measuring_wrapper,
)


def count_send_prompt_actions(actions: list[Action]) -> int:
    """Count actions of `ActionType` equal to `SEND_PROMPT`."""
    occurrences = 0
    for action in actions:
        if action.type == ActionType.SEND_PROMPT:
            occurrences += 1
    return occurrences


@pytest.mark.stress_test
@pytest.mark.xdist_group(name="multiuser")
@pytest.mark.parametrize(
    "user_count, max_tolerance",
    [(3, 0.30), (5, 0.45), (7, 0.45), (10, 0.45), (15, 0.45)],
)
def test_average_response_time_similarity(
    user_count: int, max_tolerance: float, run_server, scenario_list
):
    """
    Tests if average responses time of different clients are
    approximately similar.

    Parameters
    ----------
    max_tolerance : float
        Max tolerance of relative difference between the longest
        and the shortest average response time. Calculated according to
        the formula: (longest-shortest) / longest. One average per user.
        Takes values in the range [0, 1]. The larger value, the higher
        tolerance.
    """
    scenarios = scenario_list[:user_count]
    scenarios = adjust_timeout(scenarios)
    assert len(scenarios) == user_count

    results = run_processes(
        scenarios=scenarios,
        wrapper=time_measuring_wrapper,
    )

    max_time = max(results)
    min_time = min(results)
    relative_difference = (max_time - min_time) / max_time
    prompts_per_scenario = count_send_prompt_actions(scenarios[0].actions)

    logging.info(
        """
        Max avg response time: %.3f s
        Min avg response time: %.3f s
        Relative difference: %.3f
        Tolerance: %.3f
        """,
        max_time / prompts_per_scenario,
        min_time / prompts_per_scenario,
        relative_difference,
        max_tolerance,
    )

    assert (
        relative_difference <= max_tolerance
    ), "Relative time difference exceeds a supplied tolerance."
