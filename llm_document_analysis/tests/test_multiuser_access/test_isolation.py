# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing parametrized tests verifying isolation of user contexts.
"""
import uuid

import pytest

from llm_document_analysis.tests.test_multiuser_access.scenario import (
    Action,
    ActionType,
    Scenario,
)
from llm_document_analysis.tests.test_multiuser_access.wrappers import (
    adjust_timeout,
    message_capturing_wrapper,
    run_processes,
)


@pytest.fixture
def isolated_scenarios(ip, port, random_session_duration):
    """
    Prepares a list of scenarios, each with unique ID, for isolation tests.
    """
    max_users = 20
    scenarios = []
    uuids = [str(uuid.uuid4()) for _ in range(max_users)]

    for _, special_keyword in zip(range(max_users), uuids):
        actions = [
            Action(ActionType.ADD_DOCUMENT),
            Action(ActionType.LOAD_DOCUMENT),
            Action(
                ActionType.SEND_PROMPT,
                probability=1,
                suggested_prompt=f"Tell me more about `{special_keyword}`.",
            ),
            Action(ActionType.UNLOAD_DOCUMENT),
            Action(ActionType.REMOVE_DOCUMENT),
        ]

        scenarios.append(
            Scenario(
                actions=actions,
                randomize_questions_order=False,
                server_ip=ip,
                server_port=port,
                timeout=random_session_duration,
            )
        )

    return scenarios, uuids


@pytest.mark.stress_test
@pytest.mark.xdist_group(name="multiuser")
@pytest.mark.parametrize("user_count", [3])
def test_user_isolation_during_parallel_usage(
    user_count: int, run_server, isolated_scenarios
):
    """
    Tests if a context of one user's context does not leak to other
    users' contexts.

    Testing is performed by checking presence of unique keywords
    in answers to the questions. Other sessions are running in
    parallel so they may cause context leaking.
    """
    scenarios, uuids = isolated_scenarios
    scenarios = scenarios[:user_count]
    scenarios = adjust_timeout(scenarios)

    all_responses = run_processes(
        scenarios=scenarios, wrapper=message_capturing_wrapper
    )

    for special_keyword in uuids:
        occurrences = 0
        for response in all_responses:
            if "message" not in response:
                continue
            if special_keyword in response["message"]:
                occurrences += 1

            assert occurrences == 1, (
                f"Special keyword `{special_keyword}`"
                " cannot occur in more than one message "
                "as this indicates context leaking."
            )
