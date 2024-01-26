# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module contains parametrized scenario of a disconnect, in form of parallel
pytest test.
"""
import json

import pytest

from llm_document_analysis.tests.test_multiuser_access.wrappers import (
    adjust_timeout,
    message_capturing_wrapper,
    run_processes,
)


@pytest.mark.stress_test
@pytest.mark.xdist_group(name="multiuser")
@pytest.mark.parametrize("user_count", [3, 5, 8, 12])
def test_no_disconnects_occur(user_count: int, run_server, scenario_list):
    """
    Tests if any user experiences disconnection.

    Prematurely ended sessions generate "Session is not active" message.
    This test checks if any user received such a message.
    """
    scenarios = scenario_list[:user_count]
    scenarios = adjust_timeout(scenarios)
    assert len(scenarios) == user_count

    responses = run_processes(
        scenarios=scenarios,
        wrapper=message_capturing_wrapper,
    )

    for response in responses:
        json_response = json.dumps(response)
        assert (
            "Session is not active" not in json_response
        ), "One client disconnected prematurely."
