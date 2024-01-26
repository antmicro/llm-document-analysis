# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module with responsivness parametrized tests."""

import logging
import multiprocessing
from pprint import pformat

import pytest

from llm_document_analysis.tests.test_multiuser_access.scenario import (
    Action,
    ActionType,
    Scenario,
)
from llm_document_analysis.tests.test_multiuser_access.wrappers import (
    adjust_timeout,
    message_capturing_wrapper,
    to_list,
)


def spawn_scenario_listing_documents(
    ip: str, port: int, duration: int
) -> Scenario:
    """
    Provide an instance of `Scenario` only listing documents.

    Parameters
    ----------
    ip : str
        IP address of a server.
    port : int
        Port of a server.
    duration : int
        Time, after which Scenario will become inactive.

    Returns
    -------
    Scenario
        Scenario requesting document listing.
    """
    duration = 30  # seconds
    list_document_once_every = 10  # seconds
    delay_between_listing = int(duration / list_document_once_every)
    actions = [
        Action(
            ActionType.LIST_DOCUMENTS,
            delay_before_next_action=list_document_once_every,
        )
        for _ in range(int(delay_between_listing))
    ]
    return Scenario(
        actions=actions, server_ip=ip, server_port=port, timeout=duration
    )


@pytest.mark.stress_test
@pytest.mark.parametrize("user_count", [3, 5, 8, 10])
@pytest.mark.sequential
@pytest.mark.xdist_group(name="multiuser")
def test_server_responsivness(user_count: int, scenario_list, ip, port):
    """
    Tests if a server is responsive and accepts more
    connections during parallel use.

    Checks if a new user is able to connect to the
    server, and if the number of responses and their
    content does not contain an error.
    """
    processes = []
    queue: multiprocessing.Queue = multiprocessing.Queue()

    scenarios = scenario_list[:user_count]
    scenarios = adjust_timeout(scenarios)
    assert len(scenarios) == user_count

    for scenario in scenarios:
        processes.append(
            multiprocessing.Process(
                target=message_capturing_wrapper,
                args=(
                    scenario.run,
                    queue,
                ),
            )
        )

    for process in processes:
        process.start()

    try:
        spawn_scenario_listing_documents(ip=ip, port=port, duration=60)
    except TimeoutError as error:
        assert False, f"A scenario cannot exceed its max duration: {error}"
    except ConnectionError as error:
        assert False, f"Server does not accept new connections: {error}"

    for process in processes:
        process.join()

    assert not queue.empty(), "No responses are available."

    output = to_list(queue)
    assert len(output) == user_count

    logging.debug(pformat(output))

    for user_output in output:
        for response in user_output:
            assert (
                "" != response
            ), "JSON response cannot be empty. Silent error detected."
