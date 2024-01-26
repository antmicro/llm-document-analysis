# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for process wrapping functions and inter-test function that cannot
be located in conftest.py because they are not `pytest` fixtures.
"""

import multiprocessing
import time
from typing import Callable

from llm_document_analysis.tests.test_multiuser_access.scenario import Scenario


def message_capturing_wrapper(
    function: Callable, output_storage: multiprocessing.Queue
) -> multiprocessing.Queue:
    """
    Captures output of a parallel-running function and stores it a queue.
    """
    output = function()
    output_storage.put(output)
    return output_storage


def time_measuring_wrapper(
    function: Callable, output_storage: multiprocessing.Queue
) -> multiprocessing.Queue:
    """Measures an execution time of the given function in seconds."""
    start_time = time.time()
    function()
    spent_time = time.time() - start_time
    output_storage.put(spent_time)
    return output_storage


def to_list(queue: multiprocessing.Queue) -> list:
    """Utility function converting Queue to list."""
    output = []
    while not queue.empty():
        output.append(queue.get())
    return output


def adjust_timeout(scenarios: list[Scenario]) -> list[Scenario]:
    """
    Adjust the timeout of scenarios according to their number.
    """
    size = len(scenarios)
    base_time = 30  # in seconds
    timeout = size * base_time

    for scenario in scenarios:
        scenario.timeout = timeout

    return scenarios


def run_processes(
    scenarios: list[Scenario], wrapper: Callable = message_capturing_wrapper
) -> list:
    """
    Run each scenario in a separate processes.

    Parameters
    ----------
    scenarios : list[Scenario]
        Scenarios to run.
    wrapper : callable, optional
        Callable used to wrap around `Scenario.run()` to gather results,
        by default message_capturing_wrapper.

    Returns
    -------
    list
        Output based on chosen wrapper. For `time_measuring_wrapper`,
        list of measurements in seconds. For `message_capturing_wrapper`,
        list of received messages.

    """
    user_count = len(scenarios)
    wrapper_output: multiprocessing.Queue = multiprocessing.Queue(user_count)
    processes = []
    for scenario in scenarios:
        processes.append(
            multiprocessing.Process(
                target=wrapper,
                args=(
                    scenario.run,
                    wrapper_output,
                ),
            )
        )

    for process in processes:
        process.start()

    for process in processes:
        process.join()

    assert not wrapper_output.empty(), "No responses available."
    return to_list(wrapper_output)
