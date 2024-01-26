# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with class for retrieving and caching system state.
"""

import time
from logging import Logger

import psutil
import pynvml

from llm_document_analysis.website.message_types import (
    DeviceInfo,
    SystemItem,
    SystemMessageType,
)

try:
    pynvml.nvmlInit()
    GPU_count = pynvml.nvmlDeviceGetCount()
except pynvml.nvml.NVMLError:
    pynvml = None
    GPU_count = 0


class SystemState:
    """
    Class for computing system state.
    """

    def __init__(self, ttl: float):
        """
        Creates instance of SystemState.

        Parameters
        ----------
        ttl : float
            Cache time-to-live
        """
        self.ttl = ttl
        self.cache = None
        self.cache_time = None

    def get_system_info(self, logger: Logger) -> SystemItem:
        """
        Returns the information about the system.

        If the cached information is not expired, it is used, and the usage is
        logged. Otherwise, system state is recomputed.

        Parameters
        ----------
        logger : Logger
            Object creating logs

        Returns
        -------
        SystemItem
            System information
        """
        if self._cache_expired():
            data = SystemState.compute()
            self.cache = data
            self.cache_time = time.time()
        else:
            logger.debug("Using cache for system state request")
            data = self.cache

        return data

    def compute() -> SystemItem:
        """
        Computes system state information (CPU and GPU usage).

        Returns
        -------
        SystemItem
            System information
        """
        data = []

        util = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent
        used = round(psutil.virtual_memory().used / (1024.0**3), 2)
        total = round(psutil.virtual_memory().total / (1024.0**3), 2)

        cpu = DeviceInfo(util, ram, used, total)
        data.append(cpu)

        msg = f"CPU: {util}% | RAM: {ram}% ({used} / {total} GB)"

        if pynvml:
            for i in range(GPU_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                gpu = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu

                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram = round(memory.used / memory.total * 100, 2)
                used = round(memory.used / (1024.0**3), 2)
                total = round(memory.total / (1024.0**3), 2)

                data.append(DeviceInfo(gpu, vram, used, total))
                msg += f" | GPU{i} util: {gpu}% | GPU{i} VRAM: {vram}% ({used} / {total} GB)"  # noqa: E501

        return SystemItem(type=SystemMessageType.INFO, message=msg, data=data)

    def _cache_expired(self):
        return not self.cache or time.time() - self.cache_time > self.ttl
