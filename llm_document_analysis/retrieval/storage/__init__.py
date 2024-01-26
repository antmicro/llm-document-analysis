# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing classes for document storage.
"""

from .base import Storage
from .sqlite import SqliteStorage

__all__ = [
    "Storage",
    "SqliteStorage",
]
