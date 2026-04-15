# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module defining custom logger.
"""

import logging
import os
import warnings
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Union

import llm_document_analysis
from llm_document_analysis import config
from llm_document_analysis.utils.enum import enum_from_list

LogLevels = enum_from_list(logging._nameToLevel.keys(), "LogLevels")


@contextmanager
def disable_tqdm():
    """
    Disable TQDM forcefully.
    """
    import tqdm

    original_tqdm = tqdm.tqdm

    class DisabledTqdm(original_tqdm):
        def __init__(self, *args, **kwargs):
            if "disable" in kwargs:
                del kwargs["disable"]
            super().__init__(*args, **kwargs, disable=True)

    # Save the original tqdm class
    import tqdm.auto

    tqdm.tqdm = DisabledTqdm
    tqdm.auto.tqdm = DisabledTqdm
    try:
        yield
    finally:
        tqdm.tqdm = original_tqdm
        tqdm.auto.tqdm = original_tqdm


class ServerEndpointFilter(logging.Filter):
    """
    Filter for server logs.
    Disables logging for a specific endpoint.
    """

    def __init__(self, endpoint: str):
        """
        Initializes filter.

        Parameters
        ----------
        endpoint : str
            Endpoint path
        """
        self.endpoint = endpoint

    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage().find(self.endpoint) == -1


class _Logger(config.Configurable, logging.Logger):
    """
    Logger with custom format and colors.
    """

    FORMAT = (
        "[%(asctime)-15s {package} %(filename)s:%(lineno)s] [%(levelname)s] "
        "%(message)s"
    )

    def __init__(self):
        super().__init__(llm_document_analysis.__name__, "NOTSET")
        import coloredlogs

        coloredlogs.install(
            logger=self,
            level="NOTSET",
            fmt=_Logger.FORMAT.format(package=llm_document_analysis.__name__),
        )

    @classmethod
    def config_name(cls) -> str:
        return "logger"

    @classmethod
    def _config_params(cls) -> Iterable[str]:
        return [
            config.Parameter(
                name="verbosity",
                help="Set logger verbosity",
                arg_type=LogLevels,
                default=LogLevels.INFO,
                converter=config.EnumValueConverter,
            )
        ]

    def lazy_log(
        self,
        level: Union[int, str],
        func: Callable[[Any], str],
        *args,
        **kwargs,
    ) -> None:
        """
        Logs result of the function,
        but calls it only after log level verification.

        Parameters
        ----------
        level : Union[int, str]
            Log level represented as either int or string
        func : Callable[[Any], str]
            Function returning string
        *args
            Arguments for func
        **kwargs
            Parameters for func
        """
        if isinstance(level, str):
            level = logging._nameToLevel[level]
        if self.level > level:
            return
        self._log(level, func(*args, **kwargs))

    def setLevel(self, level: str | int):
        """
        Set the logging level of this logger.

        Parameters
        ----------
        level : str | int
            Logging level
        """
        super().setLevel(level)
        logging.basicConfig(level=level, force=True)
        from transformers.utils import logging as transformers_logging

        if self.should_disable_third_party_logging():
            # Transformers
            transformers_logging.disable_progress_bar()
            transformers_logging.set_verbosity(logging.CRITICAL)
            warnings.filterwarnings(
                action="ignore",
                category=FutureWarning,
                module="transformers.tokenization_utils_base",
            )

            # PDF parsing
            warnings.filterwarnings(
                action="ignore",
                category=UserWarning,
                module="torch.utils.checkpoint",
            )
            warnings.filterwarnings(
                action="ignore",
                category=UserWarning,
                module="torch.functional",
            )
            warnings.filterwarnings(
                action="ignore",
                category=UserWarning,
                module="torch.nn.modules.conv",
            )
            warnings.filterwarnings(
                action="ignore",
                category=FutureWarning,
                module="timm.models.layers",
            )

            # vLLM
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
            os.environ["VLLM_LOGGING_LEVEL"] = "CRITICAL"
        else:
            # Transformers
            transformers_logging.enable_progress_bar()
            transformers_logging.set_verbosity(logging.WARN)
            warnings.filterwarnings(
                action="default",
                category=FutureWarning,
                module="transformers.tokenization_utils_base",
            )

            # vLLM
            os.unsetenv("VLLM_LOGGING_LEVEL")

    def should_disable_third_party_logging(self) -> bool:
        """
        Indicates when third party logging should be disabled
        depending on the current logging level.

        Returns
        -------
        bool
            True if logging should be disabled. Otherwise, false
        """
        return self.getEffectiveLevel() > logging.DEBUG

    def get_level_name(self) -> str:
        """
        Returns the name of the verbosity level used by the logger.

        Returns
        -------
        str
            Name of the logger effective level
        """
        level = self.getEffectiveLevel()
        return logging.getLevelName(level)


Logger = _Logger()
