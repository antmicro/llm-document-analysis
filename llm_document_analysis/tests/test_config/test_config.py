# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with automated tests of passing arguments via CLI and from a TOML file
to subcommands.
"""

import os
import re
import secrets
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import toml

from llm_document_analysis.config import Config


def get_ip() -> str:
    """Fixture providing an IP address of the local computer."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(0)
    try:
        # The IP address does not have to be reachable.
        s.connect(("10.254.254.254", 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


@pytest.fixture(scope="function")
def default_values() -> dict[str, str | Path]:
    """Fixture to provide default configuration values for tests."""
    return {
        "subcommand": "server",
        "logger_verbosity": "INFO",
        "model_path": "Mistral-7B-Instruct-v0.2",
        "model_name": "mistral",
        "host": "0.0.0.0",
        "port": "7777",
        "https": "False",
        "server_resources": "server_resources",
    }


@pytest.fixture
def toml_configuration_file(tmp_path):
    """Fixture providing a TOML configuration file with default values."""
    filepath = tmp_path / "here.toml"
    content = Config.from_recommended().generate_toml()
    filepath.write_text(content)
    assert os.path.exists(
        filepath
    ), f"A configuration file `{filepath}` has not been created."

    yield filepath

    os.remove(filepath)
    assert not os.path.exists(
        filepath
    ), f"The configuration file `{filepath}` has not been removed."


def verify_if_subprocess_output_matches_expected_values(
    command: list[str],
    expected_values: dict[str, str | Path],
    default_values: dict[str, str | Path],
):
    """
    Verify if subprocess output matches the expected values.

    Parameters
    ----------
    command : list[str]
        Command to be executed in a subprocess.
    expected_values : dict[str, str | Path]
        Expected values.
    default_values : dict[str, str | Path]
        The default values used if expected do not exist.
    """
    os.environ["JWT_SECRET"] = secrets.token_hex(32)

    if expected_values["logger_verbosity"]:
        assert expected_values["logger_verbosity"].lower() in (
            "debug",
            "info",
        ), (
            "The minimum verbosity level is INFO to print "
            "configuration in a process."
        )

    subcommand = command[3]
    expected_outputs = []

    if subcommand == "server":
        expected_outputs.append(
            f"host: {expected_values.get('host', default_values['host'])}"
        )
        expected_outputs.append(
            f"port: {expected_values.get('port', default_values['port'])}"
        )
        expected_outputs.append(
            f"https: {expected_values.get('https', default_values['https'])}"
        )

    verbosity = expected_values.get(
        "logger_verbosity", default_values["logger_verbosity"]
    )
    expected_outputs.append(f"verbosity: {verbosity}")

    process = subprocess.Popen(
        command,
        universal_newlines=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout_output, stderr_output = process.communicate()

    sys.stdout.write(stdout_output)
    sys.stderr.write(stderr_output)

    stdout_output = stdout_output.replace("'", "").replace("│", "")
    stderr_output = stderr_output.replace("'", "").replace("│", "")
    cleaned_stdout = re.sub(r"\s+", " ", stdout_output).strip()
    cleaned_stderr = re.sub(r"\s+", " ", stderr_output).strip()

    for expected_output in expected_outputs:
        assert (
            str(expected_output) in cleaned_stdout
            or str(expected_output) in cleaned_stderr
        ), (
            f"Expected output '{expected_output}' "
            f"not found in stdout: {cleaned_stdout or cleaned_stderr}"
        )


def set_options_in_toml(file_path: str, entries: dict[str, Any]):
    """
    Updates or sets a key-value pair if non-existent in a TOML
    configuration file.

    Parameters
    ----------
    file_path : str
        Path to a TOML configuration file.
    entries : dict[str, Any]
        Entries, which should be either updated (if present)
        or set (if not present) in the TOML configuration file.
    """
    config = toml.load(file_path)

    for key, value in entries.items():
        if value:
            keys = key.split(".")
            d = config
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = value

    with open(file_path, "w") as f:
        toml.dump(config, f)


@pytest.mark.xdist_group(name="server")
@pytest.mark.parametrize(
    "subcommand,logger_verbosity,model_path,model_name,host,port,https,server_resources",
    [
        (
            "server",
            "INFO",
            "/dev/null",
            "debug",
            get_ip(),
            "",
            False,
            "",
        ),
        (
            "server",
            "DEBUG",
            "/dev/null",
            "debug",
            get_ip(),
            8881,
            False,
            "",
        ),
        (
            "server",
            "DEBUG",
            "/dev/null",
            "debug",
            get_ip(),
            "",
            False,
            "server",
        ),
        (
            "server",
            "DEBUG",
            "Mistral-7B-Instruct-v0.2",
            "mistral",
            get_ip(),
            123,
            True,
            "server_resources",
        ),
        (
            "server",
            "DEBUG",
            "Mistral-7B-Instruct-v0.2",
            "mistral",
            "",
            "",
            False,
            "",
        ),
        (
            "server",
            "",
            "Mistral-7B-Instruct-v0.2",
            "mistral",
            "",
            "",
            False,
            "",
        ),
    ],
)
def test_passing_options_via_toml_file(
    subcommand: str,
    logger_verbosity: str | None,
    model_path: Path | None,
    model_name: str | None,
    host: str | None,
    port: int | None,
    https: bool | None,
    server_resources: Path | None,
    toml_configuration_file,
    default_values,
):
    """
    Test if passing options from a TOML configuration file are properly
    passed to the application.
    """
    set_options_in_toml(
        file_path=toml_configuration_file,
        entries={
            "logger.verbosity": logger_verbosity,
            "llm.vllm.mistral.model_path": model_path,
            "website.host": host,
            "website.port": port,
            "website.https": https,
            "website.server_resources": server_resources,
        },
    )

    verify_if_subprocess_output_matches_expected_values(
        command=[
            "python3",
            "-m",
            "llm_document_analysis",
            subcommand,
            "--llm-model-name" if model_name else "",
            model_name,
            "--config",
            str(toml_configuration_file),
        ],
        default_values=default_values,
        expected_values={
            "logger_verbosity": logger_verbosity,
            "model_path": model_path,
            "host": host,
            "port": port,
            "https": https,
            "server_resources": f"{server_resources})",
        },
    )
