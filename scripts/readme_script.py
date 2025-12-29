# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Script for testing code snippets in README.md.
"""

import subprocess

import psutil
from tuttest import get_snippets

from llm_document_analysis.utils.logger import Logger

# Extract all code snippets from README.md
Logger.info("[tuttest] Testing code snippets from README.md...")
snippets = get_snippets("README.md")

for key, snippet in snippets.items():
    if snippet.lang != "bash":
        continue

    # Change model path
    if "Mistral" in snippet.text:
        snippet.text = snippet.text.replace("Mistral", "./Mistral")

    if "\n" in snippet.text:
        snippet.text = snippet.text.split("\n")

    # Execute the command
    Logger.info(f"[tuttest] Running {snippet.text}")

    with subprocess.Popen(
        snippet.text,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=True,
    ) as process:
        if "chat" in snippet.text:
            # Read stdout and send end-of-file
            stdout, _ = process.communicate()

            # Last line is empty, so read the line before it
            if ">>>" not in stdout.decode().split("\n")[-2]:
                process.returncode = 1
        elif "server" in snippet.text:
            for line in process.stdout:
                print(str(line, "utf-8"), end="")
                # Check if server was initialized and exit
                if "Uvicorn running" in str(line):
                    Logger.info(
                        "[tuttest] Server started successfully, closing it...\n"  # noqa: E501
                    )
                    for child in psutil.Process(process.pid).children(
                        recursive=True
                    ):
                        try:
                            child.terminate()
                            child.wait()
                        except psutil.NoSuchProcess:
                            continue
                    process.terminate()

        # Check exit status
        process.wait()
        code = process.returncode
        Logger.info(f"[tuttest] Process exited with return code {str(code)}\n")
        if code != 0:
            raise RuntimeError(f"{snippet.text} did not finish successfully")
