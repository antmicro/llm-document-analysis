# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing Jinja2 based prompt formatter.
"""

from typing import Dict, Iterable, List, Optional, Tuple, Union

from llm_document_analysis.chat.history import HistoryEntry


class PromptFormatter:
    """
    Jinja2-based prompt formatter.
    """

    def __init__(self, template: str, tokens: Dict[str, str]):
        """
        Creates PromptFormatter.

        Parameters
        ----------
        template : str
            Jinja2 template for the prompt
        tokens : Dict[str, str]
            Dictionaty mapping name to the value of tokens
        """
        from jinja2 import Template

        self.template = Template(template)
        self.tokens = tokens

    def parse_history(
        self, history: Iterable[HistoryEntry]
    ) -> Tuple[List[str], Optional[List[str]]]:
        """
        Parse conversation history and return formatted chat and context.

        Both returned list are sorted from the oldest to the newest entries.

        Parameters
        ----------
        history : Iterable[HistoryEntry]
            Iterable objects representing chat history

        Returns
        -------
        List[str]
            Parsed history of conversation
        Optional[List[str]]
            Parsed historical context
        """
        history_prompt, context_prompt = [], []
        for entry in history:
            context_prompt.extend(entry.context if entry.context else [])
            if entry.prompt is not None:
                history_prompt.append(entry.prompt)
            if entry.response is not None:
                history_prompt.append(entry.response)
        return history_prompt, context_prompt

    def format(
        self,
        prompt: Optional[str] = None,
        history: Optional[Union[Iterable[HistoryEntry], List[str]]] = None,
        historical_context: Optional[List[str]] = None,
        context: Optional[List[str]] = None,
        instructions: Optional[str] = None,
    ) -> str:
        """
        Formats data to prompt acceptable by model.
        """
        if history and not (
            isinstance(history, List) and isinstance(history[0], str)
        ):
            history, historical_context = self.parse_history(history)
        context = [
            *(historical_context if historical_context else []),
            *(context if context else []),
        ]
        return self.template.render(
            prompt=prompt,
            history=history if history else [],
            context=context,
            instructions=instructions,
            **self.tokens,
        )
