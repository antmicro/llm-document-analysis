"""
Module with wrapper for HugginFace Tokenizers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Union

if TYPE_CHECKING:
    from tokenizers import Tokenizer as HFTokenizer

from llm_document_analysis.chat.llms.utils.tokenizers.base import Tokenizer


class HugginFaceTokenizer(Tokenizer):
    """
    Wrapper for HugginFace Tokenizer.
    """

    def __init__(self, tokenizer: HFTokenizer):
        self.tokenizer = tokenizer

    def encode(
        self,
        x: Union[str, List[str]],
        parameters: Dict[str, Any] = {
            "add_special_tokens": False,
        },
    ) -> Union[List[int], List[List[int]]]:
        """Check Tokenizer.encode documentation."""
        if x is None:
            raise EncodingWarning("Cannot encode `NoneType`.")
        if isinstance(x, str):
            return self.tokenizer.encode(x, **parameters)
        return [self.tokenizer.encode(line, **parameters) for line in x]

    def decode(
        self,
        x: Union[List[int], List[List[int]]],
        merge: bool = True,
        parameters: Dict[str, Any] = {
            "skip_special_tokens": False,
        },
    ) -> Union[str, List[str]]:
        """Check Tokenizer.decode documentation."""
        if isinstance(x[0], int):
            if merge:
                return self.tokenizer.decode(x, **parameters)
            return [self.tokenizer.decode(token, **parameters) for token in x]

        if merge:
            return [self.tokenizer.decode(line, **parameters) for line in x]
        return [
            [self.tokenizer.decode(token, **parameters) for token in line]
            for line in x
        ]
