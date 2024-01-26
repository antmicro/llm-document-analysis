"""
Module with abstract tokenizer definition.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Union


class Tokenizer(ABC):
    """
    Abstract class with tokenizer methods.
    """

    @abstractmethod
    def encode(
        self, x: Union[str, List[str]], parameters: Dict[str, Any]
    ) -> Union[List[int], List[List[int]]]:
        """
        Encodes a string or list of strings to tokens.

        Parameters
        ----------
        x: Union[str, List[str]]
            Input string or list of strings
        parameters : Dict[str, Any]
            Parameters of a tokenizer

        Returns
        -------
        Union[List[int], List[List[int]]]
            Either a list of integers representing encoded string, or
            list of encodings for each string in the input list
        """
        ...

    @abstractmethod
    def decode(
        self,
        x: Union[List[int], List[List[int]]],
        parameters: Dict[str, Any],
        merge: bool,
    ) -> Union[str, List[str]]:
        """
        Decodes tokens to strings.

        Parameters
        ----------
        x: Union[List[int], List[List[int]]]
            Input token or list of tokens
        parameters : Dict[str, Any]
            Parameters of a tokenizer
        merge : bool
            Whether to create sentences from tokens

        Returns
        -------
        Union[str, List[str]]
            A list of output strings
        """
        ...
