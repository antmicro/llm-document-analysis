# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with methods for filtering retrieval results.
"""
from typing import Any

from rapidfuzz import fuzz


def match(
    keyword: str,
    keywords: dict[str, list[str]],
    metadata: dict[str, list[str]],
    threshold: int = 80,
) -> bool:
    """
    Uses fuzzy matching to check if result metadata
    is similar enough to extracted keywords.

    Parameters
    ----------
    keyword : str
        Retrieval results with metadata
    keywords : dict[str, list[str]]
        Keywords to use for filtering
    metadata : dict[str, list[str]]
        Metadata of search result
    threshold: int
        Similarity score threshold to keep the result

    Returns
    -------
    bool
        True if result should be kept, False if it should be discarded
    """
    for x in keywords[keyword]:
        for y in metadata[keyword]:
            score = fuzz.partial_ratio(x.lower(), y.lower())
            if score >= threshold:
                return True
    return False


def filter(results: list[Any], keywords: dict[str, list[str]]) -> list[Any]:
    """
    Applies the filter to all retrieval results
    and returns those that match the keywords.

    Parameters
    ----------
    results : list[Any]
        Retrieval results with metadata
    keywords : dict[str, list[str]]
        Keywords to use for filtering

    Returns
    -------
    list[Any]
        Filtered results
    """
    if not keywords or not isinstance(keywords, dict):
        return results
    if "device_name" not in keywords or "manufacturer" not in keywords:
        return results
    if not keywords["device_name"] and not keywords["manufacturer"]:
        return results

    filtered = []
    for result in results:
        metadata = (
            result.get("payload")
            if isinstance(result, dict)
            else result.payload
        )
        if not metadata:
            continue

        if match("device_name", keywords, metadata) or match(
            "manufacturer", keywords, metadata
        ):
            filtered.append(result)

    if not filtered:
        return results
    return filtered
