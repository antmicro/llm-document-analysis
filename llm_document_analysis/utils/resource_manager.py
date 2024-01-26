"""
Module with a resource manager for downloading and caching resources
inherited from Kenning.
"""

import os
from pathlib import Path
from typing import Optional, Union
from urllib.error import URLError
from urllib.parse import ParseResult, urlparse

from kenning.utils.resource_manager import ResourceManager, ResourceURI


def _get_cache_dir(env_var: str) -> Path:
    """
    Return cache directory.

    Parameters
    ----------
    env_var : str
        Name of the environment variable with cache dir.

    Returns
    -------
    Path
        Path to the cache.
    """
    cache_dir = os.environ.get(env_var, "")

    if cache_dir:
        cache_dir = Path(cache_dir)
    else:
        cache_dir = Path.home() / ".kenning-llm-document-analysis"

    return cache_dir.expanduser().resolve()


class DocumentAnalysisResourceManager(ResourceManager):
    """
    Download and cache resources used by LLM Document Analysis.
    """

    CACHE_DIR_ENV_VAR = "DOCUMENT_ANALYSIS_CACHE_DIR"
    MAX_CACHE_SIZE_ENV_VAR = "DOCUMENT_ANALYSIS_MAX_CACHE_SIZE"

    CACHE_DIR = _get_cache_dir(CACHE_DIR_ENV_VAR)

    # 100 GB by default
    MAX_CACHE_SIZE = int(
        os.environ.get(MAX_CACHE_SIZE_ENV_VAR, 100_000_000_000)
    )

    def __init__(self):
        """
        Initialize ResourceManager for LLM Document Analysis.
        """
        self.cache_dir = DocumentAnalysisResourceManager.CACHE_DIR
        self.max_cache_size = DocumentAnalysisResourceManager.MAX_CACHE_SIZE
        self.url_schemes = ResourceManager().url_schemes
        self.param_pattern = ResourceManager().param_pattern
        self.params_any_index_pattern = (
            ResourceManager().params_any_index_pattern
        )


class DocumentAnalysisResourceURI(ResourceURI):
    """
    Handle access to resource used in LLM Document Analysis.
    """

    _flavour = type(Path())._flavour
    _uri: Optional[ParseResult]
    _origin: str

    def __new__(
        cls,
        uri_or_path: Union[
            str, Path, "ResourceURI", "DocumentAnalysisResourceURI"
        ],
    ):
        if isinstance(uri_or_path, str) and ":/" in uri_or_path:
            uri = urlparse(uri_or_path)
            path = DocumentAnalysisResourceManager().cache_dir / Path(
                uri.path
            ).relative_to("/")
        elif isinstance(uri_or_path, cls):
            uri = uri_or_path._uri
            path = Path(uri_or_path).expanduser()
        else:
            uri = None
            path = Path(uri_or_path).expanduser()

        instance = super().__new__(cls, path)
        instance._uri = uri
        instance._origin = str(uri_or_path)

        if instance.uri is not None:
            import requests

            try:
                DocumentAnalysisResourceManager().get_resource(
                    instance.uri, Path(instance)
                )
            except (URLError, requests.HTTPError):
                # ignore the exception as the __new__ might be called during
                # URI manipulations (by using with_suffix etc.) and the URI
                # could be invalid as some stage of such operations
                pass

        return instance

    @property
    def uri(self) -> Optional[str]:
        """
        Get URI of the resource.
        """
        if self._uri is None:
            return None

        return self._uri._replace(
            path=f"/{str(Path(self).relative_to(DocumentAnalysisResourceManager().cache_dir))}"
        ).geturl()


URI = DocumentAnalysisResourceURI
