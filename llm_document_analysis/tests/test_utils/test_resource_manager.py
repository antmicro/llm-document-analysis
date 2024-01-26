"""
Module for testing caching resources.
"""
import os
from pathlib import PosixPath
from unittest.mock import Mock

from llm_document_analysis.main import clear_cache
from llm_document_analysis.utils.resource_manager import (
    URI,
    DocumentAnalysisResourceManager,
)


class TestResourceManager:
    """Class for testing `DocumentAnalysisResourceManager`."""

    def setup_method(self, method):
        """Initializes `ResourceManager`."""
        self.resource_manager = DocumentAnalysisResourceManager()
        self.sample_resource = "gh://antmicro:kenning-bare-metal-iree-runtime/sim/config/platforms/springbok.repl;branch=main"

    def test_download_file(self):
        """Tests downloading files and storing them in cache."""
        self.resource_manager.get_resource(self.sample_resource)

        assert (
            PosixPath(
                "/root/.kenning-llm-document-analysis/sim/config/platforms/springbok.repl"
            )
            in self.resource_manager.list_cached_files()
        ), "Expected the downloaded file to be stored in cache"

    def test_clear_cache(self):
        """Tests clearing cache."""
        config = Mock()
        config.get.return_value = {}

        clear_cache(config=config)

        assert not os.listdir(
            "/root/.kenning-llm-document-analysis"
        ), "Expected cache to be empty"

    def test_resourceURI(self):
        """
        Tests storing objects accessed with ResourceURI.
        """
        URI(self.sample_resource)

        assert (
            PosixPath(
                "/root/.kenning-llm-document-analysis/sim/config/platforms/springbok.repl"
            )
            in self.resource_manager.list_cached_files()
        ), "Expected the downloaded file to be stored in cache"
