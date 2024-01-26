# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing Collector and base classes for Merger and Element."""

from abc import ABC, abstractmethod
from typing import (
    Any,
    ClassVar,
    Iterable,
    Optional,
    Type,
)

from llm_document_analysis.layoutanalyzer.detector.base import Detection


class Element(ABC):
    """Base class for Merger result."""

    def __init__(
        self,
        detection: Detection,
        text: str,
        content: Optional[Any] = None,
        **kwargs,
    ) -> None:
        self.detection = detection
        self.content = content if content else []
        self.text = text


class UnknownElement(Element):
    """Fallback collector result."""

    def __init__(self, detection: Detection, **kwargs) -> None:
        super().__init__(detection, "UNKNOWN", [], **kwargs)


class Merger(ABC):
    """
    Converts Detection into Element.

    Attributes
    ----------
    inputs : ClassVar[list[Type[Detection]]], default = []
        Detection types supported by the merger.
    leaf : bool
        Whether, the children should be merged.
    """

    inputs: ClassVar[list[Type[Detection]]] = []
    leaf = False

    def __init_subclass__(cls) -> None:
        """Ensures that inputs are existing Detection types."""
        super().__init_subclass__()

        # TODO: create and use more general Detector._not_matching
        if not set(cls.inputs).issubset(Detection.types):
            raise ValueError("Invalid inputs")

    def __call__(
        self, detection: Detection, collector: "Optional[Collector]" = None
    ) -> Element:
        """
        Convert detections into elements recursively.

        Parameters
        ----------
        detection : Detection
            Detection to merge.
        collector : Optional[Collector]
            Collector for merger dispatch.

        Returns
        -------
        Element
            Element containing flattened detection tree.
        """
        self._verify_input_type(detection)

        if collector is not None and not self.leaf:
            children = list(map(collector.collect, detection))
        else:
            children = []

        return self._merge(detection, children)

    @abstractmethod
    def _merge(
        self, detection: Detection, children: Iterable[Element]
    ) -> Element:
        """
        Creates an Element from Detection and children Elements.

        Parameters
        ----------
        detection : Detection
            Detection to merge
        children : Iterable[Element]
            Merged children Elements.

        Returns
        -------
        Element
            Created Element.
        """
        ...

    def _verify_input_type(self, detection: Detection) -> None:
        if type(detection) not in self.inputs:
            msg = (
                f"Invalid detection type {detection.__class__.__name__}"
                f" expected one of: {list([x.__name__ for x in self.inputs])}"
            )
            raise ValueError(msg)

    def _join_children(self, children: Iterable[Element], sep="\n") -> str:
        return sep.join([child.text for child in children])


class Collector:
    """Converts Detection tree into Element tree."""

    def __init__(self, mergers: Iterable[Merger]) -> None:
        self.mergers = mergers
        self._merger_map = {}
        for merger in reversed(mergers):
            for input in merger.inputs:
                self._merger_map[input] = merger

    def dispatch(self, detection_type: Type[Detection]) -> Optional[Merger]:
        return self._merger_map.get(detection_type, None)

    def collect(self, detection: Detection) -> Element:
        if merger := self.dispatch(type(detection)):
            return merger(detection, collector=self)

        return UnknownElement(detection)

    @classmethod
    def create_default(cls):
        from llm_document_analysis.layoutanalyzer.mergers import (
            Collector,
            LineMerger,
            ListMerger,
            RootMerger,
            TableCellMerger,
            TableMerger,
            TableRowMerger,
            TextBoxMerger,
            TitleMerger,
        )

        c = Collector(
            [
                RootMerger(),
                LineMerger(),
                TextBoxMerger(),
                TableMerger(),
                TableCellMerger(),
                TableRowMerger(),
                TitleMerger(),
                ListMerger(),
            ]
        )

        return c


__all__ = [
    "Element",
    "UnknownElement",
    "Merger",
    "Collector",
]
