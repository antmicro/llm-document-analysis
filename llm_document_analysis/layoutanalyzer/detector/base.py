# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Base classes for Detector and Detection."""

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import (
    Callable,
    ClassVar,
    Iterable,
    Iterator,
    Optional,
    Sequence,
    Type,
    Union,
)

from llm_document_analysis.layoutanalyzer.detector.postprocessors.base import (
    Postprocessor,
)
from llm_document_analysis.layoutanalyzer.page import BBox, Page
from llm_document_analysis.utils.logger import Logger


class Detection(ABC):
    """
    Base class for prediction specific Detector results.

    Detections form a detection tree where is within their parent's
    bounding box. For example, a text box with multiple lines can be
    represented by `TextBoxDetection` with `LineDetection` children.

    Detection maintains a subclass registry in `Detection.types`,
    which contains all classes based on `Detection`.

    Attributes
    ----------
    types : ClassVar[list[Type[Detection]]]
        All Detection subclasses.

    source_page : Page
        Page cropped to the detection's parent bounding box.

    bbox : BBox
        Detection's bounding box.

    score : Optional[float]
        Detection's score.
    """

    types: "ClassVar[list[Type[Detection]]]" = []

    def __init_subclass__(cls, **kwargs) -> None:
        """Register Detection type."""
        super().__init_subclass__()
        cls.types.append(cls)

    def __init__(
        self,
        source_page: Page,
        bbox: BBox,
        score: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.source_page = source_page
        self.bbox = bbox
        self.score = score
        self._children = []

    def __iter__(self) -> "Iterator[Detection]":
        """Return an iterator over children."""
        return iter(self._children)

    def __getitem__(
        self, idx: "slice | int | Detection"
    ) -> "Detection | Iterable[Detection]":
        """Return the selected child."""
        if isinstance(idx, int) or isinstance(idx, slice):
            return self._children[idx]

        if isinstance(idx, type(Detection)):
            return [c for c in self._children if isinstance(c, idx)]

    def __repr__(self):
        """Return a string representation."""
        return f"{self.__class__.__name__}(bbox={self.bbox})"

    def add_children(self, children: "Iterable[Detection]"):
        """Add children to the detection."""
        self._children.extend(children)

    def clear_children(self):
        """Remove all children of the detection."""
        self._children = []

    def traverse(self, func: "Callable[[int, Detection], None]") -> None:
        """
        Walks the detection tree and executes `func` on every node.

        Parameters
        ----------
        func: Callable[[int, Detection], None]
            Function called for every node.
            Depth and detection are passed as arguments.
        """
        queue = [(0, self)]
        while queue:
            depth, detection = queue.pop(0)

            func(depth, detection)

            for child in detection._children:
                queue.append((depth + 1, child))

    def get_layers(
        self,
        filters: "Optional[Sequence[Union[bool, type[Detection], slice, int]]]" = None,  # noqa: E501
    ) -> "list[list[Detection]]":
        """
        Divides nodes of the detection tree into depth-wise layers.

        Parameters
        ----------
        filters : Optional[Sequence[Union[bool, type[Detection], slice, int]]]
            Filter layers by detection type or index.
            The number of filters must match the number of layers.

        Returns
        -------
        list[list[Detection]]
            A list of lists containing detections matching the filter.

        Raises
        ------
        ValueError
            When the amount of filters or their type is wrong.

        Examples
        --------
        >>> detection.get_layers()
        [[RootDetection(bbox=BBox(x1=0, y1=0, x2=612, y2=792))],
         [TableDetection(bbox=BBox(x1=56, y1=123, x2=573, y2=735)),
          TextBoxDetection(bbox=BBox(x1=53, y1=79, x2=543, y2=103)),
          TitleDetection(bbox=BBox(x1=54, y1=114, x2=79, y2=125)),
          TitleDetection(bbox=BBox(x1=54, y1=52, x2=145, y2=66))]]

        `True` can be used as a wildcard:
        >>> detection.get_layers([True, True])
        # the output is the same as above

        Ignore elements from the first layer and get tables from the second:
        >>> detection.get_layers([False, TableDetection])
        [[], [TableDetection(bbox=BBox(x1=56, y1=123, x2=573, y2=735))]]
        """
        layer_map = defaultdict(list)

        def collect(depth, detector):
            layer_map[depth].append(detector)

        self.traverse(collect)

        layers = [y[1] for y in sorted(layer_map.items(), key=lambda x: x[0])]

        if filters is None:
            return layers

        if len(filters) != len(layers):
            msg = (
                f"Filters should match layers: {len(filters)} != {len(layers)}"
            )
            raise ValueError(msg)

        filtered = []

        for layer, filter in zip(layers, filters):
            if filter is False:
                filtered.append([])
            elif filter is True:
                filtered.append(layer)
            elif isinstance(filter, type(Detection)):
                filtered.append([x for x in layer if isinstance(x, filter)])
            elif isinstance(filter, slice):
                filtered.append(layer[filter])
            elif isinstance(filter, int):
                filtered.append([layer[filter]])
            else:
                msg = f"Invalid filter: {type(filter)}"
                raise ValueError(msg)

        return filtered

    @property
    def page(self) -> Page:
        """Return `Page` cropped to the detection's bounding box."""
        return self.source_page.crop(self.bbox)


class Detector(ABC):
    """
    Base class for wrappers of parsers, models and other utilities.

    Detector takes detection as an input and returns multiple detections.
    Input and output detection types are checked and can be restricted using
    `inputs` and `outputs` respectively. Input detection's  page types
    can be set for page specific detectors using `allowed_pages`.
    Type checking supports inheritance.

    Detectors that internally execute other detectors can enable `utility`
    to disable adding of children.

    Attributes
    ----------
    outputs : ClassVar[Iterable[Type[Detection]]], default = []
        Restrict the output detection types. None are allowed by default.
    inputs : ClassVar[Iterable[Type[Detection]]], default = []
        Restrict the input detection type. None are allowed by default.
    allowed_pages : ClassVar[Iterable[Type[Page]]], default = Page.types
        Restrict the input detection's page type. All types are allowed
        by default.
    utility : bool, default = False
        Enable to prevent adding outputs as input detection children.
    """

    outputs: ClassVar[Iterable[Type[Detection]]] = []
    inputs: ClassVar[Iterable[Type[Detection]]] = []
    allowed_pages: ClassVar[Iterable[Type[Page]]] = Page.types
    utility = False

    def __init__(
        self,
        inputs: Optional[Iterable[Type[Detection]]] = None,
        outputs: Optional[Iterable[Type[Detection]]] = None,
        allowed_pages: Optional[Iterable[Type[Page]]] = None,
        postprocessors: Optional[Iterable[Postprocessor]] = None,
    ) -> None:
        super().__init__()
        if inputs is not None:
            self.inputs = inputs

        if outputs is not None:
            self.outputs = outputs

        if allowed_pages is not None:
            self.allowed_pages = allowed_pages

        if postprocessors and self.utility:
            Logger.warn(
                "Postprocessors shouldn't be used with utility detectors "
                "and are disabled by default. To enable them, call the "
                "detector with `force_children=True`."
            )

        self.postprocessors = postprocessors if postprocessors else []

    def __init_subclass__(cls, **kwargs) -> None:
        """
        Ensure that inputs, outputs and allowed_pages are existing
        Detection and Page types.
        """
        super().__init_subclass__()

        if bad_inputs := cls._not_matching(cls.inputs, Detection.types):
            msg = (
                "Invalid input detection types"
                f" in {cls.__name__}:"
                f" {list([x.__name__ for x in bad_inputs])}"
            )
            raise ValueError(msg)

        if bad_outputs := cls._not_matching(cls.outputs, Detection.types):
            msg = (
                "Invalid output detection types"
                f" in {cls.__name__}:"
                f" {list([x.__name__ for x in bad_outputs])}"
            )
            raise ValueError(msg)

        if bad_pages := cls._not_matching(cls.allowed_pages, Page.types):
            msg = (
                "Invalid page types"
                f" in {cls.__name__}:"
                f" {list([x.__name__ for x in bad_pages])}"
            )
            raise ValueError(msg)

    def __call__(
        self, detection: Detection, force_children: Optional[bool] = None
    ) -> Sequence[Detection]:
        """
        Wrapper around `Detector.detect` that handles `Detection` and `Page`
        type checking. Depending on the `utility` field and `force_children`
        parameter output detections are added as input detection's children.
        Added children are post-processed (e.g. sorted).


        Parameters
        ----------
        detection : Detection
            Input detection.
        force_children : Optional[bool]
            * `True` - always add children
            * `False` - never add children
            * `None` - add children if `utility=False`

        Returns
        -------
        Sequence[Detection]
            Output detections.
        """
        self._verify_input_type(detection)
        self._verify_page(detection.page)

        children = []

        for child in self.detect(detection):
            self._verify_output_type(child)
            children.append(child)

        if (
            force_children is True or not self.utility
        ) and force_children is not False:
            detection.add_children(self._post_process(children))

        return children

    def _verify_page(self, page: Page) -> None:
        if not self._matches_types(page.__class__, self.allowed_pages):
            msg = (
                f"Invalid page type in {self.__class__.__name__}."
                f" Got {page.__class__.__name__} expected one of"
                f" {list([x.__name__ for x in self.allowed_pages])}"
            )
            raise ValueError(msg)

    def _verify_input_type(self, detection: Detection) -> None:
        if not self._matches_types(detection.__class__, self.inputs):
            msg = (
                f"Invalid input detection type. In {self.__class__.__name__}"
                f" Got {detection.__class__.__name__} excepted one of"
                f" {list([x.__name__ for x in self.inputs])}"
            )
            raise ValueError(msg)

    def _verify_output_type(self, detection: Detection) -> None:
        if not self._matches_types(detection.__class__, self.outputs):
            msg = (
                f"Invalid output detection type."
                f" In {self.__class__.__name__}"
                f" Got {detection.__class__.__name__} excepted one of"
                f" {list([x.__name__ for x in self.outputs])}"
            )
            raise ValueError(msg)

    def _post_process(
        self, detections: Iterable[Detection]
    ) -> Iterable[Detection]:
        for postprocessor in self.postprocessors:
            detections = postprocessor.process(detections)

        return detections

    @staticmethod
    def _matches_types(src, types: Iterable[type]) -> bool:
        return any([issubclass(src, t) for t in types])

    @classmethod
    def _not_matching(
        cls, srcs: Iterable[type], types: Iterable[type]
    ) -> Sequence[type]:
        return [s for s in srcs if not cls._matches_types(s, types)]

    @abstractmethod
    def detect(self, detection: Detection) -> Iterator[Detection]:
        """
        Detect elements inside the detection's bounding box. Doesn't perform
        type checking and shouldn't be called directly.
        """
        ...


__all__ = [
    "Detection",
    "Detector",
]
