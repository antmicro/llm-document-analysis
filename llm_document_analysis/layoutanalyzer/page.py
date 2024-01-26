# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module with utilities for loading and processing document pages."""

import colorsys
import io
import os
import typing
from abc import ABC, abstractmethod
from typing import IO, ClassVar, Iterable, Optional, Self, Sequence, Type

if typing.TYPE_CHECKING:
    import numpy as np
    import pdfplumber
    import pdfplumber.display
    import pdfplumber.page


class BBox:
    """Bounding box."""

    __slots__ = "x1", "y1", "x2", "y2"

    def __init__(self, x1, y1, x2, y2):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

        if not all([isinstance(x, int) for x in self]):
            self.x1 = float(x1)
            self.y1 = float(y1)
            self.x2 = float(x2)
            self.y2 = float(y2)

        if x2 < x1 or y2 < y1:
            raise ValueError("Invalid coordinates")

    def __iter__(self):
        """Return an iterator over coefficients."""
        return iter([self.x1, self.y1, self.x2, self.y2])

    def __getitem__(self, idx):
        """Return the selected coefficient."""
        return (self.x1, self.y1, self.x2, self.y2)[idx]

    def __repr__(self):
        """Return the string representation."""
        if all([isinstance(x, int) for x in self]):
            return (
                f"BBox(x1={self.x1}, y1={self.y1}, x2={self.x2}, y2={self.y2})"
            )
        return (
            f"BBox(x1={self.x1:.2f}, y1={self.y1:.2f},"
            f" x2={self.x2:.2f}, y2={self.y2:.2f})"
        )

    def scale(self, x, y) -> Self:
        return self.__class__(
            self.x1 * x,
            self.y1 * y,
            self.x2 * x,
            self.y2 * y,
        )

    def extend(self, w, h) -> Self:
        nw = self.width * w
        nh = self.height * h
        cx, cy = self.center
        return self.__class__(
            cx - nw / 2,
            cy - nh / 2,
            cx + nw / 2,
            cy + nh / 2,
        )

    def int(self) -> Self:
        return self.__class__(
            int(self.x1),
            int(self.y1),
            int(self.x2),
            int(self.y2),
        )

    @classmethod
    def merge(cls, bs: Iterable[Self]) -> Self:
        return cls(
            min([b[0] for b in bs]),
            min([b[1] for b in bs]),
            max([b[2] for b in bs]),
            max([b[3] for b in bs]),
        )

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def height(self) -> float:
        return abs(self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def outer_off(self, o: Self) -> tuple[float, float]:
        ioff_x, ioff_y = self.inner_off(o)
        return max(0, ioff_x - (self.width + o.width) / 2), max(
            0, ioff_y - (self.height + o.height) / 2
        )

    def inner_off(self, o: Self) -> tuple[float, float]:
        x1, y1 = self.center
        x2, y2 = o.center

        return abs(x1 - x2), abs(y1 - y2)

    def intersect(self, o: Self) -> Optional[Self]:
        try:
            return self.__class__(
                max(self.x1, o.x1),
                max(self.y1, o.y1),
                min(self.x2, o.x2),
                min(self.y2, o.y2),
            )
        except ValueError:
            return None

    def iou(self, o: Self) -> float:
        if intersect := self.intersect(o):
            iarea = intersect.area
            uarea = self.area + o.area - iarea
            return iarea / uarea
        return 0

    def ioa(self, o: Self) -> float:
        if intersect := self.intersect(o):
            iarea = intersect.area
            if self.area == 0:
                return 1

            return iarea / self.area
        return 0

    @property
    def proj_x(self) -> "Interval":
        return Interval(self.x1, self.x2)

    @property
    def proj_y(self) -> "Interval":
        return Interval(self.y1, self.y2)


class Interval:
    """Closed interval."""

    __slots__ = "a", "b"

    def __init__(self, a, b):
        self.a = a
        self.b = b

        if not all([isinstance(x, int) for x in self]):
            self.a = float(a)
            self.b = float(b)

        if b < a:
            raise ValueError("Invalid interval")

    def __iter__(self):
        """Return an iterator over coefficients."""
        return iter([self.a, self.b])

    def __getitem__(self, idx):
        """Return the selected coefficient."""
        return (self.a, self.b)[idx]

    @property
    def length(self):
        return self.b - self.a

    def overlap(self, o: "Interval | tuple[float, float]") -> bool:
        a1, a2 = self
        b1, b2 = o

        return b1 < a2 and b2 > a1 or b2 < a1 and b1 > a2

    def intersect(
        self, o: "Interval | tuple[float, float]"
    ) -> "Optional[Interval]":
        a1, a2 = self
        b1, b2 = o
        c1, c2 = max(a1, b1), min(a2, b2)

        try:
            return self.__class__(c1, c2)
        except ValueError:
            return None

    def ioa(self, o: "Interval | tuple[float, float]") -> float:
        if (intersect := self.intersect(o)) is None:
            return 0.0

        return intersect.length / self.length

    def iou(self, o: "Interval | tuple[float, float]") -> float:
        if (intersect := self.intersect(o)) is None:
            return 0.0

        a1, a2 = self
        b1, b2 = o

        union = Interval(min(a1, b1), max(a2, b2))

        return intersect.length / union.length

    def contains(self, x) -> bool:
        return self.a <= x <= self.b


class Page(ABC):
    """Abstract class for document page."""

    types: "ClassVar[list[Type[Page]]]" = []

    def __init_subclass__(cls) -> None:
        """Register Page type."""
        super().__init_subclass__()
        cls.types.append(cls)

    @property
    @abstractmethod
    def width(self) -> int | float:
        ...

    @property
    @abstractmethod
    def height(self) -> int | float:
        ...

    @abstractmethod
    def crop(self, bbox: BBox, threshold: float = 0.5) -> Self:
        """
        Create a new page cropped to the provided bounding box.

        Parameters
        ----------
        bbox: BBox
            Bounding box of the new page.

        threshold : float
            Minimum fraction of the element's area intersecting with
            the bounding box.

        Returns
        -------
        Self
            Cropped page.

        """
        ...

    @abstractmethod
    def to_img(self, resolution: int = 300) -> "np.ndarray":
        """
        Convert page to an image.

        Parameters
        ----------
        resolution : int
            PPI resolution of the image.

        Returns
        -------
        np.ndarray
            RGB image in HxWxC format
        """
        ...

    @classmethod
    @abstractmethod
    def from_file(
        cls, file: str | os.PathLike[str] | io.BytesIO | io.BufferedReader
    ) -> Sequence[Self]:
        """
        Load multiple pages from a file.

        Parameters
        ----------
        file : str | os.PathLike[str] | io.BytesIO | io.BufferedReader
            Filename, path or file object of the document.

        Returns
        -------
        Sequence[Self]
            Sequence of page objects.
        """
        ...

    def to_img_with_bboxes(
        self, resolution: int = 300, bboxes: Optional[list[list[BBox]]] = None
    ) -> "np.ndarray":
        """
        Converts the page to an image annotated with bounding boxes.

        The boxes are colored according to the list they are in.

        Parameters
        ----------
        resolution : int
            PPI resolution of the image.

        bboxes : Optional[list[list[BBox]]]
            A list of lists of bounding boxes.

        Returns
        -------
        np.ndarray
            RGB image in HxWxC format
        """
        bboxes = bboxes if bboxes else []
        if bboxes and not isinstance(bboxes[0], list):
            bboxes = [bboxes]

        cbboxes = {}

        for i, bs in enumerate(bboxes):
            h = (i / (len(bboxes) - 1) if len(bboxes) > 1 else 1) / 2
            color = colorsys.hsv_to_rgb(h, 1, 220)
            cbboxes[color] = bs

        im = self.to_img(resolution=resolution)
        for color, bs in cbboxes.items():
            for bbox in bs:
                bbox = bbox.scale(
                    im.shape[1] / self.width,
                    im.shape[0] / self.height,
                ).int()
                self._draw_bbox(im, bbox, color)

        return im

    def show(
        self, bboxes: Optional[list[list[BBox]]] = None, resolution: int = 300
    ) -> None:
        """
        Display the page annotated with bounding boxes.

        The boxes are colored according to the list they are in.

        Parameters
        ----------
        bboxes : Optional[list[list[BBox]]]
            A list of lists of bounding boxes.
        resolution : int
            PPI resolution.

        Examples
        --------
        >>> page.show([[bbox1, bbox2], [bbox3]])
        # shows an image with 'bbox1' and 'bbox2' drawn in one color
        # and 'bbox3' in the other
        """
        from PIL import Image

        im = self.to_img_with_bboxes(resolution=resolution, bboxes=bboxes)
        Image.fromarray(im).show()

    def save(
        self,
        f: str | os.PathLike[str] | IO[bytes],
        bboxes: Optional[list[list[BBox]]] = None,
        resolution: int = 300,
    ) -> None:
        """
        Save the page as an image annotated with bounding boxes.

        The boxes are colored according to the list they are in.

        Parameters
        ----------
        f : str | os.PathLike[str] | IO[bytes]
            Filename, path or file object for the resulting image.
        bboxes : Optional[list[list[BBox]]]
            A list of lists of bounding boxes.
        resolution : int
            PPI resolution.

        Examples
        --------
        >>> page.save("page.png", [[bbox1, bbox2], [bbox3]])
        # saves an image with 'bbox1' and 'bbox2' drawn in one color
        # and 'bbox3' in the other as 'page.png'
        """
        from PIL import Image

        im = self.to_img_with_bboxes(resolution=resolution, bboxes=bboxes)
        Image.fromarray(im).save(f)

    @staticmethod
    def _draw_bbox(image, bbox: BBox, color: tuple[int, int, int]) -> None:
        import cv2

        cv2.rectangle(image, (bbox.x1, bbox.y1), (bbox.x2, bbox.y2), color, 2)


class PDFPlumberPage(Page):
    """Page implementation based on pdfplumber."""

    def __init__(self, page: "pdfplumber.page.Page") -> None:
        super().__init__()
        self._page = page

    @property
    def width(self) -> int | float:
        return self._page.width

    @property
    def height(self) -> int | float:
        return self._page.height

    def crop(self, bbox: BBox, threshold=0.5) -> Self:
        def filter_fun(x):
            b = BBox(x["x0"], x["top"], x["x1"], x["bottom"])
            return b.ioa(bbox) > threshold

        filtered = self._page.filter(filter_fun)
        cropped = filtered.crop(bbox, strict=False)

        return self.__class__(cropped)

    def to_img(self, resolution: float = 300) -> "np.ndarray":
        page_img = self._page.to_image(resolution=resolution)
        arr = self._convert_pageimage_to_np(page_img)
        return arr

    @classmethod
    def from_file(
        cls, file: str | os.PathLike[str] | io.BufferedReader
    ) -> Sequence[Self]:
        import pdfplumber

        return [cls(p) for p in pdfplumber.open(file).pages]

    @staticmethod
    def _convert_pageimage_to_np(
        im: "pdfplumber.display.PageImage"
    ) -> "np.ndarray":
        import numpy as np
        from PIL import Image

        f = io.BytesIO()
        im.save(f)
        f.seek(0)
        im = Image.open(f).convert("RGB")
        return np.array(im)


__all__ = [
    "BBox",
    "Interval",
    "Page",
    "PDFPlumberPage",
]
