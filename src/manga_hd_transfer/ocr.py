from __future__ import annotations

"""OCR is not part of Folirina's transfer routes.

Direct, mask, and reveal modes use Koharu layout geometry and pixel transfer.
This module keeps a null backend so leftover type checks can still construct a
pipeline without loading a recognition engine.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .models import TextBlock


class OCRBackend(ABC):
    supports_crop_recognition: bool = True
    supports_region_query: bool = False
    supports_rectified_input: bool = True
    retry_crops: bool = False

    @abstractmethod
    def recognize(self, image: np.ndarray, *, image_path: str | Path | None = None) -> list[TextBlock]:
        raise NotImplementedError


class NullOCRBackend(OCRBackend):
    supports_crop_recognition = False

    def recognize(self, image: np.ndarray, *, image_path: str | Path | None = None) -> list[TextBlock]:
        return []

    def recognize_region(self, image: np.ndarray, bbox, *, image_path: str | Path | None = None) -> list[TextBlock]:
        return []


def build_backend(*_args, **_kwargs) -> NullOCRBackend:
    return NullOCRBackend()
