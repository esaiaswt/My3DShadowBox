"""Unit tests for modules/image_processor.py."""

import io
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

# Mock streamlit before importing the module under test
mock_st = MagicMock()
mock_st.cache_data = lambda *args, **kwargs: (lambda f: f) if not args else args[0]
sys.modules["streamlit"] = mock_st

from modules.image_processor import preprocess, validate_and_load


class FakeUploadedFile:
    """Mimics Streamlit's UploadedFile for testing."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self.size = len(data)
        self._buffer = io.BytesIO(data)

    def read(self, *args, **kwargs):
        return self._buffer.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        return self._buffer.seek(*args, **kwargs)

    def tell(self):
        return self._buffer.tell()


def _make_image_bytes(
    width: int = 100,
    height: int = 100,
    mode: str = "RGB",
    fmt: str = "PNG",
) -> bytes:
    """Create an in-memory image file of the given specs."""
    if mode == "RGBA":
        img = Image.new("RGBA", (width, height), (255, 0, 0, 128))
    else:
        img = Image.new(mode, (width, height), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestValidateAndLoad:
    """Tests for validate_and_load function."""

    def test_png_loads_successfully(self):
        """PNG files are accepted and return an RGB array."""
        data = _make_image_bytes(100, 100, "RGB", "PNG")
        file = FakeUploadedFile("test.png", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result is not None
        assert result.shape == (100, 100, 3)
        assert result.dtype == np.uint8

    def test_jpg_loads_successfully(self):
        """JPG files are accepted and return an RGB array."""
        data = _make_image_bytes(100, 100, "RGB", "JPEG")
        file = FakeUploadedFile("test.jpg", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result is not None
        assert result.shape[2] == 3

    def test_webp_loads_successfully(self):
        """WEBP files are accepted and return an RGB array."""
        data = _make_image_bytes(100, 100, "RGB", "WEBP")
        file = FakeUploadedFile("test.webp", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result is not None
        assert result.shape[2] == 3

    def test_file_exceeding_20mb_rejected(self):
        """Files > 20 MB are rejected with descriptive error."""
        data = _make_image_bytes(100, 100, "RGB", "PNG")
        file = FakeUploadedFile("big.png", data)
        # Override size to simulate a large file
        file.size = 21 * 1024 * 1024  # 21 MB
        result, error = validate_and_load(file)
        assert result is None
        assert "20 MB" in error
        assert "exceeds" in error.lower() or "MB" in error

    def test_non_image_file_rejected(self):
        """Non-image files are rejected with format listing."""
        data = b"This is not an image file at all"
        file = FakeUploadedFile("document.txt", data)
        result, error = validate_and_load(file)
        assert result is None
        assert "PNG" in error
        assert "JPG" in error or "WEBP" in error

    def test_unsupported_format_rejected(self):
        """Unsupported image formats (e.g. BMP) are rejected."""
        img = Image.new("RGB", (100, 100), (128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format="BMP")
        data = buf.getvalue()
        file = FakeUploadedFile("test.bmp", data)
        result, error = validate_and_load(file)
        assert result is None
        assert "PNG" in error and "WEBP" in error

    def test_image_below_50px_min_dimension_rejected(self):
        """Images < 50px minimum dimension are rejected."""
        data = _make_image_bytes(49, 100, "RGB", "PNG")
        file = FakeUploadedFile("small.png", data)
        result, error = validate_and_load(file)
        assert result is None
        assert "50" in error
        assert "small" in error.lower() or "minimum" in error.lower()

    def test_image_below_50px_height_rejected(self):
        """Images with height < 50px are rejected."""
        data = _make_image_bytes(100, 30, "RGB", "PNG")
        file = FakeUploadedFile("short.png", data)
        result, error = validate_and_load(file)
        assert result is None
        assert "50" in error

    def test_rgba_flattened_to_rgb_over_white(self):
        """RGBA images are flattened to RGB over white background."""
        # Create semi-transparent red image
        data = _make_image_bytes(100, 100, "RGBA", "PNG")
        file = FakeUploadedFile("alpha.png", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result is not None
        assert result.shape == (100, 100, 3)
        # The result should not have pure red (alpha was 128/255)
        # It should be a blend of red and white
        avg_pixel = result[50, 50]
        # With alpha=128 over white, red channel: 255*0.5 + 255*0.5 = 255
        # green: 0*0.5 + 255*0.5 = ~128, blue: 0*0.5 + 255*0.5 = ~128
        assert avg_pixel[1] > 100  # Green channel has white blended in
        assert avg_pixel[2] > 100  # Blue channel has white blended in

    def test_large_image_downscaled_proportionally(self):
        """Images > 600px max dimension are downscaled proportionally."""
        data = _make_image_bytes(1200, 800, "RGB", "PNG")
        file = FakeUploadedFile("large.png", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result is not None
        # Max dimension should be 600
        assert max(result.shape[0], result.shape[1]) == 600
        # Aspect ratio should be preserved (1200:800 = 3:2)
        # 600x400 expected
        assert result.shape == (400, 600, 3)

    def test_image_at_600px_not_downscaled(self):
        """Images at exactly 600px max dimension are not downscaled."""
        data = _make_image_bytes(600, 400, "RGB", "PNG")
        file = FakeUploadedFile("exact.png", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result.shape == (400, 600, 3)

    def test_image_below_600px_not_downscaled(self):
        """Images below 600px max dimension are not downscaled."""
        data = _make_image_bytes(300, 200, "RGB", "PNG")
        file = FakeUploadedFile("small_ok.png", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result.shape == (200, 300, 3)

    def test_exactly_50px_min_dimension_accepted(self):
        """Images at exactly 50px min dimension are accepted."""
        data = _make_image_bytes(50, 100, "RGB", "PNG")
        file = FakeUploadedFile("border.png", data)
        result, error = validate_and_load(file)
        assert error == ""
        assert result is not None


class TestPreprocess:
    """Tests for preprocess function."""

    def test_returns_grayscale_same_dimensions(self):
        """Preprocess returns a single-channel grayscale of same spatial dims."""
        img = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
        result = preprocess(img)
        assert result.shape == (100, 150)
        assert result.dtype == np.uint8

    def test_output_range_valid(self):
        """Preprocess output is within 0-255 range."""
        img = np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8)
        result = preprocess(img)
        assert result.min() >= 0
        assert result.max() <= 255

    def test_preserves_spatial_dimensions(self):
        """Output luminance map has same width and height as input."""
        img = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        result = preprocess(img)
        assert result.shape == (200, 300)
