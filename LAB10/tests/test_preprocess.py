import numpy as np
import pytest

from src.preprocess import MEAN, STD, InputError, to_tensor, validate_image


def test_valid_image_passes():
    arr = validate_image(np.full((28, 28), 0.5).tolist())
    assert arr.shape == (28, 28)
    assert arr.dtype == np.float32


@pytest.mark.parametrize("bad", [
    np.zeros((27, 28)).tolist(),        # too few rows
    np.zeros((28, 29)).tolist(),        # too many columns
    np.zeros((784,)).tolist(),          # flat, not 2-D
    "not an image",                     # wrong type
])
def test_wrong_shape_or_type_rejected(bad):
    with pytest.raises(InputError):
        validate_image(bad)


@pytest.mark.parametrize("value", [1.5, -0.1, 255.0])
def test_out_of_range_rejected(value):
    with pytest.raises(InputError):
        validate_image(np.full((28, 28), value).tolist())


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[0, 0] = np.nan
    with pytest.raises(InputError):
        validate_image(img.tolist())


def test_to_tensor_shape_single_and_batch():
    assert tuple(to_tensor(np.zeros((28, 28))).shape) == (1, 1, 28, 28)
    assert tuple(to_tensor(np.zeros((5, 28, 28))).shape) == (5, 1, 28, 28)


def test_to_tensor_normalisation():
    t = to_tensor(np.zeros((28, 28)))
    assert t[0, 0, 0, 0].item() == pytest.approx(-MEAN / STD, abs=1e-5)