import pytest
import torch

from infer_kit.fused_normalize import normalize_cpp, normalize_python, toolchain_ready

pytestmark = pytest.mark.skipif(not toolchain_ready(), reason="needs a C++ compiler and ninja")


@pytest.mark.parametrize("shape", [(3, 384, 384), (4, 3, 224, 224), (3, 17, 5)])
def test_matches_torchvision(shape):
    x = torch.randint(0, 256, shape, dtype=torch.uint8)
    out = normalize_cpp(x)
    assert out.dtype == torch.float32
    assert out.shape == x.shape
    torch.testing.assert_close(out, normalize_python(x), rtol=0, atol=1e-5)


def test_non_contiguous_input():
    x = torch.randint(0, 256, (384, 384, 3), dtype=torch.uint8).permute(2, 0, 1)
    torch.testing.assert_close(normalize_cpp(x), normalize_python(x), rtol=0, atol=1e-5)


def test_empty_image():
    x = torch.zeros(3, 0, 5, dtype=torch.uint8)
    assert normalize_cpp(x).shape == (3, 0, 5)


def test_edge_values():
    x = torch.tensor([0, 255], dtype=torch.uint8).repeat(3, 1, 1)
    torch.testing.assert_close(normalize_cpp(x), normalize_python(x), rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "x, message",
    [
        (torch.zeros(3, 4, 4), "uint8"),
        (torch.zeros(4, 4, dtype=torch.uint8), "CHW or NCHW"),
        (torch.zeros(1, 4, 4, dtype=torch.uint8), "one value per channel"),
    ],
)
def test_rejects_bad_input(x, message):
    with pytest.raises(RuntimeError, match=message):
        normalize_cpp(x)
