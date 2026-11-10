import math

import itk
import numpy as np
import torch

from uniatlas.registration import network_spacing
from uniatlas.svf import exp, fit_svf, itk_transform, warp, warp_image

SPACING = (2.0, 1.5, 1.0)


def smooth_field(amplitude=1.0, shape=(12, 14, 16)):
    z, y, x = torch.meshgrid(*[torch.linspace(0, math.pi, n) for n in shape], indexing="ij")
    return amplitude * torch.stack([torch.sin(y), torch.sin(x) * torch.cos(z), torch.sin(z)])[None]


def centroid(array):
    """Intensity-weighted mean voxel index (z, y, x)."""
    grids = np.meshgrid(*[np.arange(n) for n in array.shape], indexing="ij")
    return np.array([(grid * array).sum() / array.sum() for grid in grids])


def test_exp_of_zero_is_identity():
    v = torch.zeros(1, 3, 6, 7, 8)
    assert torch.equal(exp(v, SPACING), v)


def test_exp_of_constant_field_is_translation():
    v = torch.ones(1, 3, 6, 7, 8) * torch.tensor([0.3, -0.2, 0.1]).view(1, 3, 1, 1, 1)
    assert torch.allclose(exp(v, SPACING), v, atol=1e-6)


def test_exp_inverse():
    v = smooth_field(0.5)
    forward, backward = exp(v, SPACING), exp(-v, SPACING)
    # exp(v) o exp(-v) = Id  <=>  backward + forward(Id + backward) = 0
    composed = backward + warp(forward, backward, SPACING)
    assert composed[:, :, 2:-2, 2:-2, 2:-2].abs().max() < 0.02


def test_fit_improves_on_its_initialization():
    # Large enough that the starting guess 0.5 * (forward - backward) is clearly off.
    v = smooth_field(4.0)
    forward, backward = exp(v, SPACING), exp(-v, SPACING)
    initial_error = (0.5 * (forward - backward) - v).abs().mean()
    error = (fit_svf(forward, backward, SPACING) - v).abs().mean()
    assert error < initial_error / 3
    assert error < 0.05


def test_warp_image_moves_content_and_fills_outside_with_default():
    # A blob in air (-1000 HU) on an anisotropic grid whose x and y axes point backwards.
    spacing_xyz = (1.5, 2.0, 3.0)
    z, y, x = np.meshgrid(np.arange(24), np.arange(32), np.arange(40), indexing="ij")
    blob = np.exp(-(((z - 11) * 3.0) ** 2 + ((y - 15) * 2.0) ** 2 + ((x - 19) * 1.5) ** 2) / (2 * 6.0**2))
    image = itk.image_from_array((1000 * blob - 1000).astype(np.float32))
    image.SetSpacing(spacing_xyz)
    image.SetOrigin((7.0, -11.0, 5.0))
    image.SetDirection(np.diag([-1.0, -1.0, 1.0]))
    labels = itk.image_from_array((blob > 0.5).astype(np.uint8))
    labels.CopyInformation(image)

    shape = (22, 26, 30)
    v_mm = np.array([6.0, -4.0, 3.0])
    v = torch.ones(1, 3, *shape) * torch.tensor(v_mm, dtype=torch.float32).view(1, 3, 1, 1, 1)
    transform = itk_transform(v, network_spacing(image, shape), image)
    warped = warp_image(image, transform, default=-1000.0)
    warped_labels = warp_image(labels, transform, nearest=True)

    # The warped image reads the image at x + v, so the blob moves by -v, which is (-2, 2, -2) voxels.
    expected = -v_mm / np.array(spacing_xyz[::-1])
    assert np.allclose(centroid(warped + 1000) - centroid(itk.array_from_image(image) + 1000), expected, atol=0.05)
    assert np.allclose(centroid(warped_labels) - centroid(itk.array_from_image(labels)), expected, atol=0.05)
    # The last two z slices come from outside the image.
    assert np.allclose(warped[-2:], -1000.0)
    assert not warped_labels[-2:].any()
    assert warped_labels.dtype == np.uint8
