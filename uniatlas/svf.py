"""Velocity fields are [1, 3, D, H, W] tensors in mm, with components in (z, y, x) order."""
import itk
import torch
from icon_registration.itk_wrapper import create_itk_transform
from icon_registration.mermaidlite import compute_warped_image_multiNC, identity_map_multiN


def identity(field, spacing):
    """Physical coordinates of every voxel of ``field``'s grid."""
    return torch.from_numpy(identity_map_multiN(field.shape, spacing)).to(field.device)


def warp(field, disp, spacing, ident=None):
    """Sample ``field`` at Id + disp (linear interpolation, border extension)."""
    if ident is None:
        ident = identity(disp, spacing)
    return compute_warped_image_multiNC(field, ident + disp, spacing, 1)


def exp(v, spacing, steps=7, ident=None):
    """Displacement of exp(v), computed by scaling and squaring."""
    if ident is None:
        ident = identity(v, spacing)
    disp = v / 2**steps
    for _ in range(steps):
        disp = disp + warp(disp, disp, spacing, ident)
    return disp


def fit_svf(disp_ab, disp_ba, spacing, steps=50, lr=0.5, tol=1e-4, exp_steps=7):
    """Fit one v such that exp(v) ~ disp_ab and exp(-v) ~ disp_ba."""
    ident = identity(disp_ab, spacing)
    v = torch.nn.Parameter(0.5 * (disp_ab - disp_ba))
    optimizer = torch.optim.Adam([v], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            forward = exp(v, spacing, exp_steps, ident)
            backward = exp(-v, spacing, exp_steps, ident)
            loss = torch.mean((forward - disp_ab) ** 2) + torch.mean((backward - disp_ba) ** 2)
            if loss.item() < tol:
                break
            if not torch.isfinite(loss):
                raise FloatingPointError("SVF fit diverged")
            loss.backward()
            optimizer.step()
    return v.detach()


def itk_transform(v, spacing, image, exp_steps=7):
    """ITK transform of exp(v), where ``v`` is on the network grid laid over ``image``."""
    disp_mm = exp(v, spacing, exp_steps)
    disp_voxels = disp_mm / v.new_tensor(spacing).view(1, 3, 1, 1, 1)
    voxels = v.new_tensor(v.shape[2:]).view(1, 3, 1, 1, 1) - 1
    return create_itk_transform(disp_voxels / voxels, torch.zeros_like(disp_voxels), image, image)


def warp_image(image, transform, nearest=False, default=0):
    """Resample an ITK image by ``transform`` onto its own grid and return the array.

    Voxels that are sampled from outside the image get the value ``default``.
    """
    if nearest:
        interpolator = itk.NearestNeighborInterpolateImageFunction.New(image)
    else:
        interpolator = itk.LinearInterpolateImageFunction.New(image)
    warped = itk.resample_image_filter(
        image,
        transform=transform,
        interpolator=interpolator,
        use_reference_image=True,
        reference_image=image,
        default_pixel_value=default,
    )
    return itk.array_from_image(warped)
