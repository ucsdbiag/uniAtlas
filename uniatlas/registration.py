import contextlib
import io
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from icon_registration import config as icon_config
from icon_registration.itk_wrapper import finetune_execute
from unigradicon import get_model_from_model_zoo, make_sim, preprocess

from .svf import fit_svf


def default_weights(model):
    """Path of the official weights in ``~/.cache/uniatlas`` (or ``$XDG_CACHE_HOME``).

    On first use, unigradicon downloads them into ``network_weights/`` of the current folder, so it runs in the cache.
    """
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "uniatlas"
    path = cache / "network_weights" / f"{model}1.0" / "Step_2_final.trch"
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        cwd, device = os.getcwd(), icon_config.device
        os.chdir(cache)
        icon_config.device = "cpu"
        try:
            get_model_from_model_zoo(model)
        except BaseException:
            path.unlink(missing_ok=True)  # an interrupted download leaves a broken file
            raise
        finally:
            os.chdir(cwd)
            icon_config.device = device
    return str(path)


def load_model(cfg, device):
    """Load the pretrained registration network."""
    icon_config.device = device
    return get_model_from_model_zoo(
        cfg.model,
        loss_fn=make_sim(cfg.similarity, sigma=cfg.sigma),
        dice_loss_weight=cfg.seg_weight if cfg.seg_guidance else 0.0,
        weights_location=cfg.weights or default_weights(cfg.model),
    )


def subject_velocity(net, image, kind, atlases, cfg, io_steps=0, seg=None, atlas_segs=None):
    """Mean SVF of one image to the atlases of all modalities."""
    moving = preprocess(image, modality=kind)
    spacing = network_spacing(image, net.identity_map.shape[2:])
    velocities = []
    for name, atlas in atlases.items():
        atlas_seg = atlas_segs[name] if seg is not None else None
        velocities.append(velocity(net, moving, atlas, spacing, cfg, io_steps, seg, atlas_seg))
    return (sum(velocities) / len(velocities)).cpu()


def velocity(net, moving, fixed, spacing, cfg, io_steps=0, moving_seg=None, fixed_seg=None):
    """SVF in mm on the network grid such that moving o exp(v) ~ fixed."""
    phi_ab, phi_ba = register_pair(net, moving, fixed, io_steps, cfg.io_lr, moving_seg, fixed_seg)
    disp_ab = _displacement_mm(phi_ab, net.identity_map, spacing)
    disp_ba = _displacement_mm(phi_ba, net.identity_map, spacing)
    return fit_svf(disp_ab, disp_ba, spacing, cfg.svf_steps, cfg.svf_lr, cfg.svf_tol, cfg.exp_steps)


def register_pair(net, moving, fixed, io_steps=0, io_lr=2e-5, moving_seg=None, fixed_seg=None):
    """Forward and backward maps on the network grid."""
    shape = net.identity_map.shape[2:]
    A, B = _to_network(moving, shape), _to_network(fixed, shape)
    kwargs = {}
    if moving_seg is not None:
        kwargs = dict(
            segmentation_A=_to_network(moving_seg, shape, labels=True),
            segmentation_B=_to_network(fixed_seg, shape, labels=True),
        )
    if io_steps:
        with contextlib.redirect_stdout(io.StringIO()):
            finetune_execute(net, A, B, io_steps, io_lr, **kwargs)
    else:
        with torch.no_grad():
            net(A, B, **kwargs)
    with torch.no_grad():
        return net.phi_AB(net.identity_map), net.phi_BA(net.identity_map)


def network_spacing(image, shape):
    """Physical spacing (z, y, x) of the network grid laid over ``image``."""
    size = np.asarray(image.GetLargestPossibleRegion().GetSize(), dtype=float)[::-1]
    spacing = np.asarray(image.GetSpacing(), dtype=float)[::-1]
    return tuple(float(x) for x in spacing * (size - 1) / (np.asarray(shape) - 1))


def _to_network(image, shape, labels=False):
    """Resize an ITK image to the network input shape."""
    tensor = torch.tensor(np.asarray(image), dtype=torch.float32, device=icon_config.device)[None, None]
    if labels:
        return F.interpolate(tensor, size=shape, mode="nearest")
    return F.interpolate(tensor, size=shape, mode="trilinear", align_corners=False)


def _displacement_mm(phi, identity, spacing):
    """Convert a map in the network's [0, 1] coordinates to a displacement in mm."""
    voxels = identity.new_tensor(identity.shape[2:]).view(1, 3, 1, 1, 1) - 1
    spacing = identity.new_tensor(spacing).view(1, 3, 1, 1, 1)
    return (phi - identity) * voxels * spacing
