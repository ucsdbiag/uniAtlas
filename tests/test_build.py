import json
from dataclasses import replace

import itk
import numpy as np
import pytest
import torch
from icon_registration import config as icon_config

import uniatlas.atlas
from uniatlas.atlas import AtlasConfig, build_atlas

SHAPE = (32, 32, 32)  # z, y, x


class CentroidNet:
    """Registers two images by the translation that moves one centroid onto the other."""

    def __init__(self, shape=(16, 16, 16)):
        axes = [torch.linspace(0, 1, n) for n in shape]
        self.identity_map = torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]

    def __call__(self, image_A, image_B, **kwargs):
        shift = (self.centroid(image_A) - self.centroid(image_B)).view(1, 3, 1, 1, 1)
        self.phi_AB = lambda coords: coords + shift
        self.phi_BA = lambda coords: coords - shift

    def centroid(self, image):
        return (image * self.identity_map).sum(dim=(2, 3, 4)) / image.sum()


def blob(center_x, sigma=2.5):
    z, y, x = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    return np.exp(-((z - 16) ** 2 + (y - 16) ** 2 + (x - center_x) ** 2) / (2 * sigma**2)).astype(np.float32)


def centroid(array):
    grids = np.meshgrid(*[np.arange(n) for n in array.shape], indexing="ij")
    return [float((grid * array).sum() / array.sum()) for grid in grids]


def write(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = itk.image_from_array(array)
    image.SetSpacing((2.0, 2.0, 2.0))
    itk.imwrite(image, str(path))


def read(path):
    return itk.array_from_image(itk.imread(str(path)))


@pytest.fixture
def dataset(tmp_path):
    """Three CT blobs in air at x = 8, 12, 16 and two MRI blobs at x = 18, 22, each with a segmentation."""
    root = tmp_path / "data"
    for modality, centers in (("ct", (8, 12, 16)), ("mri", (18, 22))):
        for center in centers:
            values = blob(center)
            image = 1000 * values - 1000 if modality == "ct" else 500 * values
            write(root / modality / "images" / f"x{center}.nii.gz", image)
            write(root / modality / "segmentations" / f"x{center}.nii.gz", (values > 0.5).astype(np.uint8))
    return root


@pytest.fixture
def weights(tmp_path, monkeypatch):
    """An empty weights file. The network is replaced by CentroidNet."""
    monkeypatch.setattr(icon_config, "device", "cpu")
    monkeypatch.setattr(uniatlas.atlas, "load_model", lambda cfg, device: CentroidNet())
    path = tmp_path / "weights.trch"
    path.touch()
    return str(path)


def test_build_puts_all_modalities_in_one_space(dataset, tmp_path, weights):
    out = tmp_path / "atlases"
    cfg = AtlasConfig(iterations=2, save_segmentations=True, weights=weights)
    outputs = build_atlas(dataset, out, cfg, gpus=[])

    ct, mri = read(outputs["ct"]), read(outputs["mri"])
    # The CT blobs are at x = 12 on average and the MRI blobs at x = 20. Both atlases put the blob
    # halfway at x = 16, not at the mean over all five images (15.2).
    assert centroid(ct + 1000) == pytest.approx([16, 16, 16], abs=0.3)
    assert centroid(mri) == pytest.approx([16, 16, 16], abs=0.3)
    # Sharp, unlike the initial mean of the unaligned images.
    assert ct.max() > -100 and read(out / "ct" / "iterations" / "atlas_0.nrrd").max() < -400
    # Air, not 0 HU, where images were moved away from the border.
    assert np.allclose(ct[:, :, :4], -1000, atol=0.01)

    ct_seg, mri_seg = read(out / "ct" / "segmentation.nrrd"), read(out / "mri" / "segmentation.nrrd")
    dice = 2 * (ct_seg * mri_seg).sum() / (ct_seg.sum() + mri_seg.sum())
    assert dice > 0.9

    config = json.loads((out / "config.json").read_text())
    assert {m: c["kind"] for m, c in config["modalities"].items()} == {"ct": "ct", "mri": "mri"}
    assert config["weights"] == weights and config["gpus"] == []
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "ct", "mri"]


def test_resumed_build_matches_an_uninterrupted_build(dataset, tmp_path, weights, capsys):
    cfg = AtlasConfig(iterations=2, save_segmentations=True, weights=weights)
    whole = build_atlas(dataset, tmp_path / "whole", cfg, gpus=[])

    out = tmp_path / "stopped"
    build_atlas(dataset, out, replace(cfg, iterations=1), gpus=[])
    (out / "mri" / "iterations" / "atlas_1.nrrd").unlink()  # as if it stopped while saving iteration 1
    with pytest.raises(ValueError, match="add --resume"):
        build_atlas(dataset, out, cfg, gpus=[])
    with pytest.raises(ValueError, match="these differ: sharpen"):
        build_atlas(dataset, out, replace(cfg, sharpen=True), gpus=[], resume=True)

    capsys.readouterr()
    resumed = build_atlas(dataset, out, cfg, gpus=[], resume=True)
    assert "Resuming after iteration 0" in capsys.readouterr().out
    for m in ("ct", "mri"):
        assert np.array_equal(read(resumed[m]), read(whole[m]))
        assert np.array_equal(read(out / m / "segmentation.nrrd"), read(tmp_path / "whole" / m / "segmentation.nrrd"))
    assert json.loads((out / "config.json").read_text())["iterations"] == 2

    build_atlas(dataset, out, cfg, gpus=[], resume=True)
    assert "Resuming after iteration 2" in capsys.readouterr().out


def test_segmentation_without_labels_is_rejected_before_the_build(dataset, tmp_path, weights):
    write(dataset / "ct" / "segmentations" / "x12.nii.gz", np.zeros(SHAPE, dtype=np.uint8))
    with pytest.raises(ValueError, match=r"--seg-guidance needs a label in every segmentation. 1 have none.*x12"):
        build_atlas(dataset, tmp_path / "atlases", AtlasConfig(seg_guidance=True, weights=weights), gpus=[])
    assert not (tmp_path / "atlases").exists()
