"""Arrays are in ZYX order. ITK sizes, spacings and origins are in XYZ order."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import itk
import numpy as np

SUFFIXES = (".nii.gz", ".nii", ".nrrd")
CENTER_MODES = ("none", "image", "organ")


@dataclass
class Subject:
    modality: str
    kind: str  # "ct" or "mri", sets the network input normalization
    image: str
    seg: str | None = None


@dataclass
class Grid:
    size: np.ndarray
    spacing: np.ndarray
    origin: np.ndarray
    direction: np.ndarray

    @classmethod
    def of(cls, image):
        return cls(
            np.asarray(image.GetLargestPossibleRegion().GetSize()),
            np.asarray(image.GetSpacing(), dtype=float),
            np.asarray(image.GetOrigin(), dtype=float),
            np.asarray(image.GetDirection(), dtype=float),
        )

    def matches(self, other, atol=1e-5):
        return (
            np.array_equal(self.size, other.size)
            and np.allclose(self.spacing, other.spacing, rtol=0, atol=atol)
            and np.allclose(self.origin, other.origin, rtol=0, atol=atol)
            and np.allclose(self.direction, other.direction, rtol=0, atol=atol)
        )

    def physical(self, index_xyz):
        """Physical position of a (possibly fractional) voxel index."""
        return self.origin + self.direction @ (np.asarray(index_xyz) * self.spacing)

    def image(self):
        """An empty float image on this grid."""
        image = itk.Image[itk.F, 3].New()
        image.SetRegions([int(x) for x in self.size])
        image.SetSpacing([float(x) for x in self.spacing])
        image.SetOrigin([float(x) for x in self.origin])
        image.SetDirection(self.direction.reshape(3, 3))
        image.Allocate()
        return image

    def to_dict(self):
        return dict(
            size=self.size.tolist(),
            spacing=self.spacing.tolist(),
            origin=self.origin.tolist(),
            direction=self.direction.tolist(),
        )


def stem(path):
    """File name without the image suffix."""
    name = Path(path).name
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def modality_kind(name):
    """Return "ct" if ``name`` has "ct" as a separate word (ct, CT_arterial, abdomen-ct, ct2), otherwise "mri"."""
    return "ct" if "ct" in re.split(r"[^a-z]+", name.lower()) else "mri"


def describe(cohorts):
    """One line that lists every modality with its number of images and its intensity type."""
    return ", ".join(f"{m} ({len(c)} images, treated as {c[0].kind.upper()})" for m, c in cohorts.items())


def find_cohorts(root, modalities=None, modality_types=None):
    """Map each modality folder under ``root`` to its list of subjects."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Data folder not found: {root}")
    modality_types = modality_types or {}
    for name, kind in modality_types.items():
        if kind not in ("ct", "mri"):
            raise ValueError(f"Modality type for {name} must be ct or mri, got {kind}")

    found = sorted(p.name for p in root.iterdir() if (p / "images").is_dir())
    modalities = list(modalities or found)
    missing = set(modalities) - set(found)
    if missing:
        raise ValueError(f"Modalities {sorted(missing)} not found in {root} (found {found})")

    cohorts = {}
    for name in modalities:
        kind = modality_types.get(name)
        if kind is None:
            kind = modality_kind(name)
            if kind == "mri" and "ct" in name.lower():
                print(f"Note: '{name}' is treated as MRI. If it holds CT images in Hounsfield units, "
                      f"add --modality-type {name}=ct.", flush=True)
        cohorts[name] = _find_subjects(root / name, name, kind)
    return cohorts


def _find_subjects(folder, modality, kind):
    images = sorted(p for p in (folder / "images").iterdir() if p.name.endswith(SUFFIXES))
    if not images:
        raise ValueError(f"No images in {folder / 'images'}")
    if len({stem(p) for p in images}) != len(images):
        raise ValueError(f"Duplicate file names in {folder / 'images'}")
    segs = {stem(p): str(p) for p in (folder / "segmentations").glob("*") if p.name.endswith(SUFFIXES)}
    unused = sorted(set(segs) - {stem(p) for p in images})
    if unused:
        print(f"Note: {len(unused)} files in {folder / 'segmentations'} have no image with the same name "
              f"and are ignored, e.g. {Path(segs[unused[0]]).name}", flush=True)
    return [Subject(modality, kind, str(p), segs.get(stem(p))) for p in images]


def read_image(path):
    return itk.imread(str(path), itk.F)


def read_labels(path, labels=None):
    """Label map as uint8. IDs outside ``labels`` (if given) become background."""
    image = itk.imread(str(path))
    values = itk.array_from_image(image)
    if labels is not None:
        values = np.where(np.isin(values, labels), values, 0)
    return _label_image(values, image, path)


def read_grid(path):
    """Grid of an image file, without reading its voxels."""
    reader = itk.ImageFileReader[itk.Image[itk.F, 3]].New(FileName=str(path))
    reader.UpdateOutputInformation()
    return Grid.of(reader.GetOutput())


def reorient(image):
    """Reorient to ITK's RAS orientation."""
    ras = itk.ITKCommonBasePython.itkSpatialOrientationEnums.ValidCoordinateOrientations_ITK_COORDINATE_ORIENTATION_RAS
    return itk.orient_image_filter(image, desired_coordinate_orientation=ras, use_image_direction=True)


def check_prepared(cohorts):
    """Require every image and segmentation to lie on one shared grid, and return that grid."""
    subjects = [s for c in cohorts.values() for s in c]
    reference = read_grid(subjects[0].image)
    for s in subjects:
        for path in (s.image, s.seg):
            if path and not read_grid(path).matches(reference):
                raise ValueError(f"{path} is not on the shared grid. Run uniatlas-prepare first.")
    return reference


def prepare_dataset(input_dir, output_dir, *, modality_types=None, crop_labels=None, margin_mm=10.0,
                    center="none", spacing=None):
    """Write every image and segmentation of ``input_dir`` onto one shared grid."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output folder is not empty: {output_dir}")
    if center not in CENTER_MODES:
        raise ValueError(f"center must be one of {CENTER_MODES}, got {center!r}")
    cohorts = find_cohorts(input_dir, modality_types=modality_types)
    subjects = [s for c in cohorts.values() for s in c]
    print(f"Preparing {describe(cohorts)}", flush=True)

    def load(subject):
        return load_subject(subject, crop_labels, margin_mm, center)

    target = shared_grid([Grid.of(load(s)[0]) for s in subjects], spacing)
    reference = target.image()
    print(f"Shared grid: size {target.size.tolist()}, spacing {target.spacing.tolist()}, "
          f"origin {target.origin.tolist()}", flush=True)

    for s in subjects:
        image, seg = load(s)
        name = f"{stem(s.image)}.nii.gz"
        background = background_value(image, s.kind)
        resampled = _resample(image, reference, default=background)
        if not np.any(itk.array_from_image(resampled) != background):
            raise ValueError(f"{s.image} does not overlap the shared grid")
        _write(resampled, output_dir / s.modality / "images" / name)
        if seg is not None:
            labels = itk.array_from_image(_resample(seg, reference, nearest=True))
            _write(_label_image(labels, reference, s.seg), output_dir / s.modality / "segmentations" / name)

    summary = dict(
        input_dir=str(Path(input_dir).resolve()),
        grid=target.to_dict(),
        crop_labels=crop_labels,
        margin_mm=margin_mm,
        center=center,
        subjects={name: len(c) for name, c in cohorts.items()},
    )
    (output_dir / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_subject(subject, crop_labels=None, margin_mm=10.0, center="none"):
    """Reorient an image and its segmentation, then optionally crop and recenter them."""
    image = reorient(read_image(subject.image))
    seg = None
    if subject.seg:
        seg = _resample(reorient(itk.imread(subject.seg, itk.SS)), image, nearest=True)
    if (crop_labels or center == "organ") and seg is None:
        raise ValueError(f"Cropping and organ centering need a segmentation for {subject.image}")

    if crop_labels:
        image, seg = _crop_to_labels(image, seg, crop_labels, margin_mm, subject.seg)
    if center != "none":
        _center(image, seg, center, crop_labels, subject.seg)
    return image, seg


def _crop_to_labels(image, seg, labels, margin_mm, seg_path):
    """Crop image and segmentation to the bounding box of ``labels`` plus a margin."""
    values = itk.array_from_image(seg)
    coords = np.argwhere(np.isin(values, labels))
    if not len(coords):
        raise ValueError(f"Labels {labels} not found in {seg_path}")
    grid = Grid.of(image)
    margin = np.ceil(margin_mm / grid.spacing[::-1]).astype(int)
    start = np.maximum(coords.min(0) - margin, 0)
    stop = np.minimum(coords.max(0) + margin + 1, values.shape)
    box = tuple(slice(a, b) for a, b in zip(start, stop, strict=True))
    origin = grid.physical(start[::-1])
    return _crop(image, box, origin), _crop(seg, box, origin)


def _center(image, seg, center, labels, seg_path):
    """Move the center of the labeled box ("organ") or of the image ("image") to the origin.

    The organ box covers ``labels``, or all labels if none are given.
    """
    grid = Grid.of(image)
    if center == "organ":
        values = itk.array_from_image(seg)
        coords = np.argwhere(np.isin(values, labels) if labels else values > 0)
        if not len(coords):
            raise ValueError(f"No labels to center on in {seg_path}")
        index = ((coords.min(0) + coords.max(0)) / 2)[::-1]
    else:
        index = (grid.size - 1) / 2
    origin = (grid.origin - grid.physical(index)).tolist()
    image.SetOrigin(origin)
    if seg is not None:
        seg.SetOrigin(origin)


def shared_grid(grids, spacing=None):
    """Keep a grid that all images already share, otherwise make one that covers all images.

    The spacing defaults to the per-axis median, and the size is rounded up to a
    multiple of 16 voxels.
    """
    first = grids[0]
    same_spacing = spacing is None or np.allclose(spacing, first.spacing)
    if same_spacing and all(g.matches(first) for g in grids[1:]):
        return first

    if spacing is None:
        spacing = np.clip(np.median([g.spacing for g in grids], axis=0), 0.2, None)
    spacing = np.asarray(spacing, dtype=float)
    corners = [g.physical(np.asarray(c) * (g.size - 1)) for g in grids for c in np.ndindex(2, 2, 2)]
    low, high = np.min(corners, axis=0), np.max(corners, axis=0)
    size = np.ceil((high - low) / spacing).astype(int) + 1
    size = np.maximum(16 * np.ceil(size / 16).astype(int), 16)
    # Along axes that point backwards, the origin is at the high end.
    origin = low.copy()
    flipped = np.diag(first.direction) < 0
    origin[flipped] = low[flipped] + spacing[flipped] * (size[flipped] - 1)
    return Grid(size, spacing, origin, first.direction)


def background_value(image, kind):
    """Value for voxels outside the image: air (-1000 HU) for CT, 0 for MRI and for CT already in [0, 1]."""
    if kind != "ct":
        return 0.0
    low, high = itk.image_intensity_min_max(image)
    return 0.0 if low >= -0.1 and high <= 1.1 else -1000.0


def _resample(image, reference, nearest=False, default=0.0):
    """Linear resampling for images, nearest-neighbor with background 0 for label maps."""
    if nearest:
        interpolator, default = itk.NearestNeighborInterpolateImageFunction.New(image), 0
    else:
        interpolator = itk.LinearInterpolateImageFunction.New(image)
    return itk.resample_image_filter(
        image,
        transform=itk.IdentityTransform[itk.D, 3].New(),
        interpolator=interpolator,
        use_reference_image=True,
        reference_image=reference,
        default_pixel_value=default,
    )


def _crop(image, box, origin):
    cropped = itk.image_from_array(np.ascontiguousarray(itk.array_from_image(image)[box]))
    cropped.SetSpacing(image.GetSpacing())
    cropped.SetDirection(image.GetDirection())
    cropped.SetOrigin([float(x) for x in origin])
    return cropped


def _label_image(values, reference, path):
    """uint8 label image with the grid of ``reference``."""
    if values.min() < 0 or values.max() > 255:
        raise ValueError(f"{path}: label IDs must be in [0, 255]")
    image = itk.image_from_array(values.astype(np.uint8))
    image.CopyInformation(reference)
    return image


def _write(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    itk.imwrite(image, str(path))
