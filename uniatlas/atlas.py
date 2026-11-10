import contextlib
import io
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, replace
from multiprocessing.connection import wait
from pathlib import Path

import itk
import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm
from unigradicon import preprocess

from .config import AGGREGATIONS, MODELS, AtlasConfig
from .data import background_value, check_prepared, describe, find_cohorts, read_image, read_labels
from .registration import default_weights, load_model, network_spacing, subject_velocity
from .svf import itk_transform, warp_image


def build_atlas(data_dir, output_dir, cfg=None, *, modalities=None, modality_types=None, gpus=None, resume=False):
    """Build one atlas per modality and return the atlas paths.

    ``modalities`` selects the modality folders (default: all). ``gpus`` lists
    CUDA devices. With more than one, registrations run in parallel. ``resume``
    continues a stopped build in ``output_dir`` after its last finished iteration.
    """
    start = time.time()
    cfg = _check_config(cfg or AtlasConfig())
    gpus = _check_gpus(gpus)
    cohorts = find_cohorts(data_dir, modalities, modality_types)
    labeled = _labeled_modalities(cohorts, cfg)
    grid = check_prepared(cohorts)
    _check_ct_intensities(cohorts)

    output_dir = Path(output_dir)
    config_file = output_dir / "config.json"
    resume = resume and config_file.is_file()
    if not resume and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output folder is not empty: {output_dir}. To continue a stopped build, add --resume.")
    labels = _read_segmentations(cohorts, labeled, cfg)
    if cfg.weights is None:
        cfg = replace(cfg, weights=default_weights(cfg.model))  # before any worker starts

    settings = json.loads(json.dumps(dict(
        data_dir=str(Path(data_dir).resolve()),
        modalities={m: dict(kind=c[0].kind, images=[s.image for s in c]) for m, c in cohorts.items()},
        grid=grid.to_dict(),
        gpus=gpus,
        **asdict(cfg),
    )))
    if resume:
        _check_same_settings(json.loads(config_file.read_text()), settings, config_file)
    for m in cohorts:
        (output_dir / m / "iterations").mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Building {'multimodal' if len(cohorts) > 1 else 'monomodal'} atlas for {describe(cohorts)}", flush=True)

    outputs = _Builder(cohorts, cfg, output_dir, gpus, labels).run()
    print(f"Done in {(time.time() - start) / 60:.1f} min. Atlases: "
          + ", ".join(str(p) for p in outputs.values()), flush=True)
    return outputs


class _Builder:
    """Holds the atlases of all modalities while they are built."""

    def __init__(self, cohorts, cfg, output_dir, gpus, labels):
        self.cohorts = cohorts
        self.cfg = cfg
        self.output_dir = output_dir
        self.gpus = gpus
        self.device = f"cuda:{gpus[0]}" if gpus else "cpu"
        self.labels = labels
        self.jobs = list(enumerate(s for c in cohorts.values() for s in c))
        self.reference = read_image(self.jobs[0][1].image)
        self.label_ids = np.array(sorted({0, *cfg.labels}), dtype=np.uint8) if cfg.labels else None
        self.atlases = {}
        self.atlas_segs = {}

    def run(self):
        done = max((t for t in range(self.cfg.iterations + 1) if self.saved(t)), default=None)
        if done is None:
            # The initial atlases are the voxelwise mean of the unaligned images.
            for m, subjects in self.cohorts.items():
                images = (itk.array_from_image(read_image(s.image)) for s in subjects)
                labels = [itk.array_from_image(x) for x in self.labels.get(m, [])]
                self.update(m, 0, aggregate(images, self.cfg.aggregation, self.cfg.trim), labels)
            done = 0
        else:
            print(f"Resuming after iteration {done}", flush=True)
            for m in self.cohorts:
                self.atlases[m] = read_image(self.file(m, "atlas", done))
                if m in self.labels:
                    self.atlas_segs[m] = read_labels(self.file(m, "segmentation", done))

        if len(self.gpus) > 1:
            print(f"Loading weights from {self.cfg.weights} on each GPU", flush=True)
            net = None
        else:
            net = load_model(self.cfg, self.device)

        for t in range(done + 1, self.cfg.iterations + 1):
            # IO is skipped in the first iteration because the initial atlas is too blurry.
            io_steps = self.cfg.io_steps if t > 1 else 0
            print(f"Iteration {t}/{self.cfg.iterations} (IO steps: {io_steps})", flush=True)
            if net is not None:
                velocities = self.register_serial(net, io_steps)
            else:
                velocities = self.register_parallel(t, io_steps)
            center = mean_velocity(velocities).to(self.device)
            with _progress(len(self.jobs), "  warping") as progress:
                for m in self.cohorts:
                    self.warp_and_update(m, t, velocities[m], center, progress)
            del velocities
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self.save()

    def file(self, m, kind, t):
        return self.output_dir / m / "iterations" / f"{kind}_{t}.nrrd"

    def saved(self, t):
        """Whether the atlases of iteration ``t`` are all on disk."""
        files = [self.file(m, "atlas", t) for m in self.cohorts]
        files += [self.file(m, "segmentation", t) for m in self.labels]
        return all(file.is_file() for file in files)

    def update(self, m, t, image, labels):
        """Set the atlas of modality ``m`` to ``image``, vote its segmentation from ``labels``, and save both."""
        atlas = _as_image(image, self.reference)
        if self.cfg.sharpen and t > 0:
            atlas = itk.laplacian_sharpening_image_filter(atlas)
        self.atlases[m] = atlas
        _write(atlas, self.file(m, "atlas", t))
        if m in self.labels:
            self.atlas_segs[m] = _as_image(vote(labels, self.label_ids), self.reference)
            _write(self.atlas_segs[m], self.file(m, "segmentation", t))

    def warp_and_update(self, m, t, velocities, center, progress):
        spacing = network_spacing(self.reference, center.shape[2:])
        images, labels = Aggregate(self.cfg.aggregation, self.cfg.trim), []
        for i, s in enumerate(self.cohorts[m]):
            image = read_image(s.image)
            transform = itk_transform(velocities[i].to(self.device) - center, spacing, image, self.cfg.exp_steps)
            images.add(warp_image(image, transform, default=background_value(image, s.kind)))
            if m in self.labels:
                labels.append(warp_image(self.labels[m][i], transform, nearest=True))
            progress.update()
        self.update(m, t, images.result(), labels)

    def register_serial(self, net, io_steps):
        atlases = {m: preprocess(self.atlases[m], modality=c[0].kind) for m, c in self.cohorts.items()}
        atlas_segs = self.atlas_segs if self.cfg.seg_guidance else None
        velocities = {m: [] for m in self.cohorts}
        with _progress(len(self.jobs), "  registering") as progress:
            for _, s in self.jobs:
                velocities[s.modality].append(_register(net, s, atlases, atlas_segs, self.cfg, io_steps))
                progress.update()
        return velocities

    def register_parallel(self, t, io_steps):
        """Split the images across GPUs. Each worker loads its own copy of the network."""
        atlas_files = {
            m: (c[0].kind, str(self.file(m, "atlas", t - 1)),
                str(self.file(m, "segmentation", t - 1)) if self.cfg.seg_guidance else None)
            for m, c in self.cohorts.items()
        }
        tmp_dir = self.output_dir / "tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)  # left behind if a build was killed
        tmp_dir.mkdir()
        context = mp.get_context("spawn")
        workers = []
        for rank, gpu in enumerate(self.gpus):
            chunk = self.jobs[rank::len(self.gpus)]
            if chunk:
                args = (gpu, chunk, atlas_files, self.cfg, io_steps, str(tmp_dir))
                workers.append((gpu, context.Process(target=_worker, args=args)))
        try:
            for _, process in workers:
                process.start()
            with _progress(len(self.jobs), "  registering") as progress:
                _wait_for(workers, tmp_dir, progress)
            velocities = {m: [] for m in self.cohorts}
            for index, s in self.jobs:
                velocities[s.modality].append(torch.load(tmp_dir / f"{index}.pt", weights_only=True))
            return velocities
        finally:
            for _, process in workers:
                if process.is_alive():
                    process.terminate()
                    process.join()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def save(self):
        outputs = {}
        for m in self.cohorts:
            outputs[m] = self.output_dir / m / "atlas.nrrd"
            _write(self.atlases[m], outputs[m])
            if m in self.labels:
                _write(self.atlas_segs[m], self.output_dir / m / "segmentation.nrrd")
        return outputs


def _register(net, subject, atlases, atlas_segs, cfg, io_steps):
    seg = read_labels(subject.seg, cfg.labels) if cfg.seg_guidance else None
    return subject_velocity(net, read_image(subject.image), subject.kind, atlases, cfg, io_steps, seg, atlas_segs)


def _worker(gpu, jobs, atlas_files, cfg, io_steps, tmp_dir):
    """Register ``jobs`` on one GPU. Stops when the build that started it is gone, for example after ``kill``."""
    parent = os.getppid()
    device = f"cuda:{gpu}"
    torch.cuda.set_device(device)
    with contextlib.redirect_stdout(io.StringIO()):
        net = load_model(cfg, device)
    atlases = {m: preprocess(read_image(image), modality=kind) for m, (kind, image, _) in atlas_files.items()}
    atlas_segs = {m: read_labels(seg) for m, (_, _, seg) in atlas_files.items()} if cfg.seg_guidance else None
    for index, subject in jobs:
        velocity = _register(net, subject, atlases, atlas_segs, cfg, io_steps)
        if os.getppid() != parent:
            return
        torch.save(velocity, Path(tmp_dir) / f"{index}.pt")


def _wait_for(workers, tmp_dir, progress):
    """Wait for the workers and count their saved velocities. Raise as soon as one fails."""
    running = list(workers)
    while running:
        wait([process.sentinel for _, process in running], timeout=1)
        progress.update(len(list(Path(tmp_dir).glob("*.pt"))) - progress.n)
        codes = [process.exitcode for _, process in running]  # read once, a worker can exit at any moment
        for (gpu, _), code in zip(running, codes, strict=True):
            if code:
                raise RuntimeError(f"The registration worker on GPU {gpu} failed with exit code {code}. "
                                   "Its error message is printed above.")
        running = [worker for worker, code in zip(running, codes, strict=True) if code is None]


def _progress(total, description):
    """Progress bar with a time estimate."""
    return tqdm(total=total, desc=description, unit="image", dynamic_ncols=True, smoothing=0,
                mininterval=0.1 if sys.stderr.isatty() else 30)


def _write(image, path):
    """Write through a temporary file, so that a file that exists is complete."""
    partial = path.with_name(f"partial_{path.name}")
    itk.imwrite(image, str(partial))
    os.replace(partial, path)


def _check_config(cfg):
    if cfg.model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {cfg.model!r}")
    if cfg.aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {cfg.aggregation!r}")
    if not 0 <= cfg.trim < 0.5:
        raise ValueError(f"trim must be in [0, 0.5), got {cfg.trim}")
    if cfg.labels and not all(1 <= label <= 255 for label in cfg.labels):
        raise ValueError(f"labels must be between 1 and 255, got {cfg.labels}")
    if cfg.labels and not (cfg.seg_guidance or cfg.save_segmentations):
        print("Note: --labels has no effect without --seg-guidance or --save-segmentations, "
              "because the segmentations are not used.", flush=True)
    if cfg.seg_guidance and not cfg.io_steps:
        print("Note: --seg-guidance only affects registration together with --io-steps. "
              "Without it, segmentations are only used for the atlas segmentations.", flush=True)
    if cfg.weights is not None:
        if not Path(cfg.weights).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {cfg.weights}")
        cfg = replace(cfg, weights=str(Path(cfg.weights).resolve()))
    return cfg


def _check_same_settings(old, new, config_file):
    changed = sorted(key for key in new if key not in ("iterations", "gpus") and old.get(key) != new[key])
    if changed:
        raise ValueError(f"--resume needs the settings of the stopped build ({config_file}), "
                         f"but these differ: {', '.join(changed)}")


def _check_gpus(gpus):
    """Default to the first GPU, or to the CPU without one, and require every listed GPU to exist."""
    available = torch.cuda.device_count()
    if gpus is None:
        return [0] if available else []
    repeated = sorted({gpu for gpu in gpus if gpus.count(gpu) > 1})
    if repeated:
        raise ValueError(f"GPUs {repeated} are listed more than once.")
    missing = [gpu for gpu in gpus if not 0 <= gpu < available]
    if missing:
        raise ValueError(f"GPUs {missing} not found. This machine has {available} CUDA devices.")
    return list(gpus)


def _labeled_modalities(cohorts, cfg):
    """Modalities that get an atlas segmentation: those whose images all have segmentations."""
    if not (cfg.seg_guidance or cfg.save_segmentations):
        return []
    labeled = [m for m, c in cohorts.items() if all(s.seg for s in c)]
    if cfg.seg_guidance and len(labeled) < len(cohorts):
        missing = [s.image for c in cohorts.values() for s in c if s.seg is None]
        raise ValueError(f"--seg-guidance needs a segmentation for every image, missing for {missing[:3]}")
    if not labeled:
        raise ValueError("--save-segmentations needs a segmentation for every image of at least one modality")
    unlabeled = [m for m in cohorts if m not in labeled]
    if unlabeled:
        print(f"No atlas segmentation for {', '.join(unlabeled)}: not every image has a segmentation", flush=True)
    return labeled


def _read_segmentations(cohorts, labeled, cfg):
    """Label maps of the modalities in ``labeled``. With segmentation guidance, each one must have a label."""
    labels = {m: [read_labels(s.seg, cfg.labels) for s in cohorts[m]] for m in labeled}
    if cfg.seg_guidance:
        empty = [s.seg for m in labeled for s, x in zip(cohorts[m], labels[m], strict=True)
                 if not itk.array_view_from_image(x).any()]
        if empty:
            wanted = f"one of the labels {cfg.labels}" if cfg.labels else "a label"
            raise ValueError(f"--seg-guidance needs {wanted} in every segmentation. "
                             f"{len(empty)} have none, for example {empty[0]}")
    return labels


def _check_ct_intensities(cohorts):
    for m, subjects in cohorts.items():
        low, high = itk.image_intensity_min_max(read_image(subjects[0].image))
        if subjects[0].kind == "ct" and high - low < 10:
            raise ValueError(
                f"'{m}' is treated as CT, but {subjects[0].image} has intensities in [{low:.2f}, {high:.2f}]. "
                f"CT must be in Hounsfield units. For other intensity scales use --modality-type {m}=mri."
            )


def _as_image(array, reference):
    image = itk.image_from_array(array)
    image.CopyInformation(reference)
    return image


def mean_velocity(velocities):
    """Mean over the modalities of each modality's mean velocity."""
    means = [sum(vs) / len(vs) for vs in velocities.values()]
    return sum(means) / len(means)


class Aggregate:
    """Voxelwise mean, median or trimmed mean of arrays added one at a time. The mean keeps only a running sum."""

    def __init__(self, method="mean", trim=0.1):
        self.method = method
        self.trim = trim
        self.arrays = []
        self.total = None
        self.count = 0
        self.dtype = None

    def add(self, array):
        self.count += 1
        self.dtype = array.dtype
        if self.method != "mean":
            self.arrays.append(array)
        elif self.total is None:
            self.total = array.copy()
        else:
            self.total += array

    def result(self):
        if self.method == "mean":
            return (self.total / self.count).astype(self.dtype)
        stack = np.stack(self.arrays)
        if self.method == "median":
            return np.median(stack, axis=0).astype(self.dtype)
        k = int(self.trim * len(stack))
        return np.sort(stack, axis=0)[k : len(stack) - k].mean(axis=0).astype(self.dtype)


def aggregate(arrays, method="mean", trim=0.1):
    """Voxelwise mean, median or trimmed mean of a list (or any iterable) of arrays."""
    total = Aggregate(method, trim)
    for array in arrays:
        total.add(array)
    return total.result()


def vote(stack, label_ids=None):
    """Voxelwise plurality vote over a [N, ...] stack of label maps. A tie goes to the label listed first."""
    stack = np.asarray(stack)
    if label_ids is None:
        label_ids = np.unique(stack)
    winner = np.zeros(stack.shape[1:], dtype=np.uint8)
    most = np.full(stack.shape[1:], -1, dtype=np.int32)
    for label in label_ids:
        count = np.count_nonzero(stack == label, axis=0)
        ahead = count > most
        winner[ahead] = label
        most[ahead] = count[ahead]
    return winner
