import argparse
from dataclasses import fields

from .config import AGGREGATIONS, MODELS, SIMILARITIES, AtlasConfig

PREPARE_EXAMPLES = """\
examples:
  # Full abdominal scans: center each image, resample to a 2 mm grid
  uniatlas-prepare --input dataset/abdomen --output prepared/abdomen \\
      --center image --spacing 2 2 2

  # A single organ: crop to label 3 and center it
  uniatlas-prepare --input dataset/kidney --output prepared/kidney \\
      --crop-labels 3 --center organ --spacing 2 2 2

  # Images that are already aligned (e.g. brain MRI in MNI space): keep their positions
  uniatlas-prepare --input dataset/brain --output prepared/brain
"""

BUILD_EXAMPLES = """\
examples:
  # Multimodal CT and MRI atlases
  uniatlas-build --data prepared/kidney --output atlases/kidney

  # With instance optimization and segmentation guidance
  uniatlas-build --data prepared/kidney --output atlases/kidney_io_seg \\
      --labels 3 --io-steps 50 --seg-guidance

  # A monomodal CT atlas
  uniatlas-build --data prepared/kidney --output atlases/kidney_ct --modalities ct
"""

MODALITY_TYPE_HELP = (
    "Intensity type of a modality folder (repeatable). Default: ct if the name has 'ct' as a separate word "
    "(ct, ct_arterial, abdomen-ct), else mri."
)


def prepare_main(argv=None):
    """Reorient a dataset to RAS and resample it onto one grid shared by all modalities.

    Images can first be cropped around labeled structures and centered at the origin.
    """
    p = _parser("uniatlas-prepare", prepare_main.__doc__, PREPARE_EXAMPLES)
    p.add_argument("--input", required=True,
                   help="Dataset folder with MODALITY/images and optional MODALITY/segmentations.")
    p.add_argument("--output", required=True,
                   help="New or empty output folder.")
    p.add_argument("--crop-labels", type=int, nargs="+",
                   help="Crop each image to the bounding box of these labels.")
    p.add_argument("--margin-mm", type=float, default=10.0,
                   help="Margin around the cropped box (default: 10).")
    p.add_argument("--center", choices=["none", "organ", "image"], default="none",
                   help="Move the labeled region's box center (organ) or the image center to the origin.")
    p.add_argument("--spacing", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="Grid spacing in mm. Default: per-axis median of the inputs.")
    p.add_argument("--modality-type", action="append", metavar="NAME=ct|mri",
                   help=MODALITY_TYPE_HELP)
    args = p.parse_args(argv)
    modality_types = _parse_modality_types(args.modality_type, p)

    from .data import prepare_dataset

    prepare_dataset(
        args.input,
        args.output,
        modality_types=modality_types,
        crop_labels=args.crop_labels,
        margin_mm=args.margin_mm,
        center=args.center,
        spacing=args.spacing,
    )


def build_main(argv=None):
    """Build one atlas per modality with uniAtlas. All atlases share one coordinate system."""
    defaults = AtlasConfig()
    p = _parser("uniatlas-build", build_main.__doc__, BUILD_EXAMPLES)
    p.add_argument("--data", required=True,
                   help="Prepared dataset folder (see uniatlas-prepare).")
    p.add_argument("--output", required=True,
                   help="New or empty output folder.")
    p.add_argument("--resume", action="store_true",
                   help="Continue a stopped build in its output folder, after its last finished iteration.")
    p.add_argument("--modalities", nargs="+",
                   help="Modality folders to use. Default: all. Give one to build a monomodal atlas.")
    p.add_argument("--labels", type=int, nargs="+",
                   help="Label IDs to use. Other labels are ignored.")
    p.add_argument("--io-steps", type=int, default=defaults.io_steps,
                   help="Instance-optimization steps per registration, from iteration 2 on. 50 works well.")
    p.add_argument("--seg-guidance", action="store_true",
                   help="Add a Dice loss between subject and atlas segmentations to IO (needs segmentations).")
    p.add_argument("--save-segmentations", action="store_true",
                   help="Also build atlas segmentations, for every modality whose images all have segmentations.")
    p.add_argument("--iterations", type=int, default=defaults.iterations,
                   help=f"Atlas updates (default: {defaults.iterations}).")
    p.add_argument("--gpus",
                   help="CUDA devices, e.g. 0,1,2,3 or 'all'. More than one runs registrations in parallel.")
    p.add_argument("--modality-type", action="append", metavar="NAME=ct|mri",
                   help=MODALITY_TYPE_HELP)
    p.add_argument("--model", choices=MODELS, default=defaults.model,
                   help=f"Registration model (default: {defaults.model}).")
    p.add_argument("--weights",
                   help="Checkpoint path. Default: the official weights, downloaded on first use.")

    advanced = p.add_argument_group("advanced")
    advanced.add_argument("--aggregation", choices=AGGREGATIONS, default=defaults.aggregation,
                          help=f"Voxelwise atlas estimate from the warped images (default: {defaults.aggregation}).")
    advanced.add_argument("--trim", type=float, default=defaults.trim,
                          help="For trimmed-mean: fraction of values dropped at each end, in [0, 0.5).")
    advanced.add_argument("--sharpen", action="store_true",
                          help="Laplacian-sharpen the atlases after every iteration.")
    advanced.add_argument("--io-lr", type=float, default=defaults.io_lr,
                          help="IO learning rate.")
    advanced.add_argument("--seg-weight", type=float, default=defaults.seg_weight,
                          help="Weight of the Dice loss with --seg-guidance.")
    advanced.add_argument("--similarity", choices=SIMILARITIES, default=defaults.similarity,
                          help="IO image similarity (lncc2 = squared LNCC).")
    advanced.add_argument("--sigma", type=float, default=defaults.sigma,
                          help="LNCC Gaussian scale.")
    advanced.add_argument("--svf-steps", type=int, default=defaults.svf_steps,
                          help="Max steps of the SVF fit.")
    advanced.add_argument("--svf-lr", type=float, default=defaults.svf_lr,
                          help="SVF fit learning rate.")
    args = p.parse_args(argv)
    modality_types = _parse_modality_types(args.modality_type, p)
    gpus = _parse_gpus(args.gpus, p)

    # Every atlas option has the same name as its AtlasConfig field.
    config_names = {f.name for f in fields(AtlasConfig)}
    cfg = AtlasConfig(**{name: value for name, value in vars(args).items() if name in config_names})

    from .atlas import build_atlas

    build_atlas(
        args.data,
        args.output,
        cfg,
        modalities=args.modalities,
        modality_types=modality_types,
        gpus=gpus,
        resume=args.resume,
    )


def _parser(prog, doc, examples):
    return argparse.ArgumentParser(
        prog=prog,
        description=doc,
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def _parse_modality_types(values, parser):
    types = {}
    for value in values or []:
        name, _, kind = value.partition("=")
        if not name or kind not in ("ct", "mri"):
            parser.error(f"--modality-type expects NAME=ct or NAME=mri, got {value!r}")
        types[name] = kind
    return types


def _parse_gpus(value, parser):
    if value is None:
        return None
    if value == "all":
        import torch

        return list(range(torch.cuda.device_count()))
    try:
        return [int(x) for x in value.split(",")]
    except ValueError:
        parser.error(f"--gpus expects device numbers such as 0,1,2 or 'all', got {value!r}")
