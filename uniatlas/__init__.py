__version__ = "1.0.0"
__all__ = ["AtlasConfig", "build_atlas", "prepare_dataset"]


def __getattr__(name):
    # Loaded on first use, so that importing the package does not import torch and ITK.
    if name == "AtlasConfig":
        from .config import AtlasConfig

        return AtlasConfig
    if name == "build_atlas":
        from .atlas import build_atlas

        return build_atlas
    if name == "prepare_dataset":
        from .data import prepare_dataset

        return prepare_dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
