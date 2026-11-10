from dataclasses import dataclass

MODELS = ("multigradicon", "unigradicon")
AGGREGATIONS = ("mean", "median", "trimmed-mean")
SIMILARITIES = ("lncc", "lncc2", "mind")


@dataclass
class AtlasConfig:
    model: str = "multigradicon"
    weights: str | None = None
    iterations: int = 6
    io_steps: int = 0
    io_lr: float = 2e-5
    similarity: str = "lncc2"
    sigma: float = 5
    seg_guidance: bool = False
    seg_weight: float = 10.0
    labels: list[int] | None = None
    save_segmentations: bool = False
    sharpen: bool = False
    aggregation: str = "mean"
    trim: float = 0.1
    svf_steps: int = 50
    svf_lr: float = 0.5
    svf_tol: float = 1e-4
    exp_steps: int = 7
