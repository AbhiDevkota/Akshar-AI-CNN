"""Default training configuration.

Kept as a dataclass (not a YAML file) while there is only one baseline
experiment. Every value is also a CLI flag in train.py, and the resolved
config is saved inside each checkpoint / metrics.json so a run can be
reproduced.
"""

from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    manifest: str = "data/manifest.csv"
    output_dir: str = "runs/exp1"
    image_size: int = 64
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    seed: int = 42
    num_workers: int = 0
    # "auto" picks CUDA when available, otherwise CPU.
    device: str = "auto"
    # Mild rotation/shift augmentation for the training split only.
    augment: bool = True

    def to_dict(self) -> dict:
        return asdict(self)
