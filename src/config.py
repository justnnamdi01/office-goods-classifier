from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    data_dir: Path = Path(__file__).resolve().parents[1] / "data" / "raw"
    splits_dir: Path = Path(__file__).resolve().parents[1] / "data" / "splits"
    processed_dir: Path = Path(__file__).resolve().parents[1] / "data" / "processed"
    models_dir: Path = Path(__file__).resolve().parents[1] / "models"
    run_name: str = "resnet50_office_goods"

    # Training
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 4
    epochs: int = 15
    base_lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05

    # Model
    model_name: str = "resnet50"
    pretrained: bool = True
    freeze_backbone_until_epoch: int = 1

    # Augmentation / input
    image_size: int = 224
    color_jitter: float = 0.2
    mixup_alpha: float = 0.0  # set >0 to enable mixup
    cutmix_alpha: float = 0.0  # set >0 to enable cutmix

    # Logging / eval
    log_dir: Path = Path(__file__).resolve().parents[1] / "runs"
    val_every_n_steps: int = 200
    checkpoint_every_epoch: bool = True


def ensure_dirs(cfg: TrainConfig) -> None:
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.splits_dir.mkdir(parents=True, exist_ok=True)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)


