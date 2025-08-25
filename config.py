
from dataclasses import dataclass

@dataclass
class Config:
    # Model parameters
    model_path: str = "cointegrated/rubert-tiny2"
    n_classes: int = 2
    lr: float = 2e-5
    epochs: int = 2
    max_len: int = 512

    # Data parameters
    df_part: float = 0.1  # часть датасета для использования
    random_state: int = 42
    num_workers: int = 2

    # Batch sizes
    batch_size: dict = None

    def __post_init__(self):
        if self.batch_size is None:
            self.batch_size = {
                'train': 50,
                'valid': 50,
                'test': 40,
                'predict': 16
            }
