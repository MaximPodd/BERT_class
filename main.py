
import warnings
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from clearml import Task

from config import Config
from BERT import BertClassifier
from datamodule import BertDataModule

# Подавление предупреждений
warnings.filterwarnings("ignore")


class ClearMLWrapper:
    """
    Простая обёртка для логирования гиперпараметров и метрик в ClearML.
    Используем базовый clearml без интеграции с Lightning.
    """
    def __init__(self, task: Task):
        self.task = task
        self.logger = task.get_logger()

    def log_hyperparams(self, params: dict):
        for k, v in params.items():
            self.task.connect({k: v})

    def log_metric(self, name: str, value: float, step: int):
        self.logger.report_scalar(title=name, series=name, value=value, iteration=step)


def main():
    # Конфигурация
    cfg = Config(
        model_path="cointegrated/rubert-tiny2",
        batch_size={'train': 8, 'valid': 16, 'test': 16, 'predict': 16}
    )

    # Инициализация DataModule
    datamodule = BertDataModule(cfg)
    datamodule.prepare_data()
    datamodule.setup(stage="fit")

    # Определяем количество классов
    cfg.n_classes = len(datamodule.le.classes_)
    print(f"Количество классов: {cfg.n_classes}")

    # Инициализация модели
    model = BertClassifier(
        model_path=cfg.model_path,
        n_classes=cfg.n_classes,
        lr=cfg.lr,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size['train'],
        max_len=cfg.max_len
    )

    # Инициализация ClearML задачи
    task = Task.init(
        project_name="BERT-News-Classification",
        task_name="Training-RuBERT",
        reuse_last_task_id=False
    )

    # Обёртка для логирования
    clearml_logger = ClearMLWrapper(task)
    clearml_logger.log_hyperparams(vars(cfg))

    # Колбэки
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath='checkpoints/',
        filename='bert-best',
        save_top_k=1,
        mode='min'
    )

    # Тренер
    trainer = Trainer(
        max_epochs=cfg.epochs,
        callbacks=[checkpoint_callback],
        accelerator="auto",
        devices="auto",
        log_every_n_steps=10
    )

    # Monkey patching для логирования метрик в ClearML через Lightning
    original_log = model.log

    def new_log(name, value, **kwargs):
        original_log(name, value, **kwargs)
        step = kwargs.get("step", model.global_step)
        clearml_logger.log_metric(name, value, step)

    model.log = new_log

    # Тренировка
    print("Начало обучения...")
    trainer.fit(model, datamodule=datamodule)
    print("Обучение завершено!")


if __name__ == "__main__":
    main()


