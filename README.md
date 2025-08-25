# BERT News Classification with PyTorch Lightning

Проект реализует классификацию новостей на русском языке с использованием модели **RuBERT (BERT)** и фреймворка **PyTorch Lightning**.  
Для удобного логирования экспериментов используется **ClearML**.

---

## Особенности проекта

- Классификация текстов с использованием HuggingFace Transformers (`AutoModelForSequenceClassification`)
- Полностью построенный **PyTorch Lightning** пайплайн:
  - `LightningDataModule` для подготовки и загрузки данных
  - `LightningModule` для обучения и валидации модели
- Логирование метрик и гиперпараметров в **ClearML**
- Сохранение лучшей модели через `ModelCheckpoint`
- Работа с датасетом Lenta.ru News (с автоматическим скачиванием и подготовкой)

---

## Установка зависимостей

Рекомендуется использовать **Python 3.12+**.  
Установите все зависимости через `requirements.txt`:

```bash
pip install -r requirements.txt
```
Настройка ClearML

Для корректной работы логирования необходимо создать конфигурационный файл ClearML с вашими ключами.
Пример для Colab:

```bash
%%writefile ~/clearml.conf
api {
    web_server: https://app.clear.ml/
    api_server: https://api.clear.ml/
    files_server: https://files.clear.ml/
    credentials {
        "access_key" = "<YOUR_ACCESS_KEY>"
        "secret_key" = "<YOUR_SECRET_KEY>"
    }
}
```


Запуск обучения
```bash
python main.py
```

После запуска:

Данные автоматически скачиваются и подготавливаются

Модель обучается с логированием метрик и гиперпараметров в ClearML
[ClearML results page](https://app.clear.ml/projects/9a569bea2d6c4ba89d3027f11f96e73d/experiments/4540d229d7de448eaddab614202b5d35/output/log)

Лучшая модель сохраняется в папку checkpoints/
```bash
Структура проекта
.
├── BERT.py           # LightningModule для модели
├── datamodule.py     # LightningDataModule для подготовки данных
├── dataset.py        # CustomDataset
├── config.py         # Конфигурация проекта
├── main.py           # Точка входа для обучения
├── requirements.txt  # Зависимости проекта
└── clearml.conf      # Конфигурация ClearML (локально, не в репо)
```
