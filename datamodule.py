
import os
import bz2
import shutil
import pandas as pd
import numpy as np
import torch.utils.data as data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from pytorch_lightning import LightningDataModule
from transformers import AutoTokenizer

from dataset import CustomDataset
from config import Config


class BertDataModule(LightningDataModule):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
        self.le = None
        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        self.predict_dataset = None

    def prepare_data(self):
        """Скачивание и подготовка данных (выполняется только на 1 GPU)"""
        filepath = 'lenta-ru-news.csv.bz2'
        csv_filepath = 'lenta-ru-news.csv'

        if not os.path.exists(csv_filepath):
            print("Файл не найден, начинаю скачивание...")
            if not os.path.exists(filepath):
                os.system('wget https://github.com/yutkin/Lenta.Ru-News-Dataset/releases/download/v1.1/lenta-ru-news.csv.bz2')

            print("Распаковываю файл...")
            with bz2.BZ2File(filepath, 'rb') as fr, open(csv_filepath, "wb") as fw:
                shutil.copyfileobj(fr, fw)
            print("Файл успешно распакован")
        else:
            print("Файл уже существует, пропускаю скачивание и распаковку")

    def setup(self, stage: str = None):
        """Загрузка и подготовка данных для каждого процесса"""
        csv_filepath = 'lenta-ru-news.csv'

        # Читаем и предобрабатываем данные
        df = pd.read_csv(csv_filepath)
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna()

        # Фильтруем данные
        topic_useful = df.topic.value_counts()[df.topic.value_counts() > 5000].index
        tag_useful = df.tags.value_counts()[df.tags.value_counts() > 5000].index
        df = df[(df['topic'].isin(topic_useful)) & (df['tags'].isin(tag_useful))]
        df = df[df['date'] > pd.to_datetime('1999-01-01')]

        df, _ = train_test_split(df, train_size=self.cfg.df_part,
                               random_state=self.cfg.random_state, shuffle=True)

        # Кодируем метки
        self.le = LabelEncoder()
        encoded_labels = self.le.fit_transform(df['tags'])

        # Разделяем данные
        X_train, X_test, y_train, y_test = train_test_split(
            np.array(df['text']),
            encoded_labels,
            test_size=0.2,
            stratify=df['tags'],
            random_state=self.cfg.random_state
        )
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train,
            random_state=self.cfg.random_state
        )

        # Сохраняем данные для создания датасетов
        self.X_train, self.y_train = X_train, y_train
        self.X_valid, self.y_valid = X_valid, y_valid
        self.X_test, self.y_test = X_test, y_test
        self.X_predict = np.array(df['text'])

    def _create_dataset(self, texts, targets):
        return CustomDataset(
            texts=texts,
            targets=targets,
            tokenizer=self.tokenizer,
            max_len=self.cfg.max_len
        )

    def train_dataloader(self):
        if self.train_dataset is None:
            self.train_dataset = self._create_dataset(self.X_train, self.y_train)
        return data.DataLoader(
            self.train_dataset,
            batch_size=self.cfg.batch_size['train'],
            num_workers=self.cfg.num_workers,
            shuffle=True,
            pin_memory=True
        )

    def val_dataloader(self):
        if self.valid_dataset is None:
            self.valid_dataset = self._create_dataset(self.X_valid, self.y_valid)
        return data.DataLoader(
            self.valid_dataset,
            batch_size=self.cfg.batch_size['valid'],
            num_workers=self.cfg.num_workers,
            shuffle=False,
            pin_memory=True
        )

    def test_dataloader(self):
        if self.test_dataset is None:
            self.test_dataset = self._create_dataset(self.X_test, self.y_test)
        return data.DataLoader(
            self.test_dataset,
            batch_size=self.cfg.batch_size['test'],
            num_workers=self.cfg.num_workers,
            shuffle=False,
            pin_memory=True
        )

    def predict_dataloader(self):
        if self.predict_dataset is None:
            # Для predict используем нули как заглушку для targets
            self.predict_dataset = self._create_dataset(
                self.X_predict,
                np.zeros(len(self.X_predict))
            )
        return data.DataLoader(
            self.predict_dataset,
            batch_size=self.cfg.batch_size['predict'],
            num_workers=self.cfg.num_workers,
            shuffle=False,
            pin_memory=True
        )
