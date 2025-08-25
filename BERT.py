
import torch
import pytorch_lightning as pl
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    get_scheduler
)


class BertClassifier(pl.LightningModule):
    def __init__(
        self,
        model_path: str,
        n_classes: int = 2,
        lr: float = 2e-5,
        epochs: int = 3,
        batch_size: int = 8,
        max_len: int = 512,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Модель (токенизатор теперь в DataModule)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=n_classes
        )

        # Лосс
        self.loss_fn = CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

    def training_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["targets"]
        )
        loss = outputs.loss
        preds = torch.argmax(outputs.logits, dim=1)
        acc = (preds == batch["targets"]).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["targets"]
        )
        loss = outputs.loss
        preds = torch.argmax(outputs.logits, dim=1)
        acc = (preds == batch["targets"]).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr)

        # шедулер HuggingFace
        num_training_steps = self.trainer.estimated_stepping_batches
        scheduler = get_scheduler(
            "linear",
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=num_training_steps,
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    # Предсказание для одного текста (требует токенизатор извне)
    def predict_text(self, text: str, tokenizer):
        self.model.eval()
        encoding = tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.hparams.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            prediction = torch.argmax(outputs.logits, dim=1).cpu().item()
        return prediction
