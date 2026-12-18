# Step 2: train the small student (DistilBERT) on the teacher's labels.
# Input:  labelled.csv
# Output: student/  (the trained model folder)

import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

LABELS = ["order", "refund", "payment", "delivery", "account"]
STUDENT = "distilbert-base-uncased"

# Load data, drop rows the teacher messed up, turn labels into numbers
df = pd.read_csv("labelled.csv")
df = df[df["label"].isin(LABELS)]
df["labels"] = df["label"].map(LABELS.index)

data = Dataset.from_pandas(df[["text", "labels"]], preserve_index=False)
data = data.train_test_split(test_size=0.1, seed=42)

tokenizer = AutoTokenizer.from_pretrained(STUDENT)
data = data.map(
    lambda batch: tokenizer(batch["text"], truncation=True, max_length=128),
    batched=True,
)

model = AutoModelForSequenceClassification.from_pretrained(
    STUDENT,
    num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id={label: i for i, label in enumerate(LABELS)},
)


def accuracy(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": (np.argmax(logits, axis=-1) == labels).mean()}


trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,  # smaller to fit 8GB RAM
        learning_rate=5e-5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
    ),
    train_dataset=data["train"],
    eval_dataset=data["test"],
    processing_class=tokenizer,
    compute_metrics=accuracy,
)

trainer.train()
trainer.save_model("student")
print("Saved student model to ./student")
