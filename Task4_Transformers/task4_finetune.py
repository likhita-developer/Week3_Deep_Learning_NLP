import time
import json
import numpy as np
import pandas as pd
import torch

from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

print("=" * 60)
print("DISTILBERT FINE-TUNING USING TRAINER API")
print("=" * 60)

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "distilbert_emotion_model"

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

print("\n========== LOADING EMOTION DATASET ==========")

dataset = load_dataset("dair-ai/emotion", split="train")
df = pd.DataFrame(dataset)

# Use a stratified subset of 4000 rows
df, _ = train_test_split(
    df,
    train_size=4000,
    stratify=df["label"],
    random_state=42
)

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts().sort_index())

# --------------------------------------------------
# 2. TRAIN / VALIDATION SPLIT
# --------------------------------------------------

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(val_df))

train_dataset = Dataset.from_pandas(
    train_df.reset_index(drop=True)
)
val_dataset = Dataset.from_pandas(
    val_df.reset_index(drop=True)
)

# --------------------------------------------------
# 3. TOKENIZATION
# --------------------------------------------------

print("\n========== TOKENIZATION ==========")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset = train_dataset.remove_columns(["text"])
val_dataset = val_dataset.remove_columns(["text"])

train_dataset.set_format("torch")
val_dataset.set_format("torch")

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# --------------------------------------------------
# 4. LOAD DISTILBERT CLASSIFICATION MODEL
# --------------------------------------------------

print("\n========== LOADING DISTILBERT MODEL ==========")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=6
)

print("Model loaded successfully!")
print("Number of labels:", model.config.num_labels)

# --------------------------------------------------
# 5. DEFINE EVALUATION METRICS
# --------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

# --------------------------------------------------
# 6. TRAINING ARGUMENTS
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir="training_checkpoints",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    logging_steps=50,
    report_to="none",
    fp16=False,
    seed=42
)

# --------------------------------------------------
# 7. CREATE TRAINER
# --------------------------------------------------

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# --------------------------------------------------
# 8. TRAIN MODEL
# --------------------------------------------------

print("\n========== STARTING TRAINING ==========")

start_time = time.time()

trainer.train()

training_time = time.time() - start_time

print("\nTraining completed!")
print("Training time:", round(training_time, 2), "seconds")

# --------------------------------------------------
# 9. EVALUATE MODEL
# --------------------------------------------------

print("\n========== MODEL EVALUATION ==========")

evaluation_results = trainer.evaluate()

accuracy = evaluation_results["eval_accuracy"]
macro_f1 = evaluation_results["eval_macro_f1"]

print("DistilBERT Accuracy:", round(accuracy, 4))
print("DistilBERT Macro F1:", round(macro_f1, 4))

# --------------------------------------------------
# 10. SAVE FINE-TUNED MODEL
# --------------------------------------------------

print("\n========== SAVING MODEL ==========")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Model saved successfully in:", OUTPUT_DIR)

# --------------------------------------------------
# 11. MEASURE INFERENCE TIME
# --------------------------------------------------

print("\n========== MEASURING INFERENCE TIME ==========")

model.eval()

device = trainer.args.device
model.to(device)

sample_texts = val_df["text"].head(100).tolist()

inputs = tokenizer(
    sample_texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

inputs = {key: value.to(device) for key, value in inputs.items()}

if device.type == "cuda":
    torch.cuda.synchronize()

start_time = time.time()

with torch.no_grad():
    outputs = model(**inputs)

if device.type == "cuda":
    torch.cuda.synchronize()

inference_time = time.time() - start_time

print("Inference samples:", len(sample_texts))
print(
    "Inference time for 100 samples:",
    round(inference_time, 4),
    "seconds"
)

# --------------------------------------------------
# 12. SAVE RESULTS
# --------------------------------------------------

results = {
    "model": "DistilBERT",
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "training_time_seconds": round(training_time, 2),
    "inference_time_seconds": round(inference_time, 4),
    "inference_samples": len(sample_texts),
    "epochs": 2,
    "training_samples": len(train_df),
    "validation_samples": len(val_df)
}

with open("task4_distilbert_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nResults saved to task4_distilbert_results.json")

print("\n========== FINAL RESULTS ==========")
print(json.dumps(results, indent=4))

print("\nTASK 4 FINE-TUNING COMPLETED SUCCESSFULLY!")