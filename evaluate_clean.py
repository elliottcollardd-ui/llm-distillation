# Step 4: honest re-evaluation.
# 1. Builds a NEW test set from Bitext with no near-copies of the training data
#    (and no near-copies inside the test set itself).
# 2. Scores teacher and student on it against the dataset's true labels.
# 3. Times both models on the same messages, one message at a time.
# Inputs:  labelled.csv, student/ (from train.py)
# Outputs: clean_test.csv, clean_results.csv, clean_summary.txt

import re
import time
import difflib
import statistics

import pandas as pd
import torch
from datasets import load_dataset
from transformers import pipeline

from label import classify, TEACHER, LABELS

N_TEST = 300     # size of the new test set
MAX_SIM = 0.8    # a test message must be under 80% similar to every training message
SEED = 7


def norm(s):
    s = re.sub(r"\s+", " ", str(s).lower())
    return re.sub(r"[^a-z0-9{} ]", "", s).strip()


def too_similar(a, pool):
    sm = difflib.SequenceMatcher(None)
    sm.set_seq1(a)
    for b in pool:
        sm.set_seq2(b)
        if sm.real_quick_ratio() >= MAX_SIM and sm.quick_ratio() >= MAX_SIM and sm.ratio() >= MAX_SIM:
            return True
    return False


def ci(p, n):
    return 1.96 * (p * (1 - p) / n) ** 0.5


# ---- 1. Build the clean test set ----
train_texts = pd.read_csv("labelled.csv")["text"].tolist()
train_norm = [norm(t) for t in train_texts]
train_set = set(train_norm)

df = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train"
).to_pandas()
df = df[df["category"].isin([l.upper() for l in LABELS])]
df = df.rename(columns={"instruction": "text"})
df["label"] = df["category"].str.lower()
df = df.sample(frac=1, random_state=SEED)

chosen, chosen_norm, checked = [], [], 0
for text, label in zip(df["text"], df["label"]):
    checked += 1
    a = norm(text)
    if a in train_set or too_similar(a, train_norm) or too_similar(a, chosen_norm):
        continue
    chosen.append((text, label))
    chosen_norm.append(a)
    if len(chosen) % 50 == 0:
        print(f"Test set: {len(chosen)}/{N_TEST} (checked {checked})")
    if len(chosen) == N_TEST:
        break

test = pd.DataFrame(chosen, columns=["text", "label"])
test.to_csv("clean_test.csv", index=False)
print(f"Built clean test set: {len(test)} messages ({checked} checked)")

# ---- 2 + 3. Score and time both models ----
device = "mps" if torch.backends.mps.is_available() else "cpu"
student = pipeline("text-classification", model="student", device=device)

classify("warm up")                  # load teacher into memory before timing
student("warm up", truncation=True)  # same for student

teacher_preds, teacher_times = [], []
for i, t in enumerate(test["text"]):
    s = time.perf_counter()
    teacher_preds.append(classify(str(t)))
    teacher_times.append(time.perf_counter() - s)
    if i % 50 == 0:
        print(f"Teacher {i}/{len(test)}")

student_preds, student_times = [], []
for t in test["text"]:
    s = time.perf_counter()
    student_preds.append(student(str(t), truncation=True)[0]["label"])
    student_times.append(time.perf_counter() - s)

test["teacher"] = teacher_preds
test["student"] = student_preds
test.to_csv("clean_results.csv", index=False)

n = len(test)
t_acc = (test["teacher"] == test["label"]).mean()
s_acc = (test["student"] == test["label"]).mean()
t_med = statistics.median(teacher_times)
s_med = statistics.median(student_times)

lines = [
    f"Teacher: {TEACHER} | Student: DistilBERT ({sum(p.numel() for p in student.model.parameters()) / 1e6:.0f}M params) | Device: {device}",
    f"Clean test set: {n} messages, none >= {MAX_SIM:.0%} similar to any training message",
    f"Class counts: {test['label'].value_counts().to_dict()}",
    f"Teacher accuracy: {t_acc:.1%} (+/- {ci(t_acc, n):.1%}), INVALID answers: {(test['teacher'] == 'INVALID').sum()}",
    f"Student accuracy: {s_acc:.1%} (+/- {ci(s_acc, n):.1%})",
    f"Median time per message: teacher {t_med * 1000:.0f} ms, student {s_med * 1000:.1f} ms",
    f"Student is {t_med / s_med:.0f}x faster per message",
    "Student accuracy by class: "
    + str({k: round((g["student"] == g["label"]).mean(), 3) for k, g in test.groupby("label")}),
]
summary = "\n".join(lines)
print("\n" + summary)
open("clean_summary.txt", "w").write(summary + "\n")
