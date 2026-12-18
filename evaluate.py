# Step 3 (ORIGINAL, LEAKY): score teacher and student against the dataset labels in gold.csv.
# Superseded by evaluate_clean.py - many gold.csv messages have near-copies in the training data.
# Input:  gold.csv  (text, label) - 100 messages with dataset labels
#         student/  (from train.py)

import pandas as pd
from transformers import pipeline
from label import classify

gold = pd.read_csv("gold.csv")

student = pipeline("text-classification", model="student", device="mps")  # Mac GPU
student_preds = [p["label"] for p in student(gold["text"].tolist(), truncation=True)]
teacher_preds = [classify(str(t)) for t in gold["text"]]

gold["student"] = student_preds
gold["teacher"] = teacher_preds

print(f"Teacher accuracy: {(gold['teacher'] == gold['label']).mean():.1%}")
print(f"Student accuracy: {(gold['student'] == gold['label']).mean():.1%}")

# Show where the student gets it wrong
wrong = gold[gold["student"] != gold["label"]]
wrong.to_csv("student_mistakes.csv", index=False)
print(f"{len(wrong)} student mistakes saved to student_mistakes.csv")
