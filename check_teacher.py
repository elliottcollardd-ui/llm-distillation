# Is the teacher good enough? Run this BEFORE label.py.
# Input: gold.csv (100 messages with true labels)

import pandas as pd
from label import classify

gold = pd.read_csv("gold.csv")
preds = []
for i, t in enumerate(gold["text"]):
    preds.append(classify(str(t)))
    print(f"{i + 1}/{len(gold)}: {preds[-1]}")
gold["teacher"] = preds

accuracy = (gold["teacher"] == gold["label"]).mean()
print(f"Teacher accuracy: {accuracy:.1%}")
print(f"INVALID answers: {(gold['teacher'] == 'INVALID').sum()}")

# Rows = true label, columns = what the teacher said
print(pd.crosstab(gold["label"], gold["teacher"]))
