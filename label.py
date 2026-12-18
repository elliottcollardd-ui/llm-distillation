# Step 1: the teacher (qwen3.5:4b via Ollama) labels every message.
# Input:  messages.csv  (one column called "text")
# Output: labelled.csv  (text, label)

import re
import pandas as pd
import ollama

LABELS = ["order", "refund", "payment", "delivery", "account"]
TEACHER = "qwen3.5:4b"  # sized for an 8GB Mac
PROMPT = """Classify the customer message. Reply with exactly one of these five words:
order, delivery, refund, payment, account

What each label covers:
- order = placing, changing, cancelling or tracking an order
- delivery = delivery options or how long delivery takes
- refund = getting money back, refund policy or refund status
- payment = payment methods or problems paying
- account = creating, editing, deleting, switching or signing in to an account

Cancelling an order is order, not refund. Tracking an order is order, not delivery.
Your reply must be one word: order, delivery, refund, payment or account."""


def classify(text):
    response = ollama.chat(
        model=TEACHER,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": text},
        ],
        think=False,                   # stop Qwen3 "thinking" out loud
        options={"temperature": 0, "num_predict": 20},  # same answer every time; max 20 tokens
    )
    answer = response["message"]["content"]
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)  # backup
    answer = answer.lower()
    found = [label for label in LABELS if re.search(rf"\b{label}\b", answer)]
    return found[0] if len(found) == 1 else "INVALID"  # exactly one label word


if __name__ == "__main__":
    df = pd.read_csv("messages.csv")
    labels = []
    for i, text in enumerate(df["text"]):
        labels.append(classify(str(text)))
        if i % 50 == 0:
            print(f"{i}/{len(df)} done")
    df["label"] = labels
    df.to_csv("labelled.csv", index=False)

    bad = (df["label"] == "INVALID").sum()
    print(f"Finished. {bad} messages got an invalid answer and will be skipped.")
    print(df["label"].value_counts())
