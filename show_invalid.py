# Shows the teacher's RAW reply for messages it gets INVALID on.
# Only checks order + delivery messages, where the INVALIDs were.
import pandas as pd
import ollama
from label import classify, TEACHER, PROMPT

gold = pd.read_csv("gold.csv")
gold = gold[gold["label"].isin(["order", "delivery"])]

for text in gold["text"]:
    if classify(str(text)) == "INVALID":
        raw = ollama.chat(
            model=TEACHER,
            messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": str(text)}],
            think=False,
            options={"temperature": 0, "num_predict": 20},
        )["message"]["content"]
        print("MESSAGE:", text[:80])
        print("REPLY:  ", repr(raw))
        print()
