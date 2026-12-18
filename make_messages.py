# Step 0: download the (template-generated) Bitext customer-support messages and make the input files.
# Output: messages.csv (1000 messages for the teacher to label)
#         gold.csv     (100 different messages with their TRUE labels)

from datasets import load_dataset

KEEP = ["ORDER", "REFUND", "PAYMENT", "DELIVERY", "ACCOUNT"]

df = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train"
).to_pandas()

df = df[df["category"].isin(KEEP)]
df = df.rename(columns={"instruction": "text"})
df["label"] = df["category"].str.lower()
df = df.sample(frac=1, random_state=42)  # shuffle

df.iloc[:100][["text", "label"]].to_csv("gold.csv", index=False)
df.iloc[100:1100][["text"]].to_csv("messages.csv", index=False)

print("Made gold.csv (100) and messages.csv (1000)")
