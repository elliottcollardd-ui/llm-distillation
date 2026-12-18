# Times ONE message so we can see what the teacher is doing
import time
import ollama

start = time.time()
response = ollama.chat(
    model="qwen3.5:4b",
    messages=[{"role": "user", "content": "Reply with one word, refund or order: I want my money back"}],
    think=False,
    options={"temperature": 0, "num_predict": 20},
)
print("Answer:", repr(response["message"]["content"]))
print(f"Took {time.time() - start:.1f} seconds")
