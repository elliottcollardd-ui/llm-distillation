# LLM distillation for customer-support triage

A local LLM (Qwen, 4B parameters) labels customer-support messages. A small DistilBERT model (67M parameters) learns from those labels and gets the same accuracy, about 600x faster.

## Results

These results are on a held-out test set of 300 messages. **None of the test messages is 80% or more similar to any training message** (see "Finding the leak" below). Accuracy is scored against the dataset's own labels, not the teacher's.

| Model | Accuracy | Median time per message |
|---|---|---|
| Teacher: `qwen3.5:4b` via Ollama | 90.7% (±3.3%) | 5,191 ms |
| Student: `distilbert-base-uncased` | **92.7% (±2.9%)** | **8.3 ms** |

- The student **matches** the teacher. The 2-point gap is within the margin of error (95% normal-approximation intervals).
- The student is **~625x faster** per message. Both models were timed one message at a time on the same 8GB MacBook Air; the student ran on the Mac's GPU (MPS).
- Accuracy by class:

| Class | Test messages | Teacher | Student |
|---|---|---|---|
| account | 130 | 99.2% | 100% |
| payment | 30 | 100% | 100% |
| refund | 60 | 95.0% | 93.3% |
| delivery | 28 | 75.0% | 75.0% |
| order | 52 | 67.3% | 78.8% |

The student is weakest on the same classes as the teacher: **order** and **delivery**. It learned the teacher's confusions. Its most common mistakes are labelling order messages as account (9) and delivery messages as order (7).

## Finding the leak

The first evaluation used 100 test messages and reported a student accuracy of 91%. On checking, the test messages were not really unseen. The Bitext dataset is built from templates, so many messages are near-copies of each other, and taking different rows for training and testing did not stop overlap:

- 5 of the 100 test messages appeared word for word in the training data.
- 26 had a training message that was at least 90% similar.
- 61 had a training message that was at least 80% similar.

`evaluate_clean.py` builds a new test set from unused dataset rows. It keeps a message only if it is under 80% similar to every training message and to every other test message, using character-level similarity (`difflib`). All the results above come from this clean test set.

## How it works

1. **`make_messages.py`** downloads the [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) and keeps 5 categories: order, refund, payment, delivery and account.
2. **`label.py`**: the teacher labels 1,000 messages. It runs at temperature 0, and replies are parsed so that anything other than exactly one valid label counts as INVALID. All 1,000 got a valid label.
3. **`train.py`** fine-tunes DistilBERT on the teacher's labels for 3 epochs (learning rate 5e-5, batch size 16). 10% of the data is held back to check progress during training.
4. **`evaluate_clean.py`** builds the clean test set, then scores and times both models.

`check_teacher.py`, `show_invalid.py` and `test_one.py` are debugging scripts used to check the teacher's prompt and outputs. `evaluate.py` is the original evaluation on the leaky test set, kept for comparison.

## Run it

You need [Ollama](https://ollama.com) with `qwen3.5:4b` pulled, and Python 3.

```bash
bash run.sh
```

This sets up a virtual environment, retrains the student and runs the clean evaluation. The output goes to `clean_summary.txt` and `clean_results.csv`. To rebuild the training data from scratch, run `make_messages.py` and then `label.py` first.

## Limitations

- **The messages are template-generated, not real customer messages.** Accuracy on real messages would probably be lower.
- **The 80% similarity cut-off is a judgement call.** Character-level similarity also misses paraphrases that use different words.
- **300 test messages give about ±3 points of uncertainty**, and the smaller classes (delivery has 28) are much less certain.
- **The speed figure is for one machine.** The teacher was run on an 8GB laptop; on a GPU server it would be much faster, and the speed-up would shrink.
