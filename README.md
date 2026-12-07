# 🛡️ AI Profanity Filter Chat

A real-time chat web application that automatically detects and masks toxic language or profanity using a pre-trained Transformer classification model (`martin-ha/toxic-comment-model`).

Developed for **EF2039: Introduction to AI Programming (Term Project 01)**

---

## 📌 Project Overview & Pipeline

Online chat platforms often suffer from abusive and toxic language. Instead of relying on static keyword blacklists, this application leverages a pre-trained **DistilBERT** sequence classification model to evaluate toxicity probabilities dynamically and mask inappropriate words with asterisks (`*`).

### Processing Pipeline
1. **User Input:** The user enters an English message in the Streamlit chat interface.
2. **Tokenization & Word Splitting:** The message is evaluated both as a full sentence and split into individual alphabetic words while preserving punctuation and spacing.
3. **AI Model Inference:** Each word is tokenized into PyTorch tensors (`input_ids` and `attention_mask`) and passed through the pre-trained `martin-ha/toxic-comment-model` to compute logits and Softmax toxicity probabilities.
4. **Dynamic Masking:** Words exceeding the user-defined toxicity threshold (default: `0.70`) are replaced with asterisks matching their character length.
5. **Diagnostics & Display:** The clean, masked message is rendered in the chat window alongside an expandable tensor analysis view (`input_ids` shape, `logits` shape, and raw probability scores).

---

## 🧠 Model Details

* **Model Name:** `martin-ha/toxic-comment-model` (Hugging Face Hub)
* **Architecture:** DistilBERT (`AutoModelForSequenceClassification`)
* **Pre-trained Weights:** Fine-tuned on toxic comment datasets for binary classification (`non-toxic` vs. `toxic`)
* **Input Tensor Format:** Tokenized integer sequence `[batch_size, sequence_length]` (`max_length=128`)
* **Output Tensor Format:** Classification logits `[1, 2]`, converted via Softmax into a `0.0 ~ 1.0` toxicity score

---

## 📂 Repository Structure

```text
profanity-filter-chat/
├── app.py               # Streamlit web UI and real-time chat session handler
├── filter_engine.py     # Pre-trained DistilBERT model loader, inference, and masking logic
├── requirements.txt     # Python package dependencies
└── README.md            # Project documentation and usage instructions
```

## 🎥 Demo Preview
Input: "you ******* *****" (Original message containing toxic words)
Output: Masked with asterisks (*) and flagged with per-word toxicity probabilities inside the View AI Inference & Tensor Analysis expander.

![Demo Preview](demo.png)

