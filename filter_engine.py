"""
Program: AI-Based Profanity Filter Engine
Description: Loads a pre-trained DistilBERT toxicity classification model to detect
             and mask toxic words in user chat messages using asterisks (*).
"""

import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class ProfanityFilterEngine:
    """
    Encapsulates the pre-trained toxicity model, tokenizer, and word-level masking pipeline.
    """

    def __init__(self, model_name: str = "martin-ha/toxic-comment-model"):
        # Initialize device (use GPU if available, otherwise CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name

        # Load pre-trained tokenizer and model weights from Hugging Face
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def predict_toxicity_score(self, text_input: str) -> tuple[float, dict]:
        """
        Runs forward inference on a given text string and returns its toxicity probability
        along with tensor shape metadata for model analysis.
        """
        # Step 1: Tokenize input text into PyTorch tensors (input_ids & attention_mask)
        encoded_inputs = self.tokenizer(
            text_input,
            return_tensors="pt",
            truncation=True,
            max_length=128
        ).to(self.device)

        # Step 2: Perform model inference without gradient calculation
        with torch.no_grad():
            model_outputs = self.model(**encoded_inputs)
            logits = model_outputs.logits
            probabilities = torch.softmax(logits, dim=-1)

        # Index 1 corresponds to the 'toxic' label in martin-ha/toxic-comment-model
        toxic_probability = probabilities[0][1].item()

        # Record tensor shapes for architectural inspection and presentation analysis
        tensor_metadata = {
            "input_ids_shape": list(encoded_inputs["input_ids"].shape),
            "logits_shape": list(logits.shape),
            "raw_logits": [round(val, 4) for val in logits[0].tolist()]
        }

        return toxic_probability, tensor_metadata

    def mask_profanity(self, message: str, threshold: float = 0.70) -> dict:
        """
        Analyzes the full message and individual words, masking any word whose
        toxicity score exceeds the user-defined threshold.
        """
        # Evaluate overall sentence toxicity first
        sentence_score, sentence_meta = self.predict_toxicity_score(message)

        # Split message into tokens while preserving spaces and punctuation
        tokens = re.findall(r"\w+|[^\w\s]|\s+", message)
        masked_tokens = []
        flagged_words = []

        for token in tokens:
            # Evaluate only alphabetic words (skip spaces and punctuation marks)
            if token.isalpha() and len(token) > 1:
                word_score, _ = self.predict_toxicity_score(token.lower())

                if word_score >= threshold:
                    masked_tokens.append("*" * len(token))
                    flagged_words.append({
                        "word": token,
                        "score": round(word_score, 4)
                    })
                else:
                    masked_tokens.append(token)
            else:
                masked_tokens.append(token)

        filtered_message = "".join(masked_tokens)

        return {
            "original_message": message,
            "filtered_message": filtered_message,
            "sentence_toxicity": round(sentence_score, 4),
            "flagged_words": flagged_words,
            "tensor_metadata": sentence_meta
        }


# Quick standalone test block when running this file directly
if __name__ == "__main__":
    engine = ProfanityFilterEngine()
    sample_text = "You are such an idiot, get out!"
    result = engine.mask_profanity(sample_text, threshold=0.70)
    print("Original :", result["original_message"])
    print("Filtered :", result["filtered_message"])
    print("Flagged  :", result["flagged_words"])
    print("Metadata :", result["tensor_metadata"])