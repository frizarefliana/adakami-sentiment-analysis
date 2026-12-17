
import torch
import pandas as pd

from preprocess import preprocess_text


def predict_batch(
    texts,
    model,
    tokenizer,
    device,
    batch_size=8,
    progress_callback=None
):
    texts = list(texts)
    total = len(texts)
    results = []

    model.eval()

    for start in range(0, total, batch_size):

        batch = texts[start:start + batch_size]

        valid_texts = []
        valid_indices = []
        batch_results = []

        # PREPROCESSING DAN VALIDASI INPUT
        for i, text in enumerate(batch):

            original_text = (
                "" if pd.isna(text) else str(text)
            )

            clean_text = preprocess_text(original_text)

            batch_results.append({
                "original_text": original_text,
                "clean_text": clean_text,
                "sentiment": None,
                "confidence": None,
                "negative_probability": None,
                "positive_probability": None,
                "status": "Invalid"
            })

            if clean_text:
                valid_texts.append(clean_text)
                valid_indices.append(i)

        # PREDIKSI TEKS VALID
        if valid_texts:

            inputs = tokenizer(
                valid_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(device)

            with torch.inference_mode():
                outputs = model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=1
                ).cpu()

            # MENYIMPAN HASIL PREDIKSI
            for j, index in enumerate(valid_indices):

                negative = probabilities[j][0].item() * 100
                positive = probabilities[j][1].item() * 100

                predicted_label = int(
                    torch.argmax(probabilities[j]).item()
                )

                sentiment = model.config.id2label[
                    predicted_label
                ]

                confidence = max(negative, positive)

                batch_results[index].update({
                    "sentiment": sentiment,
                    "confidence": confidence,
                    "negative_probability": negative,
                    "positive_probability": positive,
                    "status": "Success"
                })

        results.extend(batch_results)

        # UPDATE PROGRESS BAR
        if progress_callback is not None:
            progress_callback(
                min(start + len(batch), total),
                total
            )

    return pd.DataFrame(
        results,
        columns=[
            "original_text",
            "clean_text",
            "sentiment",
            "confidence",
            "negative_probability",
            "positive_probability",
            "status"
        ]
    )
