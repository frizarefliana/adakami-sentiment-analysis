import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from preprocess import preprocess_text

# Menentukan lokasi folder model
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'model'

MAX_LENGTH = 128


# Fungsi untuk memuat model dan tokenizer
def load_model():

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = model.to(device)
    model.eval()

    return model, tokenizer, device


# Fungsi prediksi sentimen
def predict_sentiment(text, model, tokenizer, device):

    # Melakukan preprocessing
    clean_text = preprocess_text(text)

    # Memeriksa teks kosong
    if not clean_text:
        return None

    # Melakukan tokenisasi
    inputs = tokenizer(
        clean_text,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt'
    ).to(device)

    # Melakukan prediksi
    model.eval()

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    # Menentukan label prediksi
    predicted_id = torch.argmax(
        probabilities
    ).item()

    predicted_label = model.config.id2label[
        predicted_id
    ]

    # Menghasilkan informasi prediksi
    return {
        'original_text': text,
        'clean_text': clean_text,
        'sentiment': predicted_label,
        'confidence': probabilities[predicted_id].item() * 100,
        'negative_probability': probabilities[0].item() * 100,
        'positive_probability': probabilities[1].item() * 100
    }
