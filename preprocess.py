import re
import json
import emoji
from pathlib import Path

# Menentukan lokasi folder utama
BASE_DIR = Path(__file__).resolve().parent

# Memuat kamus normalisasi V1
with open(
    BASE_DIR / 'preprocessing' / 'kamus_alay.json',
    'r',
    encoding='utf-8'
) as file:
    kamus_alay = json.load(file)


# Fungsi preprocessing teks
def preprocess_text(text):

    # Lowercase
    text = text.lower()

    # Menghapus URL
    text = re.sub(
        r'https?://\S+|www\.\S+', ' ', text
    )

    # Menghapus username
    text = re.sub(r'@\w+', ' ', text)

    # Menghapus emoji
    text = emoji.replace_emoji(text, replace=' ')

    # Menghapus emoticon
    text = re.sub(
        r'[:;=8xX][\-oO\^]?[)(DPp/\\]', ' ', text
    )

    # Menghapus simbol hashtag
    text = text.replace('#', '')

    # Menghapus angka
    text = re.sub(r'\d+', ' ', text)

    # Menghapus tanda baca
    text = re.sub(r'[^\w\s]|_', ' ', text)

    # Normalisasi pengulangan huruf
    text = re.sub(r'([a-z])\1{2,}', r'\1', text)

    # Normalisasi spasi
    text = re.sub(r'\s+', ' ', text).strip()

    # Normalisasi kata tidak baku
    text = ' '.join(
        kamus_alay.get(word, word)
        for word in text.split()
    )

    return text
