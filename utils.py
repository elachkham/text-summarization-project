"""
UTILS.PY - Fonctions communes pour le projet de résumé automatique
"""

import os
import re
import pickle
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def create_dirs():
    """Créer les dossiers du projet"""
    dirs = ['data', 'models', 'outputs']
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def clean_text(text):
    """Nettoyage basique du texte"""
    text = text.lower()
    text = re.sub(r'\(cnn\)', '', text)
    text = re.sub(r'--', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def tokenize_words(text):
    """Tokenisation par mots"""
    return word_tokenize(text.lower())


def tokenize_sentences(text):
    """Tokenisation par phrases"""
    return sent_tokenize(text)


def remove_punctuation(tokens):
    """Supprimer la ponctuation"""
    return [t for t in tokens if t.isalnum()]


def remove_stopwords(tokens):
    """Supprimer les stop words"""
    return [t for t in tokens if t not in STOP_WORDS]


def stem_tokens(tokens):
    """Stemmatisation"""
    return [STEMMER.stem(t) for t in tokens]


def lemmatize_tokens(tokens):
    """Lemmatisation"""
    return [LEMMATIZER.lemmatize(t) for t in tokens]


def preprocess_text(text, remove_stop=True, use_lemma=True):
    """Pipeline complet de prétraitement"""
    text = clean_text(text)
    tokens = tokenize_words(text)
    tokens = remove_punctuation(tokens)
    if remove_stop:
        tokens = remove_stopwords(tokens)
    if use_lemma:
        tokens = lemmatize_tokens(tokens)
    return tokens


def preprocess_for_sentences(text):
    """Prétraitement qui garde les phrases intactes (pour modèle extractif)"""
    sentences = tokenize_sentences(text)
    cleaned = []
    for sent in sentences:
        sent = clean_text(sent)
        if len(sent) > 10:
            cleaned.append(sent)
    return cleaned


def save_pickle(data, filepath):
    """Sauvegarder en pickle"""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"Sauvegardé: {filepath}")


def load_pickle(filepath):
    """Charger depuis pickle"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def truncate_text(text, max_length=512):
    """Tronquer le texte à une longueur maximale"""
    words = text.split()
    if len(words) > max_length:
        return ' '.join(words[:max_length])
    return text
