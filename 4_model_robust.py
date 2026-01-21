"""
4_MODEL_ROBUST.PY - Modèle 2 : Extractif Supervisé (Neural Sentence Scorer)
Réseau de neurones qui apprend à scorer les phrases importantes
"""

import numpy as np
from collections import Counter
from tqdm import tqdm
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from utils import load_pickle, save_pickle, create_dirs

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow non disponible. Installez avec: pip install tensorflow")



# CONFIGURATION

CONFIG = {
    'train_samples': 5000,
    'val_samples': 500,
    'test_samples': 200,
    'num_sentences_to_select': 3,
    'epochs': 20,
    'batch_size': 128,
    'hidden_units': [64, 32],
}



# EXTRACTION DE FEATURES


def compute_rouge1_f1(candidate, reference):
    """Calculer ROUGE-1 F1 entre deux textes"""
    cand_tokens = set(candidate.lower().split())
    ref_tokens = set(reference.lower().split())
    
    if not cand_tokens or not ref_tokens:
        return 0.0
    
    overlap = len(cand_tokens & ref_tokens)
    precision = overlap / len(cand_tokens) if cand_tokens else 0
    recall = overlap / len(ref_tokens) if ref_tokens else 0
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * precision * recall / (precision + recall)


def extract_sentence_features(sentence, article_sentences, position, idf_scores):
    """Extraire les features d'une phrase"""
    words = sentence.lower().split()
    num_words = len(words)
    num_sentences = len(article_sentences)
    
    # Feature 1: Position relative (0 = début, 1 = fin)
    pos_relative = position / max(num_sentences - 1, 1)
    
    # Feature 2: Position absolue (premières phrases souvent importantes)
    is_first_3 = 1.0 if position < 3 else 0.0
    is_first_5 = 1.0 if position < 5 else 0.0
    
    # Feature 3: Longueur relative
    avg_len = np.mean([len(s.split()) for s in article_sentences])
    len_relative = num_words / max(avg_len, 1)
    
    # Feature 4: Longueur absolue (normalisée)
    len_normalized = min(num_words / 50, 1.0)
    
    # Feature 5: Score TF-IDF moyen
    tfidf_score = 0
    word_counts = Counter(words)
    for word, count in word_counts.items():
        tf = count / max(num_words, 1)
        idf = idf_scores.get(word, 1.0)
        tfidf_score += tf * idf
    tfidf_score = tfidf_score / max(num_words, 1)
    
    # Feature 6: Présence de chiffres (souvent informatif)
    has_numbers = 1.0 if any(c.isdigit() for c in sentence) else 0.0
    
    # Feature 7: Présence de guillemets (citations)
    has_quotes = 1.0 if '"' in sentence or "'" in sentence else 0.0
    
    # Feature 8: Mots en majuscules (noms propres)
    upper_words = sum(1 for w in sentence.split() if w[0].isupper() if w)
    upper_ratio = upper_words / max(len(sentence.split()), 1)
    
    # Feature 9: Longueur en caractères (normalisée)
    char_len = min(len(sentence) / 200, 1.0)
    
    # Feature 10: Position inverse (fin de l'article)
    pos_inverse = 1 - pos_relative
    
    # Feature 11: Est dans le premier tiers
    is_first_third = 1.0 if position < num_sentences / 3 else 0.0
    
    # Feature 12: Nombre de mots uniques / total
    unique_ratio = len(set(words)) / max(num_words, 1)
    
    features = [
        pos_relative,
        is_first_3,
        is_first_5,
        len_relative,
        len_normalized,
        tfidf_score,
        has_numbers,
        has_quotes,
        upper_ratio,
        char_len,
        pos_inverse,
        is_first_third,
        unique_ratio,
    ]
    
    return features


def create_labels(article_sentences, reference_summary, threshold=0.1):
    """Créer les labels : 1 si la phrase est similaire au résumé"""
    labels = []
    for sent in article_sentences:
        score = compute_rouge1_f1(sent, reference_summary)
        # Label binaire : 1 si score > threshold
        labels.append(1.0 if score > threshold else 0.0)
    return labels


def prepare_dataset(data, idf_scores, desc="Preparation"):
    """Préparer le dataset avec features et labels"""
    all_features = []
    all_labels = []
    all_metadata = []  # Pour reconstruire les résumés
    
    for item in tqdm(data, desc=desc):
        sentences = item['article_sentences']
        summary = item['summary_original']
        
        if len(sentences) < 3:
            continue
        
        # Créer labels
        labels = create_labels(sentences, summary)
        
        # Extraire features pour chaque phrase
        for pos, sent in enumerate(sentences):
            features = extract_sentence_features(sent, sentences, pos, idf_scores)
            all_features.append(features)
            all_labels.append(labels[pos])
        
        # Metadata pour l'évaluation
        all_metadata.append({
            'id': item['id'],
            'sentences': sentences,
            'summary': summary,
            'start_idx': len(all_features) - len(sentences),
            'end_idx': len(all_features)
        })
    
    return np.array(all_features), np.array(all_labels), all_metadata



# MODÈLE


class NeuralSentenceScorer:
    """Réseau de neurones pour scorer les phrases"""
    
    def __init__(self, input_dim, hidden_units=[64, 32]):
        self.input_dim = input_dim
        self.hidden_units = hidden_units
        self.model = None
    
    def build_model(self):
        """Construire le modèle"""
        self.model = Sequential([
            Dense(self.hidden_units[0], activation='relu', input_shape=(self.input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(self.hidden_units[1], activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 'AUC']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=128):
        """Entraîner le modèle"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict_scores(self, features):
        """Prédire les scores pour des features"""
        return self.model.predict(features, verbose=0).flatten()
    
    def summarize(self, sentences, idf_scores, num_sentences=3):
        """Générer un résumé en sélectionnant les meilleures phrases"""
        if len(sentences) <= num_sentences:
            return ' '.join(sentences)
        
        # Extraire features
        features = []
        for pos, sent in enumerate(sentences):
            feat = extract_sentence_features(sent, sentences, pos, idf_scores)
            features.append(feat)
        
        features = np.array(features)
        
        # Prédire scores
        scores = self.predict_scores(features)
        
        # Sélectionner top phrases
        top_indices = np.argsort(scores)[-num_sentences:]
        top_indices = sorted(top_indices)  # Garder l'ordre original
        
        selected = [sentences[i] for i in top_indices]
        return ' '.join(selected)


def generate_summaries(model, metadata, idf_scores, features, num_sentences=3):
    """Générer les résumés pour l'évaluation"""
    results = []
    
    for item in tqdm(metadata, desc="Generation"):
        start_idx = item['start_idx']
        end_idx = item['end_idx']
        
        # Features de cet article
        article_features = features[start_idx:end_idx]
        
        if len(article_features) == 0:
            continue
        
        # Prédire scores
        scores = model.predict_scores(article_features)
        
        # Sélectionner top phrases
        num_to_select = min(num_sentences, len(item['sentences']))
        top_indices = np.argsort(scores)[-num_to_select:]
        top_indices = sorted(top_indices)
        
        selected = [item['sentences'][i] for i in top_indices]
        generated = ' '.join(selected)
        
        results.append({
            'id': item['id'],
            'generated': generated,
            'reference': item['summary']
        })
    
    return results


def evaluate_results(results):
    """Évaluer les résultats"""
    rouge1_scores = []
    
    for r in results:
        score = compute_rouge1_f1(r['generated'], r['reference'])
        rouge1_scores.append(score)
    
    return {
        'rouge1_mean': np.mean(rouge1_scores),
        'rouge1_std': np.std(rouge1_scores),
        'num_samples': len(results)
    }


def main():
    
    print("MODÈLE 2 : EXTRACTIF SUPERVISÉ (Neural Sentence Scorer)")
    
    print("Réseau de neurones qui apprend à identifier les phrases importantes")
    
    if not TF_AVAILABLE:
        print("\nERREUR: TensorFlow requis.")
        return
    
    create_dirs()
    
    # Config
    print(f"\nCONFIGURATION:")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")
    
    # Chargement
    
    print("1. CHARGEMENT DES DONNÉES")
    
    train_data = load_pickle('data/train_processed.pkl')[:CONFIG['train_samples']]
    val_data = load_pickle('data/val_processed.pkl')[:CONFIG['val_samples']]
    test_data = load_pickle('data/test_processed.pkl')[:CONFIG['test_samples']]
    idf_scores = load_pickle('data/idf.pkl')
    
    print(f"  Train: {len(train_data)} articles")
    print(f"  Val:   {len(val_data)} articles")
    print(f"  Test:  {len(test_data)} articles")
    
    # Préparation des données
    
    print("2. EXTRACTION DES FEATURES")
    
    
    X_train, y_train, meta_train = prepare_dataset(train_data, idf_scores, "Train")
    X_val, y_val, meta_val = prepare_dataset(val_data, idf_scores, "Val")
    X_test, y_test, meta_test = prepare_dataset(test_data, idf_scores, "Test")
    
    print(f"  Train: {X_train.shape[0]} phrases, {X_train.shape[1]} features")
    print(f"  Val:   {X_val.shape[0]} phrases")
    print(f"  Test:  {X_test.shape[0]} phrases")
    print(f"  Labels positifs (train): {y_train.sum():.0f} ({100*y_train.mean():.1f}%)")
    
    # Normalisation
    
    print("3. NORMALISATION")
    
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    
    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    X_test_norm = (X_test - mean) / std
    print(f"  Features normalisées (mean=0, std=1)")
    
    # Création du modèle
    
    print("4. CRÉATION DU MODÈLE")
    
    model = NeuralSentenceScorer(
        input_dim=X_train.shape[1],
        hidden_units=CONFIG['hidden_units']
    )
    model.build_model()
    model.model.summary()
    
    # Entraînement
    
    print("5. ENTRAÎNEMENT (~5-10 minutes)")
    
    history = model.train(
        X_train_norm, y_train,
        X_val_norm, y_val,
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size']
    )
    
    # Évaluation sur validation
    
    print("6. ÉVALUATION SUR VALIDATION")
    print("="*70)
    val_loss, val_acc, val_auc = model.model.evaluate(X_val_norm, y_val, verbose=0)
    print(f"  Val Loss:     {val_loss:.4f}")
    print(f"  Val Accuracy: {val_acc*100:.2f}%")
    print(f"  Val AUC:      {val_auc:.4f}")
    
    # Génération des résumés
    
    print("7. GÉNÉRATION DES RÉSUMÉS (Test Set)")
    print("="*70)
    test_results = generate_summaries(
        model, meta_test, idf_scores, X_test_norm,
        num_sentences=CONFIG['num_sentences_to_select']
    )
    
    # Évaluation ROUGE
    
    print("8. ÉVALUATION ROUGE")
    print("="*70)
    eval_metrics = evaluate_results(test_results)
    print(f"  ROUGE-1 F1 (moyenne): {eval_metrics['rouge1_mean']*100:.2f}%")
    print(f"  ROUGE-1 F1 (std):     {eval_metrics['rouge1_std']*100:.2f}%")
    print(f"  Échantillons:         {eval_metrics['num_samples']}")
    
    # Exemples
    
    print("EXEMPLES DE RÉSUMÉS GÉNÉRÉS")
    print("="*70)
    for i in range(min(3, len(test_results))):
        r = test_results[i]
        print(f"\n--- Exemple {i+1} ---")
        print(f"GÉNÉRÉ ({len(r['generated'].split())} mots):")
        print(r['generated'][:300] + "..." if len(r['generated']) > 300 else r['generated'])
        print(f"\nRÉFÉRENCE:")
        print(r['reference'][:200] + "..." if len(r['reference']) > 200 else r['reference'])
    
    # Sauvegarde
    
    print("9. SAUVEGARDE")
    print("="*70)
    save_pickle(test_results, 'outputs/model2_results.pkl')
    save_pickle({
        'history': history.history,
        'config': CONFIG,
        'normalization': {'mean': mean, 'std': std},
        'metrics': eval_metrics
    }, 'models/model2_data.pkl')
    model.model.save('models/model2_neural.keras')
    
    
    print("MODÈLE 2 TERMINÉ")
    
    print(f"""
Résultats:
  - ROUGE-1 F1: {eval_metrics['rouge1_mean']*100:.2f}%
  
Fichiers créés:
  - models/model2_neural.keras   (modèle entraîné)
  - models/model2_data.pkl       (config + normalisation)
  - outputs/model2_results.pkl   (résultats test)


""")


if __name__ == "__main__":
    main()