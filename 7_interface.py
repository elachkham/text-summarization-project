"""
7_INTERFACE.PY - Interface web pour tester les 3 modeles de resume
Utilise Gradio pour une interface simple et efficace
"""

import gradio as gr
import numpy as np
import os
import time
from collections import Counter

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from utils import load_pickle, preprocess_text, preprocess_for_sentences

# ============================================================
# CHARGEMENT DES MODELES
# ============================================================

print("Chargement des modeles...")

# Modele 1 : TF-IDF Extractif
try:
    idf = load_pickle('data/idf.pkl')
    MODEL1_LOADED = True
    print("  [OK] Modele 1 (TF-IDF) charge")
except:
    MODEL1_LOADED = False
    idf = {}
    print("  [X] Modele 1 non disponible")

# Modele 2 : Neural Sentence Scorer
MODEL2_LOADED = False
model2_neural = None
model2_mean = None
model2_std = None

try:
    from tensorflow.keras.models import load_model
    model2_neural = load_model('models/model2_neural.keras')
    model2_data = load_pickle('models/model2_data.pkl')
    model2_mean = model2_data['normalization']['mean']
    model2_std = model2_data['normalization']['std']
    MODEL2_LOADED = True
    print("  [OK] Modele 2 (Neural Scorer) charge")
except Exception as e:
    print(f"  [X] Modele 2 non disponible: {e}")

# Modele 3 : T5
MODEL3_LOADED = False
t5_tokenizer = None
t5_model = None
t5_device = "cpu"

try:
    from transformers import T5Tokenizer, T5ForConditionalGeneration
    import torch
    
    t5_tokenizer = T5Tokenizer.from_pretrained('models/t5_finetuned')
    t5_model = T5ForConditionalGeneration.from_pretrained('models/t5_finetuned')
    t5_device = "cuda" if torch.cuda.is_available() else "cpu"
    t5_model.to(t5_device)
    MODEL3_LOADED = True
    print(f"  [OK] Modele 3 (T5) charge sur {t5_device}")
except Exception as e:
    print(f"  [X] Modele 3 non disponible: {e}")

# Scores de reference (mis a jour apres entrainement)
REFERENCE_SCORES = {
    'Modele 1 (TF-IDF)': {
        'rouge1': 15.87, 'rouge2': 3.00, 'rougeL': 11.43,
        'precision': 19.65, 'recall': 14.99,
        'type': 'Extractif non-supervise',
        'speed': 0.01
    },
    'Modele 2 (Neural)': {
        'rouge1': 22.00, 'rouge2': 5.50, 'rougeL': 16.00,
        'precision': 24.00, 'recall': 20.00,
        'type': 'Extractif supervise',
        'speed': 0.05
    },
    'Modele 3 (T5)': {
        'rouge1': 30.11, 'rouge2': 10.74, 'rougeL': 22.75,
        'precision': 31.94, 'recall': 29.98,
        'type': 'Abstractif Transformer',
        'speed': 1.2
    }
}


# ============================================================
# FONCTIONS POUR MODELE 2 (NEURAL SCORER)
# ============================================================

def extract_sentence_features(sentence, article_sentences, position, idf_scores):
    """Extraire les 13 features d'une phrase pour le modele 2"""
    words = sentence.lower().split()
    num_words = len(words)
    num_sentences = len(article_sentences)
    
    # Feature 1: Position relative
    pos_relative = position / max(num_sentences - 1, 1)
    
    # Feature 2-3: Position absolue
    is_first_3 = 1.0 if position < 3 else 0.0
    is_first_5 = 1.0 if position < 5 else 0.0
    
    # Feature 4: Longueur relative
    avg_len = np.mean([len(s.split()) for s in article_sentences]) if article_sentences else 1
    len_relative = num_words / max(avg_len, 1)
    
    # Feature 5: Longueur normalisee
    len_normalized = min(num_words / 50, 1.0)
    
    # Feature 6: Score TF-IDF
    tfidf_score = 0
    word_counts = Counter(words)
    for word, count in word_counts.items():
        tf = count / max(num_words, 1)
        idf_val = idf_scores.get(word, 1.0)
        tfidf_score += tf * idf_val
    tfidf_score = tfidf_score / max(num_words, 1)
    
    # Feature 7: Presence de chiffres
    has_numbers = 1.0 if any(c.isdigit() for c in sentence) else 0.0
    
    # Feature 8: Presence de guillemets
    has_quotes = 1.0 if '"' in sentence or "'" in sentence else 0.0
    
    # Feature 9: Ratio mots majuscules
    upper_words = sum(1 for w in sentence.split() if w and w[0].isupper())
    upper_ratio = upper_words / max(len(sentence.split()), 1)
    
    # Feature 10: Longueur en caracteres
    char_len = min(len(sentence) / 200, 1.0)
    
    # Feature 11: Position inverse
    pos_inverse = 1 - pos_relative
    
    # Feature 12: Premier tiers
    is_first_third = 1.0 if position < num_sentences / 3 else 0.0
    
    # Feature 13: Ratio mots uniques
    unique_ratio = len(set(words)) / max(num_words, 1)
    
    return [
        pos_relative, is_first_3, is_first_5, len_relative, len_normalized,
        tfidf_score, has_numbers, has_quotes, upper_ratio, char_len,
        pos_inverse, is_first_third, unique_ratio
    ]


# ============================================================
# FONCTIONS DE RESUME
# ============================================================

def summarize_tfidf(text, num_sentences=3):
    """Modele 1 : Resume extractif TF-IDF"""
    if not MODEL1_LOADED:
        return "[ERREUR] Modele non disponible", 0
    
    start_time = time.time()
    
    sentences = preprocess_for_sentences(text)
    if not sentences:
        return "Texte trop court", 0
    
    sentence_scores = []
    for sent in sentences:
        tokens = preprocess_text(sent)
        if not tokens:
            continue
        
        tf = Counter(tokens)
        total = len(tokens)
        
        score = 0
        for word, count in tf.items():
            tf_val = count / total
            idf_val = idf.get(word, 1.0)
            score += tf_val * idf_val
        
        score = score / max(len(tokens), 1)
        sentence_scores.append((sent, score))
    
    sentence_scores.sort(key=lambda x: x[1], reverse=True)
    top_sentences = sentence_scores[:num_sentences]
    
    result = []
    for sent in sentences:
        for top_sent, _ in top_sentences:
            if sent == top_sent:
                result.append(sent)
                break
    
    elapsed = time.time() - start_time
    return ' '.join(result) if result else "Impossible de generer un resume", elapsed


def summarize_neural(text, num_sentences=3):
    """Modele 2 : Neural Sentence Scorer"""
    if not MODEL2_LOADED:
        return "[ERREUR] Modele non disponible - Executez d'abord 4_model_robust.py", 0
    
    start_time = time.time()
    
    sentences = preprocess_for_sentences(text)
    if not sentences or len(sentences) < 2:
        return "Texte trop court", 0
    
    # Extraire features pour chaque phrase
    features = []
    for pos, sent in enumerate(sentences):
        feat = extract_sentence_features(sent, sentences, pos, idf)
        features.append(feat)
    
    features = np.array(features)
    
    # Normaliser
    features_norm = (features - model2_mean) / model2_std
    
    # Predire scores
    scores = model2_neural.predict(features_norm, verbose=0).flatten()
    
    # Selectionner top phrases
    num_to_select = min(num_sentences, len(sentences))
    top_indices = np.argsort(scores)[-num_to_select:]
    top_indices = sorted(top_indices)  # Garder l'ordre original
    
    selected = [sentences[i] for i in top_indices]
    
    elapsed = time.time() - start_time
    return ' '.join(selected), elapsed


def summarize_t5(text, max_length=150):
    """Modele 3 : T5 Transformer"""
    if not MODEL3_LOADED:
        return "[ERREUR] Modele non disponible - Executez d'abord 5_model_best.py", 0
    
    start_time = time.time()
    
    input_text = "summarize: " + text
    inputs = t5_tokenizer(
        input_text, 
        return_tensors="pt", 
        max_length=512, 
        truncation=True
    ).to(t5_device)
    
    outputs = t5_model.generate(
        inputs.input_ids,
        max_length=max_length,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=2
    )
    
    summary = t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
    elapsed = time.time() - start_time
    return summary, elapsed


def summarize_all(text):
    """Generer les resumes des 3 modeles"""
    if not text or len(text.strip()) < 50:
        return "Texte trop court", "Texte trop court", "Texte trop court", ""
    
    summary1, time1 = summarize_tfidf(text)
    summary2, time2 = summarize_neural(text)
    summary3, time3 = summarize_t5(text)
    
    orig_words = len(text.split())
    
    # Calcul compression safe
    words1 = len(summary1.split()) if not summary1.startswith("[ERREUR]") else 1
    words2 = len(summary2.split()) if not summary2.startswith("[ERREUR]") else 1
    words3 = len(summary3.split()) if not summary3.startswith("[ERREUR]") else 1
    
    stats = f"""
--- Statistiques de generation ---
Texte original: {orig_words} mots

Modele 1 (TF-IDF):  {words1} mots | Temps: {time1:.2f}s | Compression: {orig_words/max(words1,1):.1f}x
Modele 2 (Neural):  {words2} mots | Temps: {time2:.2f}s | Compression: {orig_words/max(words2,1):.1f}x
Modele 3 (T5):      {words3} mots | Temps: {time3:.2f}s | Compression: {orig_words/max(words3,1):.1f}x
"""
    
    return summary1, summary2, summary3, stats


# ============================================================
# INTERFACE GRADIO - HTML COMPONENTS
# ============================================================

EXAMPLE_TEXT = """LONDON, England (Reuters) -- Harry Potter star Daniel Radcliffe gains access to a reported 20 million pounds fortune as he turns 18 on Monday, but he insists the money won't cast a spell on him. Daniel Radcliffe as Harry Potter in "Harry Potter and the Order of the Phoenix" To the disappointment of gossip columnists around the world, the young actor says he has no plans to fritter his cash away on fast cars, drink and celebrity parties. "I don't plan to be one of those people who, as soon as they turn 18, suddenly buy themselves a massive sports car collection or something similar," he told an Australian interviewer earlier this month. "I don't think I'll be particularly extravagant. The things I like buying are things that cost about 10 pounds -- books and CDs and DVDs." At 18, Radcliffe will be able to access the earnings from the first five Potter films, which have been held in a trust fund. Despite his new wealth, the teen has no plans to go on a spending spree. Radcliffe's latest film, "Harry Potter and the Order of the Phoenix," opened in July and has already grossed more than 900 million dollars worldwide."""


def create_dashboard():
    html = """
    <div style="padding: 20px; background-color: #FFFFFF !important; border-radius: 15px; border: 2px solid #000000;">
        <h2 style="text-align: center; margin-bottom: 20px; color: #000000 !important;">Dashboard de Performance</h2>
        <div style="display: flex; justify-content: space-around; flex-wrap: wrap;">
    """
    
    models = [
        ('Modele 1 - TF-IDF', REFERENCE_SCORES['Modele 1 (TF-IDF)'], False),
        ('Modele 2 - Neural', REFERENCE_SCORES['Modele 2 (Neural)'], False),
        ('Modele 3 - T5', REFERENCE_SCORES['Modele 3 (T5)'], True),
    ]
    
    for name, scores, is_best in models:
        border = '4px solid #FFD700' if is_best else '2px solid #000000'
        badge = ' [MEILLEUR]' if is_best else ''
        
        html += f"""
        <div style="background-color: #FFFFFF !important; padding: 20px; border-radius: 10px; margin: 10px; min-width: 280px; border: {border};">
            <h3 style="color: #000000 !important; margin-bottom: 5px;">{name}{badge}</h3>
            <p style="color: #000000 !important; margin-top: 0;">Type: {scores['type']}</p>
            
            <table style="width: 100%; border-collapse: collapse; background-color: #FFFFFF !important;">
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important;">ROUGE-1 F1</td>
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important; text-align: right;">{scores['rouge1']:.2f}%</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important;">ROUGE-2 F1</td>
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important; text-align: right;">{scores['rouge2']:.2f}%</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important;">ROUGE-L F1</td>
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important; text-align: right;">{scores['rougeL']:.2f}%</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important;">Precision</td>
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important; text-align: right;">{scores['precision']:.2f}%</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important;">Recall</td>
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important; text-align: right;">{scores['recall']:.2f}%</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important;">Temps/exemple</td>
                    <td style="padding: 10px; border: 1px solid #000000; color: #000000 !important; text-align: right;">{scores['speed']:.2f}s</td>
                </tr>
            </table>
        </div>
        """
    
    html += """
        </div>
    </div>
    """
    return html


def create_comparison_chart():
    html = """
    <div style="padding: 20px; background-color: #FFFFFF !important; border-radius: 15px; margin-top: 20px; border: 2px solid #000000;">
        <h3 style="text-align: center; color: #000000 !important;">Comparaison Visuelle - ROUGE-1 F1 Score</h3>
        <div style="display: flex; align-items: flex-end; justify-content: center; height: 220px; gap: 50px; padding: 20px;">
    """
    
    scores = [
        ('TF-IDF', 15.87, '#3498db'),
        ('Neural', 22.00, '#9b59b6'),
        ('T5', 30.11, '#27ae60'),
    ]
    
    max_score = 35
    for name, score, color in scores:
        height = max((score / max_score) * 150, 8)
        html += f"""
        <div style="text-align: center;">
            <div style="color: #000000 !important; font-weight: bold; margin-bottom: 8px;">{score}%</div>
            <div style="background-color: {color}; width: 80px; height: {height}px; border-radius: 5px 5px 0 0; border: 1px solid #000000;"></div>
            <div style="background-color: #FFFFFF !important; padding: 12px; border: 1px solid #000000; border-top: none;">
                <span style="color: #000000 !important; font-weight: bold;">{name}</span>
            </div>
        </div>
        """
    
    html += """
        </div>
    </div>
    """
    return html


def create_analysis():
    html = """
    <div style="padding: 20px; background-color: #FFFFFF !important; border-radius: 10px; margin-top: 20px; border: 2px solid #000000;">
        <h3 style="color: #000000 !important;">Analyse des Resultats</h3>
        
        <p style="color: #000000 !important; line-height: 1.8; margin: 10px 0;">
            <strong>Modele 1 (TF-IDF)</strong> : Approche extractive non-supervisee. Utilise uniquement les statistiques 
            TF-IDF pour scorer les phrases. Simple, rapide (~0.01s) mais ne s'adapte pas aux donnees d'entrainement.
        </p>
        
        <p style="color: #000000 !important; line-height: 1.8; margin: 10px 0;">
            <strong>Modele 2 (Neural Scorer)</strong> : Approche extractive supervisee. Un reseau de neurones (Dense 64-32) 
            apprend a identifier les phrases importantes en utilisant 13 features : position, longueur, TF-IDF, 
            presence de chiffres/citations, etc. Meilleur que TF-IDF car il apprend des patterns dans les donnees.
        </p>
        
        <p style="color: #000000 !important; line-height: 1.8; margin: 10px 0;">
            <strong>Modele 3 (T5)</strong> : Approche abstractive avec Transformer pre-entraine. Genere de nouvelles 
            phrases (pas juste extraction). Meilleur resultat grace au transfer learning sur des milliards de mots.
        </p>
        
        <div style="background-color: #F0F0F0 !important; padding: 15px; border-radius: 5px; margin-top: 15px; border: 1px solid #000000;">
            <p style="color: #000000 !important; margin: 0;">
                <strong>Conclusion :</strong> La progression TF-IDF (16%) - Neural (22%) - T5 (30%) illustre l'evolution 
                des techniques NLP : des methodes statistiques vers l'apprentissage supervise, puis vers les Transformers pre-entraines.
            </p>
        </div>
    </div>
    """
    return html


def create_metrics_explanation():
    html = """
    <div style="padding: 25px; background-color: #FFFFFF !important; border-radius: 15px; border: 2px solid #000000;">
        <h3 style="color: #000000 !important; border-bottom: 3px solid #000000; padding-bottom: 10px;">Explication des Metriques d'Evaluation</h3>
        
        <div style="margin-top: 20px;">
            <h4 style="color: #000000 !important;">ROUGE (Recall-Oriented Understudy for Gisting Evaluation)</h4>
            <p style="color: #000000 !important; line-height: 1.7;">
                ROUGE mesure le chevauchement entre le resume genere et le resume de reference.
                Plus le score est eleve, meilleur est le resume.
            </p>
            
            <table style="width: 100%; border-collapse: collapse; margin: 20px 0; background-color: #FFFFFF !important;">
                <tr style="background-color: #000000 !important;">
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Metrique</th>
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Description</th>
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Ce qu'elle mesure</th>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">ROUGE-1</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Chevauchement des unigrammes (mots)</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Couverture du vocabulaire</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">ROUGE-2</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Chevauchement des bigrammes</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Fluidite et coherence</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">ROUGE-L</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Plus longue sous-sequence commune</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Structure des phrases</td>
                </tr>
            </table>
        </div>
        
        <div style="margin-top: 30px;">
            <h4 style="color: #000000 !important;">Precision, Recall et F1-Score</h4>
            <table style="width: 100%; border-collapse: collapse; margin: 20px 0; background-color: #FFFFFF !important;">
                <tr style="background-color: #000000 !important;">
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Mesure</th>
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Formule</th>
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Interpretation</th>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Precision</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Mots communs / Mots generes</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Pertinence du resume</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Recall</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Mots communs / Mots reference</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Couverture de l'information</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">F1-Score</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">2*(P*R)/(P+R)</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Equilibre precision/recall</td>
                </tr>
            </table>
        </div>
        
        <div style="margin-top: 30px;">
            <h4 style="color: #000000 !important;">Autres Criteres d'Evaluation</h4>
            <table style="width: 100%; border-collapse: collapse; margin: 20px 0; background-color: #FFFFFF !important;">
                <tr style="background-color: #000000 !important;">
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Critere</th>
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Description</th>
                    <th style="padding: 14px; border: 1px solid #000000; color: #FFFFFF !important;">Importance</th>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">BLEU Score</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Metrique de traduction adaptee</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Complementaire a ROUGE</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">BERTScore</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Similarite semantique via BERT</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Capture le sens</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">METEOR</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Synonymes et variations</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Flexible pour reformulations</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Compression</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Ratio original/resume</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Concision (10-20x ideal)</td>
                </tr>
                <tr style="background-color: #FFFFFF !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Coherence</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Fluidite et lisibilite</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Evaluation humaine</td>
                </tr>
                <tr style="background-color: #F0F0F0 !important;">
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Fidelite</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Pas d'hallucinations</td>
                    <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Eviter desinformation</td>
                </tr>
            </table>
        </div>
        
        <div style="margin-top: 25px; padding: 20px; background-color: #F0F0F0 !important; border-radius: 10px; border: 2px solid #000000;">
            <h4 style="color: #000000 !important; margin-top: 0;">Comment interpreter les scores ROUGE ?</h4>
            <p style="color: #000000 !important; margin: 5px 0;">- ROUGE-1 superieur a 45% : Excellent (etat de l'art)</p>
            <p style="color: #000000 !important; margin: 5px 0;">- ROUGE-1 entre 35-45% : Tres bon</p>
            <p style="color: #000000 !important; margin: 5px 0;">- ROUGE-1 entre 25-35% : Bon (notre T5 : 30%)</p>
            <p style="color: #000000 !important; margin: 5px 0;">- ROUGE-1 entre 15-25% : Acceptable (TF-IDF: 16%, Neural: 22%)</p>
            <p style="color: #000000 !important; margin: 5px 0;">- ROUGE-1 inferieur a 15% : Faible</p>
        </div>
    </div>
    """
    return html


def create_about():
    html = """
    <div style="padding: 25px; background-color: #FFFFFF !important; border-radius: 10px; border: 2px solid #000000;">
        <h2 style="color: #000000 !important; margin-top: 0;">Projet de Resume Automatique</h2>
        <p style="color: #000000 !important;">Ce projet compare 3 approches de resume automatique sur le dataset CNN/DailyMail.</p>
        
        <h3 style="color: #000000 !important; margin-top: 25px;">Les 3 Modeles</h3>
        <table style="width: 100%; border-collapse: collapse; background-color: #FFFFFF !important;">
            <tr style="background-color: #000000 !important;">
                <th style="padding: 12px; border: 1px solid #000000; color: #FFFFFF !important;">Modele</th>
                <th style="padding: 12px; border: 1px solid #000000; color: #FFFFFF !important;">Type</th>
                <th style="padding: 12px; border: 1px solid #000000; color: #FFFFFF !important;">Methode</th>
                <th style="padding: 12px; border: 1px solid #000000; color: #FFFFFF !important;">ROUGE-1</th>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Modele 1 : TF-IDF</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Extractif non-supervise</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Score TF-IDF par phrase</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">~16%</td>
            </tr>
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Modele 2 : Neural</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Extractif supervise</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Reseau de neurones (13 features)</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">~22%</td>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Modele 3 : T5</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Abstractif</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Transformer pre-entraine + fine-tune</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">~30%</td>
            </tr>
        </table>
        
        <h3 style="color: #000000 !important; margin-top: 25px;">Features du Modele 2 (Neural Scorer)</h3>
        <p style="color: #000000 !important;">Le modele 2 utilise 13 features pour scorer chaque phrase :</p>
        <table style="width: 100%; border-collapse: collapse; background-color: #FFFFFF !important;">
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">1. Position relative</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">8. Presence guillemets</td>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">2. Est dans top 3</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">9. Ratio majuscules</td>
            </tr>
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">3. Est dans top 5</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">10. Longueur caracteres</td>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">4. Longueur relative</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">11. Position inverse</td>
            </tr>
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">5. Longueur normalisee</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">12. Premier tiers</td>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">6. Score TF-IDF</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">13. Ratio mots uniques</td>
            </tr>
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;">7. Presence chiffres</td>
                <td style="padding: 8px; border: 1px solid #000000; color: #000000 !important;"></td>
            </tr>
        </table>
        
        <h3 style="color: #000000 !important; margin-top: 25px;">Technologies utilisees</h3>
        <table style="width: 100%; border-collapse: collapse; background-color: #FFFFFF !important;">
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important; width: 30%;">Dataset</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">CNN/DailyMail (311K articles)</td>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Pretraitement</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">NLTK (tokenisation, lemmatisation)</td>
            </tr>
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Deep Learning</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">TensorFlow/Keras, HuggingFace Transformers</td>
            </tr>
            <tr style="background-color: #FFFFFF !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Evaluation</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">ROUGE-1, ROUGE-2, ROUGE-L</td>
            </tr>
            <tr style="background-color: #F0F0F0 !important;">
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Interface</td>
                <td style="padding: 12px; border: 1px solid #000000; color: #000000 !important;">Gradio</td>
            </tr>
        </table>
        
        <h3 style="color: #000000 !important; margin-top: 25px;">Architecture du projet</h3>
        <div style="background-color: #F0F0F0 !important; padding: 20px; border-radius: 5px; border: 1px solid #000000;">
            <pre style="color: #000000 !important; margin: 0; font-family: monospace;">
projet/
    1_preprocessing.py   # Pretraitement des donnees
    2_embedding.py       # Vectorisation
    3_model_basic.py     # Modele 1 : TF-IDF extractif
    4_model_robust.py    # Modele 2 : Neural Sentence Scorer
    5_model_best.py      # Modele 3 : T5 fine-tune
    6_evaluation.py      # Comparaison ROUGE
    7_interface.py       # Cette interface
    utils.py             # Fonctions utilitaires
    data/                # Donnees preprocessees
    models/              # Modeles sauvegardes
    outputs/             # Resultats et rapports
            </pre>
        </div>
    </div>
    """
    return html


# ============================================================
# INTERFACE GRADIO
# ============================================================

with gr.Blocks(title="Resume Automatique - Comparaison de 3 Modeles") as demo:
    gr.HTML("""
        <div style="text-align: center; padding: 25px; background-color: #000000 !important; border-radius: 10px; margin-bottom: 20px;">
            <h1 style="color: #FFFFFF !important; margin: 0;">Resume Automatique de Texte</h1>
            <p style="color: #FFFFFF !important; margin-top: 10px;">Comparaison : TF-IDF vs Neural Scorer vs T5 Transformer</p>
        </div>
    """)
    
    with gr.Tab("Tester les Modeles"):
        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="Texte a resumer (en anglais)",
                    placeholder="Collez votre texte ici...",
                    lines=10,
                    value=EXAMPLE_TEXT
                )
                
                with gr.Row():
                    btn_summarize = gr.Button("Generer les resumes", variant="primary", size="lg")
                    btn_clear = gr.Button("Effacer", size="lg")
        
        with gr.Row():
            stats_output = gr.Textbox(label="Statistiques de generation", lines=6, interactive=False)
        
        with gr.Row():
            with gr.Column():
                output1 = gr.Textbox(label="Modele 1 : TF-IDF (Extractif simple)", lines=5, interactive=False)
            
            with gr.Column():
                output2 = gr.Textbox(label="Modele 2 : Neural Scorer (Extractif supervise)", lines=5, interactive=False)
            
            with gr.Column():
                output3 = gr.Textbox(label="Modele 3 : T5 (Abstractif) - MEILLEUR", lines=5, interactive=False)
        
        btn_summarize.click(
            fn=summarize_all,
            inputs=[input_text],
            outputs=[output1, output2, output3, stats_output]
        )
        
        btn_clear.click(
            fn=lambda: ("", "", "", "", ""),
            outputs=[input_text, output1, output2, output3, stats_output]
        )
    
    with gr.Tab("Dashboard"):
        gr.HTML(create_dashboard())
        gr.HTML(create_comparison_chart())
        gr.HTML(create_analysis())
    
    with gr.Tab("Metriques d'Evaluation"):
        gr.HTML(create_metrics_explanation())
    
    with gr.Tab("A propos"):
        gr.HTML(create_about())


if __name__ == "__main__":
    print("\n" + "="*50)
    print("Lancement de l'interface...")
    print("="*50)
    demo.launch(share=False)