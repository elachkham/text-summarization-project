# Text Summarization Project

Comparaison de 3 approches de résumé automatique de texte sur le dataset CNN/DailyMail.

## Description

Ce projet compare trois méthodes de résumé automatique :

| Modèle | Type | Approche | ROUGE-1 F1 |
|--------|------|----------|------------|
| Modèle 1 | Extractif | TF-IDF (non-supervisé) | 15.87% |
| Modèle 2 | Extractif | Neural Sentence Scorer (supervisé) | 22% |
| Modèle 3 | Abstractif | T5 Transformer (transfer learning) | 30.11% |

## Structure du projet

```
├── 1_preprocessing.py      # Prétraitement des données
├── 2_embedding.py          # Création du vocabulaire et IDF
├── 3_model_basic.py        # Modèle 1 : TF-IDF
├── 4_model_robust.py       # Modèle 2 : Neural Sentence Scorer
├── 5_model_best.py         # Modèle 3 : T5 Transformer
├── 6_evaluation.py         # Évaluation ROUGE
├── 7_interface.py          # Interface Gradio
├── utils.py                # Fonctions utilitaires
├── data/                   # Données prétraitées
├── models/                 # Modèles entraînés
├── outputs/                # Résultats
├── schemas/                # Schémas Mermaid des architectures
└── docs/                   # Documentation Excel
```

## Installation

```bash
pip install -r requirements.txt
```

Télécharger les ressources NLTK :

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Utilisation

Exécuter les scripts dans l'ordre :

```bash
python 1_preprocessing.py
python 2_embedding.py
python 3_model_basic.py
python 4_model_robust.py
python 5_model_best.py
python 6_evaluation.py
python 7_interface.py
```

## Dataset

CNN/DailyMail version 3.0.0 via HuggingFace Datasets.

| Split | Total | Utilisé |
|-------|-------|---------|
| Train | 287,113 | 5,000 |
| Validation | 13,368 | 500 |
| Test | 11,490 | 200 |

## Modèles

### Modèle 1 : TF-IDF

Méthode extractive non-supervisée. Calcule un score TF-IDF pour chaque phrase et sélectionne les 3 meilleures. Aucun entraînement requis.

### Modèle 2 : Neural Sentence Scorer

Méthode extractive supervisée. Extrait 13 features par phrase et entraîne un réseau dense (64-32-1) pour prédire l'importance de chaque phrase.

Configuration : 5000 articles train, 500 validation, 20 epochs avec early stopping.

Les 13 features : position relative, top 3, top 5, longueur relative, longueur normalisée, score TF-IDF, présence chiffres, présence guillemets, ratio majuscules, longueur caractères, position inverse, premier tiers, ratio mots uniques.

### Modèle 3 : T5 Transformer

Méthode abstractive avec transfer learning. Fine-tuning du modèle t5-small (60M paramètres) pré-entraîné par Google.

Configuration : 1000 articles train, 1 epoch, batch size 8.

## Résultats

| Métrique | TF-IDF | Neural | T5 |
|----------|--------|--------|-----|
| ROUGE-1 F1 | 15.87% | 22% | 30.11% |
| ROUGE-2 F1 | 3.00% | 5.5% | 10.74% |
| ROUGE-L F1 | 11.43% | 16% | 22.75% |

## Dépendances

- transformers
- tensorflow
- nltk
- datasets
- rouge-score
- gradio
- scikit-learn
- numpy
- pandas

## Licence

MIT
