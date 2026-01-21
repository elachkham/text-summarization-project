"""
1_PREPROCESSING.PY - Prétraitement du dataset CNN/DailyMail

"""

from datasets import load_dataset
from tqdm import tqdm
import os
from utils import (
    create_dirs, clean_text, tokenize_words, tokenize_sentences,
    remove_punctuation, remove_stopwords, lemmatize_tokens,
    preprocess_text, preprocess_for_sentences, save_pickle
)


def load_data(subset_size=None):
    """Charger le dataset CNN/DailyMail"""
    dataset = load_dataset("abisee/cnn_dailymail", "3.0.0")
    
    if subset_size:
        train = dataset['train'].select(range(min(subset_size, len(dataset['train']))))
        val = dataset['validation'].select(range(min(subset_size // 10, len(dataset['validation']))))
        test = dataset['test'].select(range(min(subset_size // 10, len(dataset['test']))))
    else:
        train = dataset['train']
        val = dataset['validation']
        test = dataset['test']
    
    return train, val, test


def preprocess_dataset(dataset, desc="Processing"):
    """Prétraiter un split du dataset"""
    processed = []
    
    for item in tqdm(dataset, desc=desc):
        article = item['article']
        summary = item['highlights']
        
        processed.append({
            'id': item['id'],
            'article_original': article,
            'summary_original': summary,
            'article_clean': clean_text(article),
            'summary_clean': clean_text(summary),
            'article_sentences': preprocess_for_sentences(article),
            'summary_sentences': preprocess_for_sentences(summary),
            'article_tokens': preprocess_text(article, remove_stop=True, use_lemma=True),
            'summary_tokens': preprocess_text(summary, remove_stop=True, use_lemma=True),
            'article_tokens_full': preprocess_text(article, remove_stop=False, use_lemma=False),
            'summary_tokens_full': preprocess_text(summary, remove_stop=False, use_lemma=False),
        })
    
    return processed


def compute_statistics(data):
    """Calculer les statistiques du dataset"""
    stats = {
        'total': len(data),
        'avg_article_words': 0,
        'avg_summary_words': 0,
        'avg_article_sentences': 0,
        'avg_summary_sentences': 0,
        'avg_compression_ratio': 0,
    }
    
    total_article_words = 0
    total_summary_words = 0
    total_article_sents = 0
    total_summary_sents = 0
    
    for item in data:
        total_article_words += len(item['article_tokens_full'])
        total_summary_words += len(item['summary_tokens_full'])
        total_article_sents += len(item['article_sentences'])
        total_summary_sents += len(item['summary_sentences'])
    
    n = len(data)
    stats['avg_article_words'] = total_article_words // n
    stats['avg_summary_words'] = total_summary_words // n
    stats['avg_article_sentences'] = total_article_sents // n
    stats['avg_summary_sentences'] = total_summary_sents // n
    stats['avg_compression_ratio'] = total_article_words // max(total_summary_words, 1)
    
    return stats


def display_example(data, idx=0):
    """Afficher un exemple prétraité"""
    ex = data[idx]
    print(f"\n{'='*70}")
    print(f"EXEMPLE #{idx}")
    print(f"{'='*70}")
    print(f"ID: {ex['id']}")
    print(f"\n--- ARTICLE ORIGINAL ({len(ex['article_original'])} chars) ---")
    print(ex['article_original'][:500] + "...")
    print(f"\n--- ARTICLE NETTOYÉ ---")
    print(ex['article_clean'][:500] + "...")
    print(f"\n--- PHRASES ARTICLE ({len(ex['article_sentences'])}) ---")
    for i, sent in enumerate(ex['article_sentences'][:3]):
        print(f"  {i+1}. {sent[:100]}...")
    print(f"\n--- TOKENS ARTICLE ({len(ex['article_tokens'])}) ---")
    print(ex['article_tokens'][:30])
    print(f"\n--- RÉSUMÉ ORIGINAL ---")
    print(ex['summary_original'])
    print(f"\n--- TOKENS RÉSUMÉ ({len(ex['summary_tokens'])}) ---")
    print(ex['summary_tokens'][:20])


def display_statistics(stats, name="Dataset"):
    """Afficher les statistiques"""
    print(f"\n{'='*70}")
    print(f"STATISTIQUES - {name}")
    print(f"{'='*70}")
    print(f"  Total exemples        : {stats['total']:,}")
    print(f"  Mots/article (moy)    : {stats['avg_article_words']}")
    print(f"  Mots/résumé (moy)     : {stats['avg_summary_words']}")
    print(f"  Phrases/article (moy) : {stats['avg_article_sentences']}")
    print(f"  Phrases/résumé (moy)  : {stats['avg_summary_sentences']}")
    print(f"  Ratio compression     : {stats['avg_compression_ratio']}x")


def main():
    print("="*70)
    print("ÉTAPE 1 : PRÉTRAITEMENT DU DATASET CNN/DailyMail")
    print("="*70)
    
    create_dirs()
    
    # Configuration
    SUBSET_SIZE = 10000  # None pour tout le dataset, ou un nombre pour tester
    
    print(f"\nConfiguration:")
    print(f"  - Subset size: {SUBSET_SIZE if SUBSET_SIZE else 'FULL DATASET'}")
    
    # Chargement
    print(f"\n{'='*70}")
    print("1. CHARGEMENT DU DATASET")
    print("="*70)
    train, val, test = load_data(SUBSET_SIZE)
    print(f"  Train      : {len(train):,} exemples")
    print(f"  Validation : {len(val):,} exemples")
    print(f"  Test       : {len(test):,} exemples")
    
    # Prétraitement
    print(f"\n{'='*70}")
    print("2. PRÉTRAITEMENT")
    print("="*70)
    train_processed = preprocess_dataset(train, "Train")
    val_processed = preprocess_dataset(val, "Validation")
    test_processed = preprocess_dataset(test, "Test")
    
    # Statistiques
    print(f"\n{'='*70}")
    print("3. STATISTIQUES")
    print("="*70)
    train_stats = compute_statistics(train_processed)
    val_stats = compute_statistics(val_processed)
    test_stats = compute_statistics(test_processed)
    
    display_statistics(train_stats, "TRAIN")
    display_statistics(val_stats, "VALIDATION")
    display_statistics(test_stats, "TEST")
    
    # Exemple
    display_example(train_processed, 0)
    display_example(train_processed, 100)
    
    # Sauvegarde
    print(f"\n{'='*70}")
    print("4. SAUVEGARDE")
    print("="*70)
    save_pickle(train_processed, 'data/train_processed.pkl')
    save_pickle(val_processed, 'data/val_processed.pkl')
    save_pickle(test_processed, 'data/test_processed.pkl')
    save_pickle({
        'train': train_stats,
        'val': val_stats,
        'test': test_stats,
        'subset_size': SUBSET_SIZE
    }, 'data/stats.pkl')
    
    print(f"\n{'='*70}")
    print("PRÉTRAITEMENT TERMINÉ")
    print("="*70)
    print("""
Fichiers créés:
  - data/train_processed.pkl
  - data/val_processed.pkl
  - data/test_processed.pkl
  - data/stats.pkl


""")


if __name__ == "__main__":
    main()
