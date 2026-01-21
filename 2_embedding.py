"""
2_EMBEDDING.PY - Vectorisation pour les 3 modèles
Étape 2 du pipeline de résumé automatique
"""

import numpy as np
from tqdm import tqdm
from collections import Counter
from utils import load_pickle, save_pickle, create_dirs



# EMBEDDING POUR MODÈLE 1 : TF-IDF


def build_vocabulary(data, min_freq=2, max_vocab=50000):
    """Construire le vocabulaire à partir des tokens"""
    counter = Counter()
    for item in data:
        counter.update(item['article_tokens'])
        counter.update(item['summary_tokens'])
    
    vocab = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
    idx = 4
    for word, freq in counter.most_common(max_vocab):
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    
    return vocab


def compute_tf(tokens):
    """Calculer Term Frequency"""
    tf = Counter(tokens)
    total = len(tokens)
    return {word: count/total for word, count in tf.items()}


def compute_idf(data, vocab):
    """Calculer Inverse Document Frequency"""
    doc_count = Counter()
    n_docs = len(data)
    
    for item in data:
        unique_words = set(item['article_tokens'])
        doc_count.update(unique_words)
    
    idf = {}
    for word in vocab:
        df = doc_count.get(word, 0)
        idf[word] = np.log((n_docs + 1) / (df + 1)) + 1
    
    return idf


def compute_tfidf_sentence(sentence_tokens, idf):
    """Calculer TF-IDF pour une phrase"""
    tf = compute_tf(sentence_tokens)
    tfidf = {}
    for word, tf_val in tf.items():
        idf_val = idf.get(word, 1.0)
        tfidf[word] = tf_val * idf_val
    return tfidf


def prepare_tfidf_data(data, idf):
    """Préparer les données TF-IDF pour le modèle extractif"""
    prepared = []
    for item in tqdm(data, desc="TF-IDF"):
        sentences = item['article_sentences']
        sentence_scores = []
        
        for sent in sentences:
            from utils import preprocess_text
            tokens = preprocess_text(sent)
            tfidf = compute_tfidf_sentence(tokens, idf)
            score = sum(tfidf.values()) / max(len(tokens), 1)
            sentence_scores.append({
                'sentence': sent,
                'tokens': tokens,
                'score': score
            })
        
        prepared.append({
            'id': item['id'],
            'sentences': sentence_scores,
            'summary': item['summary_original']
        })
    
    return prepared



# EMBEDDING POUR MODÈLE 2 : SEQUENCES (LSTM)


def tokens_to_ids(tokens, vocab, max_len):
    """Convertir tokens en IDs avec padding"""
    ids = [vocab.get(t, vocab['<UNK>']) for t in tokens[:max_len-2]]
    ids = [vocab['<SOS>']] + ids + [vocab['<EOS>']]
    
    # Padding
    while len(ids) < max_len:
        ids.append(vocab['<PAD>'])
    
    return ids[:max_len]


def prepare_seq2seq_data(data, vocab, max_article_len=400, max_summary_len=100):
    """Préparer les données pour Seq2Seq LSTM"""
    articles = []
    summaries = []
    
    for item in tqdm(data, desc="Seq2Seq"):
        article_ids = tokens_to_ids(item['article_tokens_full'], vocab, max_article_len)
        summary_ids = tokens_to_ids(item['summary_tokens_full'], vocab, max_summary_len)
        
        articles.append(article_ids)
        summaries.append(summary_ids)
    
    return np.array(articles), np.array(summaries)



# EMBEDDING POUR MODÈLE 3 : T5 (préparé mais tokenization à la volée)


def prepare_t5_data(data, max_article_len=512, max_summary_len=128):
    """Préparer les données pour T5 (texte brut, tokenization par T5)"""
    prepared = []
    
    for item in tqdm(data, desc="T5 Prep"):
        article = item['article_clean']
        summary = item['summary_clean']
        
        # Tronquer si nécessaire
        article_words = article.split()[:max_article_len]
        summary_words = summary.split()[:max_summary_len]
        
        prepared.append({
            'id': item['id'],
            'article': ' '.join(article_words),
            'summary': ' '.join(summary_words)
        })
    
    return prepared



# MAIN


def display_vocab_stats(vocab):
    """Afficher statistiques du vocabulaire"""
    print(f"  Taille vocabulaire: {len(vocab):,}")
    print(f"  Tokens spéciaux: <PAD>, <UNK>, <SOS>, <EOS>")
    sample = list(vocab.keys())[4:14]
    print(f"  Exemples: {sample}")


def display_embedding_stats(name, data):
    """Afficher statistiques d'embedding"""
    if isinstance(data, np.ndarray):
        print(f"  {name}: shape={data.shape}, dtype={data.dtype}")
    elif isinstance(data, list):
        print(f"  {name}: {len(data)} exemples")


def main():
    
    print("ÉTAPE 2 : EMBEDDING / VECTORISATION")
    
    
    create_dirs()
    
    # Chargement des données prétraitées
    
    print("1. CHARGEMENT DES DONNÉES PRÉTRAITÉES")
    
    train_data = load_pickle('data/train_processed.pkl')
    val_data = load_pickle('data/val_processed.pkl')
    test_data = load_pickle('data/test_processed.pkl')
    print(f"  Train: {len(train_data)} exemples")
    print(f"  Val:   {len(val_data)} exemples")
    print(f"  Test:  {len(test_data)} exemples")
    
    # Vocabulaire
    
    print("2. CONSTRUCTION DU VOCABULAIRE")
    
    vocab = build_vocabulary(train_data, min_freq=2, max_vocab=50000)
    display_vocab_stats(vocab)
    save_pickle(vocab, 'data/vocab.pkl')
    
    # IDF pour TF-IDF
    
    print("3. CALCUL IDF (pour Modèle 1 - Extractif)")
    
    idf = compute_idf(train_data, vocab)
    print(f"  IDF calculé pour {len(idf):,} termes")
    save_pickle(idf, 'data/idf.pkl')
    
    # Données TF-IDF
    
    print("4. PRÉPARATION DONNÉES TF-IDF (Modèle 1)")
    
    tfidf_train = prepare_tfidf_data(train_data, idf)
    tfidf_val = prepare_tfidf_data(val_data, idf)
    tfidf_test = prepare_tfidf_data(test_data, idf)
    display_embedding_stats("Train", tfidf_train)
    display_embedding_stats("Val", tfidf_val)
    display_embedding_stats("Test", tfidf_test)
    save_pickle({'train': tfidf_train, 'val': tfidf_val, 'test': tfidf_test}, 'data/tfidf_data.pkl')
    
    # Données Seq2Seq
    
    print("5. PRÉPARATION DONNÉES SEQ2SEQ (Modèle 2)")
    
    MAX_ARTICLE = 400
    MAX_SUMMARY = 100
    print(f"  Max article length: {MAX_ARTICLE}")
    print(f"  Max summary length: {MAX_SUMMARY}")
    
    train_articles, train_summaries = prepare_seq2seq_data(train_data, vocab, MAX_ARTICLE, MAX_SUMMARY)
    val_articles, val_summaries = prepare_seq2seq_data(val_data, vocab, MAX_ARTICLE, MAX_SUMMARY)
    test_articles, test_summaries = prepare_seq2seq_data(test_data, vocab, MAX_ARTICLE, MAX_SUMMARY)
    
    display_embedding_stats("Train articles", train_articles)
    display_embedding_stats("Train summaries", train_summaries)
    
    save_pickle({
        'train': (train_articles, train_summaries),
        'val': (val_articles, val_summaries),
        'test': (test_articles, test_summaries),
        'max_article': MAX_ARTICLE,
        'max_summary': MAX_SUMMARY
    }, 'data/seq2seq_data.pkl')
    
    # Données T5
    
    print("6. PRÉPARATION DONNÉES T5 (Modèle 3)")
    
    t5_train = prepare_t5_data(train_data)
    t5_val = prepare_t5_data(val_data)
    t5_test = prepare_t5_data(test_data)
    display_embedding_stats("Train", t5_train)
    display_embedding_stats("Val", t5_val)
    display_embedding_stats("Test", t5_test)
    save_pickle({'train': t5_train, 'val': t5_val, 'test': t5_test}, 'data/t5_data.pkl')
    
    # Résumé
    
    print("EMBEDDING TERMINÉ")
    
    print("""
Fichiers créés:
  - data/vocab.pkl          (vocabulaire)
  - data/idf.pkl            (IDF pour TF-IDF)
  - data/tfidf_data.pkl     (données Modèle 1)
  - data/seq2seq_data.pkl   (données Modèle 2)
  - data/t5_data.pkl        (données Modèle 3)

""")


if __name__ == "__main__":
    main()
