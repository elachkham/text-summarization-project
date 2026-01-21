"""
3_MODEL_BASIC.PY - Modèle 1 : Résumé Extractif TF-IDF
Le plus simple - sélectionne les phrases les plus importantes
"""

import numpy as np
from tqdm import tqdm
from utils import load_pickle, save_pickle, create_dirs


class ExtractifTFIDF:
    """Modèle extractif basé sur TF-IDF"""
    
    def __init__(self, num_sentences=3):
        self.num_sentences = num_sentences
    
    def summarize(self, sentences_data):
        """Générer un résumé en sélectionnant les top phrases"""
        if not sentences_data:
            return ""
        
        # Trier par score TF-IDF
        sorted_sents = sorted(sentences_data, key=lambda x: x['score'], reverse=True)
        
        # Prendre les top N phrases
        top_sents = sorted_sents[:self.num_sentences]
        
        # Réordonner par position originale pour cohérence
        original_order = []
        for i, sent in enumerate(sentences_data):
            if sent in top_sents:
                original_order.append((i, sent['sentence']))
        
        original_order.sort(key=lambda x: x[0])
        summary = ' '.join([s[1] for s in original_order])
        
        return summary
    
    def summarize_batch(self, data):
        """Générer des résumés pour un batch"""
        results = []
        for item in tqdm(data, desc="Génération résumés"):
            summary = self.summarize(item['sentences'])
            results.append({
                'id': item['id'],
                'generated': summary,
                'reference': item['summary']
            })
        return results


def evaluate_model(results):
    """Évaluation simple (longueur, couverture)"""
    total_gen_len = 0
    total_ref_len = 0
    
    for r in results:
        total_gen_len += len(r['generated'].split())
        total_ref_len += len(r['reference'].split())
    
    n = len(results)
    return {
        'avg_gen_length': total_gen_len // n,
        'avg_ref_length': total_ref_len // n,
        'total_samples': n
    }


def display_examples(results, n=3):
    """Afficher des exemples de résumés générés"""
    
    print("EXEMPLES DE RÉSUMÉS GÉNÉRÉS")
    print("="*70)
    
    for i in range(min(n, len(results))):
        r = results[i]
        print(f"\n--- Exemple {i+1} ---")
        print(f"ID: {r['id']}")
        print(f"\nGÉNÉRÉ ({len(r['generated'].split())} mots):")
        print(r['generated'][:500] + "..." if len(r['generated']) > 500 else r['generated'])
        print(f"\nRÉFÉRENCE ({len(r['reference'].split())} mots):")
        print(r['reference'])


def main():
    
    print("MODÈLE 1 : EXTRACTIF TF-IDF")
    
    print("Le plus simple - sélectionne les phrases importantes")
    
    create_dirs()
    
    # Chargement
    
    print("1. CHARGEMENT DES DONNÉES")
    
    tfidf_data = load_pickle('data/tfidf_data.pkl')
    train_data = tfidf_data['train']
    val_data = tfidf_data['val']
    test_data = tfidf_data['test']
    print(f"  Train: {len(train_data)} exemples")
    print(f"  Val:   {len(val_data)} exemples")
    print(f"  Test:  {len(test_data)} exemples")
    
    # Création du modèle
    
    print("2. CRÉATION DU MODÈLE")
    
    model = ExtractifTFIDF(num_sentences=3)
    print(f"  Type: Extractif TF-IDF")
    print(f"  Phrases sélectionnées: {model.num_sentences}")
    print(f"  Entraînement requis: NON (algorithme direct)")
    
    # Génération sur test set
    
    print("3. GÉNÉRATION DES RÉSUMÉS (Test Set)")
    
    test_results = model.summarize_batch(test_data)
    
    # Évaluation
    
    print("4. ÉVALUATION")
    
    eval_metrics = evaluate_model(test_results)
    print(f"  Échantillons évalués  : {eval_metrics['total_samples']}")
    print(f"  Longueur générée (moy): {eval_metrics['avg_gen_length']} mots")
    print(f"  Longueur référence    : {eval_metrics['avg_ref_length']} mots")
    
    # Exemples
    display_examples(test_results, n=3)
    
    # Sauvegarde
    
    print("5. SAUVEGARDE")
    
    save_pickle(test_results, 'outputs/model1_results.pkl')
    save_pickle(model, 'models/model1_extractif.pkl')
    
    
    print("MODÈLE 1 TERMINÉ")
    
    print("""
Fichiers créés:
  - models/model1_extractif.pkl   (modèle)
  - outputs/model1_results.pkl    (résultats test)


""")


if __name__ == "__main__":
    main()
