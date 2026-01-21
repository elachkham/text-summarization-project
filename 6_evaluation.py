"""
6_EVALUATION.PY - Evaluation et comparaison des 3 modeles
Calcul des metriques ROUGE et comparaison
"""

import os
from collections import Counter
from tqdm import tqdm

from utils import load_pickle, save_pickle, create_dirs

# Import ROUGE
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("rouge_score non disponible. Installez avec: pip install rouge-score")


def compute_rouge(predictions, references):
    """Calculer les scores ROUGE"""
    if not ROUGE_AVAILABLE:
        return compute_rouge_simple(predictions, references)
    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    scores = {
        'rouge1': {'precision': [], 'recall': [], 'fmeasure': []},
        'rouge2': {'precision': [], 'recall': [], 'fmeasure': []},
        'rougeL': {'precision': [], 'recall': [], 'fmeasure': []}
    }
    
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for metric in ['rouge1', 'rouge2', 'rougeL']:
            scores[metric]['precision'].append(result[metric].precision)
            scores[metric]['recall'].append(result[metric].recall)
            scores[metric]['fmeasure'].append(result[metric].fmeasure)
    
    # Moyennes
    avg_scores = {}
    for metric in ['rouge1', 'rouge2', 'rougeL']:
        avg_scores[metric] = {
            'precision': sum(scores[metric]['precision']) / len(scores[metric]['precision']),
            'recall': sum(scores[metric]['recall']) / len(scores[metric]['recall']),
            'fmeasure': sum(scores[metric]['fmeasure']) / len(scores[metric]['fmeasure'])
        }
    
    return avg_scores


def compute_rouge_simple(predictions, references):
    """Calcul ROUGE simplifie (si rouge_score non disponible)"""
    
    def get_ngrams(text, n):
        words = text.lower().split()
        return [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
    
    def rouge_n(pred, ref, n):
        pred_ngrams = Counter(get_ngrams(pred, n))
        ref_ngrams = Counter(get_ngrams(ref, n))
        
        overlap = sum((pred_ngrams & ref_ngrams).values())
        pred_total = sum(pred_ngrams.values())
        ref_total = sum(ref_ngrams.values())
        
        precision = overlap / pred_total if pred_total > 0 else 0
        recall = overlap / ref_total if ref_total > 0 else 0
        fmeasure = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return precision, recall, fmeasure
    
    scores = {
        'rouge1': {'precision': [], 'recall': [], 'fmeasure': []},
        'rouge2': {'precision': [], 'recall': [], 'fmeasure': []},
        'rougeL': {'precision': [], 'recall': [], 'fmeasure': []}
    }
    
    for pred, ref in zip(predictions, references):
        # ROUGE-1
        p, r, f = rouge_n(pred, ref, 1)
        scores['rouge1']['precision'].append(p)
        scores['rouge1']['recall'].append(r)
        scores['rouge1']['fmeasure'].append(f)
        
        # ROUGE-2
        p, r, f = rouge_n(pred, ref, 2)
        scores['rouge2']['precision'].append(p)
        scores['rouge2']['recall'].append(r)
        scores['rouge2']['fmeasure'].append(f)
        
        # ROUGE-L (approximation avec ROUGE-1)
        p, r, f = rouge_n(pred, ref, 1)
        scores['rougeL']['precision'].append(p)
        scores['rougeL']['recall'].append(r)
        scores['rougeL']['fmeasure'].append(f)
    
    # Moyennes
    avg_scores = {}
    for metric in ['rouge1', 'rouge2', 'rougeL']:
        n = len(scores[metric]['precision'])
        avg_scores[metric] = {
            'precision': sum(scores[metric]['precision']) / n,
            'recall': sum(scores[metric]['recall']) / n,
            'fmeasure': sum(scores[metric]['fmeasure']) / n
        }
    
    return avg_scores


def evaluate_model_results(results):
    """Evaluer les resultats d'un modele"""
    predictions = [r['generated'] for r in results]
    references = [r['reference'] for r in results]
    
    # Filtrer les vides
    valid = [(p, r) for p, r in zip(predictions, references) if p and r]
    if not valid:
        return None
    
    predictions, references = zip(*valid)
    
    return compute_rouge(list(predictions), list(references))


def display_scores(scores, model_name):
    """Afficher les scores d'un modele"""
    print(f"\n{model_name}")
    print("-" * 50)
    print(f"  {'Metrique':<10} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"  {'-'*46}")
    for metric in ['rouge1', 'rouge2', 'rougeL']:
        p = scores[metric]['precision'] * 100
        r = scores[metric]['recall'] * 100
        f = scores[metric]['fmeasure'] * 100
        print(f"  {metric:<10} {p:>10.2f}%  {r:>10.2f}%  {f:>10.2f}%")


def create_comparison_table(all_scores):
    """Creer un tableau de comparaison"""
    print("\n" + "="*70)
    print("TABLEAU COMPARATIF (F1 Scores)")
    
    print(f"\n  {'Modele':<30} {'ROUGE-1':<12} {'ROUGE-2':<12} {'ROUGE-L':<12}")
    print(f"  {'-'*65}")
    
    for model_name, scores in all_scores.items():
        if scores:
            r1 = scores['rouge1']['fmeasure'] * 100
            r2 = scores['rouge2']['fmeasure'] * 100
            rl = scores['rougeL']['fmeasure'] * 100
            print(f"  {model_name:<30} {r1:>10.2f}%  {r2:>10.2f}%  {rl:>10.2f}%")


def display_example_comparison(model_results, n=2):
    """Afficher des exemples comparatifs"""
    print("\n" + "="*70)
    print("EXEMPLES COMPARATIFS")
    
    
    for i in range(n):
        
        print(f"EXEMPLE {i+1}")
        
        
        for model_name, results in model_results.items():
            if results and i < len(results):
                r = results[i]
                print(f"\n[{model_name}]")
                print(f"  {r['generated'][:200]}...")
        
        # Reference
        for model_name, results in model_results.items():
            if results and i < len(results):
                print(f"\n[REFERENCE]")
                print(f"  {results[i]['reference'][:200]}...")
                break


def main():
    
    print("EVALUATION ET COMPARAISON DES 3 MODELES")
    
    
    create_dirs()
    
    # Chargement des resultats
    
    print("1. CHARGEMENT DES RESULTATS")
    
    
    model_results = {}
    
    # Modele 1
    try:
        model_results['Modele 1 (TF-IDF)'] = load_pickle('outputs/model1_results.pkl')
        print(f"  Modele 1 (TF-IDF):   {len(model_results['Modele 1 (TF-IDF)'])} resultats")
    except FileNotFoundError:
        print("  Modele 1: Non trouve (executez 3_model_basic.py)")
        model_results['Modele 1 (TF-IDF)'] = None
    
    # Modele 2
    try:
        model_results['Modele 2 (Neural)'] = load_pickle('outputs/model2_results.pkl')
        print(f"  Modele 2 (Neural):   {len(model_results['Modele 2 (Neural)'])} resultats")
    except FileNotFoundError:
        print("  Modele 2: Non trouve (executez 4_model_robust.py)")
        model_results['Modele 2 (Neural)'] = None
    
    # Modele 3
    try:
        model_results['Modele 3 (T5)'] = load_pickle('outputs/model3_results.pkl')
        print(f"  Modele 3 (T5):       {len(model_results['Modele 3 (T5)'])} resultats")
    except FileNotFoundError:
        print("  Modele 3: Non trouve (executez 5_model_best.py)")
        model_results['Modele 3 (T5)'] = None
    
    # Evaluation
    
    print("2. CALCUL DES SCORES ROUGE")
    
    
    all_scores = {}
    
    for model_name, results in model_results.items():
        if results:
            print(f"\n  Evaluation {model_name}...")
            scores = evaluate_model_results(results)
            all_scores[model_name] = scores
            display_scores(scores, model_name)
        else:
            all_scores[model_name] = None
    
    # Comparaison
    create_comparison_table(all_scores)
    
    # Exemples
    display_example_comparison(model_results, n=2)
    
    # Sauvegarde
    
    print("3. SAUVEGARDE")
    
    save_pickle(all_scores, 'outputs/evaluation_scores.pkl')
    
    # Creer rapport texte
    with open('outputs/rapport_evaluation.txt', 'w', encoding='utf-8') as f:
        f.write("RAPPORT D'EVALUATION - RESUME AUTOMATIQUE\n")
        f.write("="*50 + "\n\n")
        
        f.write("DESCRIPTION DES MODELES\n")
        f.write("-"*50 + "\n")
        f.write("Modele 1 (TF-IDF): Extractif non-supervise, score TF-IDF par phrase\n")
        f.write("Modele 2 (Neural): Extractif supervise, reseau de neurones avec 13 features\n")
        f.write("Modele 3 (T5): Abstractif, Transformer pre-entraine fine-tune\n\n")
        
        f.write("SCORES ROUGE (F1)\n")
        f.write("-"*50 + "\n")
        for model_name, scores in all_scores.items():
            if scores:
                f.write(f"\n{model_name}:\n")
                f.write(f"  ROUGE-1: {scores['rouge1']['fmeasure']*100:.2f}%\n")
                f.write(f"  ROUGE-2: {scores['rouge2']['fmeasure']*100:.2f}%\n")
                f.write(f"  ROUGE-L: {scores['rougeL']['fmeasure']*100:.2f}%\n")
        
        f.write("\n\nCONCLUSION\n")
        f.write("-"*50 + "\n")
        
        # Trouver le meilleur
        best_model = None
        best_score = 0
        for model_name, scores in all_scores.items():
            if scores and scores['rouge1']['fmeasure'] > best_score:
                best_score = scores['rouge1']['fmeasure']
                best_model = model_name
        
        if best_model:
            f.write(f"Meilleur modele: {best_model}\n")
            f.write(f"Score ROUGE-1 F1: {best_score*100:.2f}%\n\n")
            f.write("La progression TF-IDF -> Neural -> T5 montre l'evolution des techniques NLP:\n")
            f.write("- TF-IDF: Methode statistique simple, pas d'apprentissage\n")
            f.write("- Neural: Apprentissage supervise sur features manuelles\n")
            f.write("- T5: Transfer learning avec Transformer pre-entraine\n")
    
    print("  Sauvegarde: outputs/evaluation_scores.pkl")
    print("  Sauvegarde: outputs/rapport_evaluation.txt")
    
    
    print("EVALUATION TERMINEE")
    
    
    # Conclusion
    best_model = None
    best_score = 0
    for model_name, scores in all_scores.items():
        if scores and scores['rouge1']['fmeasure'] > best_score:
            best_score = scores['rouge1']['fmeasure']
            best_model = model_name
    
    if best_model:
        print(f"\n[MEILLEUR MODELE]: {best_model}")
        print(f"   Score ROUGE-1 F1: {best_score*100:.2f}%")
    
    # Afficher progression
    print("\n[PROGRESSION DES SCORES ROUGE-1 F1]:")
    for model_name, scores in all_scores.items():
        if scores:
            bar_len = int(scores['rouge1']['fmeasure'] * 50)
            bar = "#" * bar_len
            print(f"  {model_name:<25} {bar} {scores['rouge1']['fmeasure']*100:.1f}%")


if __name__ == "__main__":
    main()