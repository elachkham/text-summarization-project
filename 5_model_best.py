"""
5_MODEL_BEST.PY - Modèle 3 : T5 Fine-tuné (VERSION RAPIDE)
Le meilleur - Transformer pré-entraîné fine-tuné
"""

import os
from tqdm import tqdm

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from utils import load_pickle, save_pickle, create_dirs

try:
    import torch
    from transformers import (
        T5Tokenizer, T5ForConditionalGeneration,
        Trainer, TrainingArguments,
        DataCollatorForSeq2Seq
    )
    from datasets import Dataset
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Transformers non disponible. Installez avec: pip install transformers torch")



# CONFIGURATION RAPIDE

CONFIG = {
    'model_name': 't5-small',
    'max_input': 256,          # Réduit de 512
    'max_target': 64,          # Réduit de 128
    'train_samples': 1000,     # Seulement 1000 exemples
    'val_samples': 200,
    'test_samples': 50,
    'epochs': 1,               # 1 seule epoch
    'batch_size': 8,
    'learning_rate': 3e-4
}


class T5Summarizer:
    """Modèle T5 pour le résumé (version légère)"""
    
    def __init__(self, model_name="t5-small"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load_model(self):
        """Charger le modèle pré-entraîné"""
        print(f"  Chargement de {self.model_name}...")
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self.model.to(self.device)
        print(f"  Device: {self.device}")
        print(f"  Paramètres: {self.model.num_parameters():,}")
    
    def preprocess_data(self, data, max_input, max_target):
        """Prétraiter les données pour T5"""
        def tokenize(examples):
            inputs = ["summarize: " + doc for doc in examples['article']]
            model_inputs = self.tokenizer(
                inputs, max_length=max_input, truncation=True, padding='max_length'
            )
            
            labels = self.tokenizer(
                examples['summary'], max_length=max_target, truncation=True, padding='max_length'
            )
            
            model_inputs['labels'] = labels['input_ids']
            return model_inputs
        
        dataset = Dataset.from_dict({
            'article': [d['article'] for d in data],
            'summary': [d['summary'] for d in data]
        })
        
        tokenized = dataset.map(tokenize, batched=True, remove_columns=['article', 'summary'])
        return tokenized
    
    def train(self, train_data, val_data, config):
        """Fine-tuner le modèle"""
        train_dataset = self.preprocess_data(train_data, config['max_input'], config['max_target'])
        val_dataset = self.preprocess_data(val_data, config['max_input'], config['max_target'])
        
        training_args = TrainingArguments(
            output_dir='models/t5_checkpoints',
            num_train_epochs=config['epochs'],
            per_device_train_batch_size=config['batch_size'],
            per_device_eval_batch_size=config['batch_size'],
            warmup_steps=50,
            weight_decay=0.01,
            logging_steps=50,
            eval_strategy="no",  # Pas d'éval pour gagner du temps
            save_strategy="no",
            fp16=torch.cuda.is_available(),
            report_to="none",
            learning_rate=config['learning_rate']
        )
        
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator
        )
        
        trainer.train()
        return trainer
    
    def generate_summary(self, text, max_length=64):
        """Générer un résumé pour un texte"""
        input_text = "summarize: " + text
        inputs = self.tokenizer(
            input_text, return_tensors="pt", max_length=256, truncation=True
        ).to(self.device)
        
        outputs = self.model.generate(
            inputs.input_ids,
            max_length=max_length,
            num_beams=2,           # Réduit de 4
            early_stopping=True,
            no_repeat_ngram_size=2
        )
        
        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return summary
    
    def generate_batch(self, data):
        """Générer des résumés pour un batch"""
        results = []
        for item in tqdm(data, desc="Génération T5"):
            generated = self.generate_summary(item['article'])
            results.append({
                'id': item['id'],
                'generated': generated,
                'reference': item['summary']
            })
        return results
    
    def save_model(self, path):
        """Sauvegarder le modèle"""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"  Modèle sauvegardé: {path}")


def main():
    
    print("MODÈLE 3 : T5 FINE-TUNÉ (VERSION RAPIDE)")
    
    
    if not TRANSFORMERS_AVAILABLE:
        print("\nERREUR: Transformers et PyTorch requis.")
        print("Installez avec: pip install transformers torch")
        return
    
    create_dirs()
    
    # Config
    print(f"\nCONFIGURATION OPTIMISÉE:")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")
    
    # Chargement
    
    print("1. CHARGEMENT DES DONNÉES")
    
    t5_data = load_pickle('data/t5_data.pkl')
    train_data = t5_data['train'][:CONFIG['train_samples']]
    val_data = t5_data['val'][:CONFIG['val_samples']]
    test_data = t5_data['test'][:CONFIG['test_samples']]
    
    print(f"  Train: {len(train_data)} exemples")
    print(f"  Val:   {len(val_data)} exemples")
    print(f"  Test:  {len(test_data)} exemples")
    
    # Modèle
    
    print("2. CHARGEMENT DU MODÈLE T5")
    
    model = T5Summarizer(model_name=CONFIG['model_name'])
    model.load_model()
    
    # Entraînement
    
    print("3. FINE-TUNING (~5-10 minutes)")
    
    trainer = model.train(train_data, val_data, CONFIG)
    
    # Génération
    
    print("4. GÉNÉRATION DES RÉSUMÉS")
    
    test_results = model.generate_batch(test_data)
    
    # Exemples
    
    print("EXEMPLES DE RÉSUMÉS GÉNÉRÉS")
    
    for i in range(min(3, len(test_results))):
        r = test_results[i]
        print(f"\n--- Exemple {i+1} ---")
        print(f"GÉNÉRÉ: {r['generated']}")
        print(f"RÉFÉRENCE: {r['reference'][:150]}...")
    
    # Sauvegarde
    
    print("5. SAUVEGARDE")
    
    model.save_model('models/t5_finetuned')
    save_pickle(test_results, 'outputs/model3_results.pkl')
    
    
    print("MODÈLE 3 TERMINÉ")
    
    print("""
Fichiers créés:
  - models/t5_finetuned/
  - outputs/model3_results.pkl


""")


if __name__ == "__main__":
    main()