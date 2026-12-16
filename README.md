# ArStemLLM

Stemmer arabe basé sur un LLM fine-tuné (**Qwen/Qwen2.5-1.5B-Instruct**, QLoRA 4 bits) associé à un **filtre en aval par vocabulaire** simple et explicable, et une interface web **Streamlit**.

## Principe du filtre en aval (comparaison avec le vocabulaire)

Après génération de la segmentation JSON (`prefixe`, `stem`, `suffixe`) par le LLM, une validation déterministe en aval (`validate(word, prediction, vocab)` dans `src/filter_layer.py`) vérifie deux règles simples :

1. **Reconstruction** : `prefixe (sans '+') + stem + suffixe (sans '+') == mot`.
2. **Vocabulaire** : le `stem` prédit appartient au vocabulaire de référence (`config/vocab_stems.txt`), extrait de l'intégralité de `data/train.jsonl` via `src/build_vocab.py`.

Si les deux règles sont satisfaites, la sortie est marquée `valide`. Si l'une échoue, aucune relance n'est effectuée : le système bascule sur le segmenteur déterministe à base de règles (`rule_based_segment`) et marque `status="fallback"` avec la raison exacte (`"reconstruction"` ou `"hors_vocabulaire"`).

## Structure du projet

```text
ArStemLLM/
├── .streamlit/
│   └── config.toml           # Thème sombre minimaliste
├── config/
│   ├── affixes.json          # Affixes autorisés extraits du train (fallback à règles)
│   └── vocab_stems.txt       # Vocabulaire des stems distincts extrait de tout train.jsonl
├── data/
│   ├── dataset_200k_mots.tsv # Dataset source (200 000 mots arabes)
│   ├── train.jsonl           # Split train (90 %)
│   ├── val.jsonl             # Split validation (5 %)
│   └── test.jsonl            # Split test (5 %)
├── outputs/
│   ├── arstemllm-lora/       # Adaptateur LoRA entraîné + checkpoints
│   ├── training_log.csv      # Historique loss train / validation
│   ├── loss_curve.png        # Courbe d'apprentissage train vs val
│   ├── results.csv           # Métriques comparatives (3 configurations + IC 95 % Wilson)
│   ├── errors_sample.csv     # Échantillon de 100 erreurs avec raison du rejet
│   └── comparison.png        # Graphique comparatif en barres groupées
├── scripts/
│   └── run_all.ps1           # Pipeline complet Windows PowerShell
├── src/
│   ├── prepare_data.py       # Nettoyage, split 90/5/5 (seed=42), JSONL chat, affixes
│   ├── train.py              # Fine-tuning QLoRA (RTX 4060 8 Go, bf16/fp16 auto)
│   ├── build_vocab.py        # Extraction de config/vocab_stems.txt + couverture sur val.jsonl
│   ├── filter_layer.py       # Validation en aval (reconstruction + vocabulaire + fallback)
│   ├── inference.py          # Chargement Qwen2.5 + LoRA, vocabulaire et génération par lots
│   └── evaluate.py           # Benchmark comparatif des 3 configurations
├── app.py                    # Interface Streamlit ArStemLLM
├── requirements.txt
└── README.md
```

## Installation sous Windows (Python 3.12 + PyTorch CUDA 12.x)

Toutes les commandes ci-dessous s'exécutent depuis la **racine du projet** (`ArStemLLM/`).

```powershell
# 1. Créer et activer un environnement virtuel Python 3.12
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Mettre à jour pip et installer PyTorch avec support CUDA 12.4 (pour RTX 4060 / CUDA 12.x)
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Installer les dépendances compatibles (transformers, trl, peft, bitsandbytes, streamlit...)
pip install -r requirements.txt
```

> Vérification rapide du GPU CUDA :
> ```powershell
> python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
> ```

## Pipeline complet en une commande

Enchaîne `prepare_data` -> `train` -> `build_vocab` -> `evaluate` :

```powershell
.\scripts\run_all.ps1
```

Pour un test rapide sans GPU (mode simulation CPU) :

```powershell
.\scripts\run_all.ps1 -SkipPrepare -UseCpu -MaxTestSamples 500
```

## Exécution étape par étape (depuis la racine du projet)

### 1. Préparation des données

Nettoie `data/dataset_200k_mots.tsv` (UTF-8 avec BOM), effectue le split 90/5/5 (`seed=42`), exporte `train.jsonl`, `val.jsonl`, `test.jsonl` au format chat Qwen et génère `config/affixes.json` depuis le jeu d'entraînement :

```powershell
python src/prepare_data.py
```

Options : `--min_affix_freq 10`, `--seed 42`.

### 2. Entraînement QLoRA local (RTX 4060 8 Go VRAM)

Fine-tune `Qwen/Qwen2.5-1.5B-Instruct` sur le jeu d'entraînement (loss assistant-only) avec détection automatique `bf16` (compute capability >= 8, ex. RTX 4060 = 8.9) ou `fp16` sur GPU plus ancien :
- QLoRA 4 bits NF4 (`double_quant=True`), `gradient_checkpointing=True`
- `batch_size=4`, `grad_accum=8`, `max_seq_len=64`, `epochs=3`, `lr=1e-4`
- LoRA `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, scheduler `cosine`, `warmup_steps` (3 %)
- Évaluation et sauvegarde toutes les 1000 étapes (`save_total_limit=3`), `load_best_model_at_end=True` (`eval_loss`), `EarlyStopping` (patience 3)

```powershell
python src/train.py
```

Reprendre un entraînement interrompu depuis le dernier checkpoint dans `outputs/` :

```powershell
python src/train.py --resume_from_checkpoint
```

Test rapide sur un sous-ensemble :

```powershell
python src/train.py --max_train_samples 10000 --epochs 1
```

Génère l'adaptateur dans `outputs/arstemllm-lora/`, les logs dans `outputs/training_log.csv` et la courbe dans `outputs/loss_curve.png`.

### 3. Construction du vocabulaire des stems

Lit **tout** `data/train.jsonl`, extrait l'ensemble des stems distincts dans `config/vocab_stems.txt` (UTF-8, un stem par ligne) et affiche le taux de couverture sur `data/val.jsonl` :

```powershell
python src/build_vocab.py
```

### 4. Inférence en ligne de commande

Charge `config/vocab_stems.txt` au démarrage et applique le filtre vocabulaire en aval par défaut :

```powershell
# Avec GPU / adaptateur LoRA (filtre vocabulaire actif par défaut) :
python src/inference.py --text "ولينصرن التايوانية شراكة"

# Sans filtre (sortie brute du LLM) :
python src/inference.py --no_filter --text "ولينصرن التايوانية شراكة"

# Mode démo légère sans GPU :
python src/inference.py --use_cpu --text "ولينصرن التايوانية شراكة"
```

### 5. Évaluation comparative (3 configurations)

Compare sur `data/test.jsonl` :
1. `(1) Baseline à règles`
2. `(2) LLM seul`
3. `(3) LLM + filtre vocabulaire`

Le LLM génère les prédictions **une seule fois par mot** (par lots de 16 à 32 mots), puis le filtre vocabulaire est appliqué hors ligne sur ces mêmes sorties. Calcule les intervalles de confiance à 95 % (méthode de Wilson) pour l'accuracy du stem et génère `outputs/results.csv`, `outputs/comparison.png` et `outputs/errors_sample.csv` (avec la raison du rejet) :

```powershell
# Avec GPU et adaptateur LoRA :
python src/evaluate.py --max_test_samples 1000 --batch_size 24

# Sans GPU (mode démo CPU) :
python src/evaluate.py --use_cpu --max_test_samples 1000
```

### 6. Interface Web Streamlit (ArStemLLM)

```powershell
# Standard (GPU + adaptateur LoRA sélectionné dans la barre latérale)
streamlit run app.py

# Mode démo légère sans GPU (mock CPU)
streamlit run app.py -- --use_cpu

# En précisant un port libre explicitement
streamlit run app.py --server.port 8950 -- --use_cpu
```
