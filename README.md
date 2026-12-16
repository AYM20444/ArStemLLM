# ArStemLLM / JidhAI

Stemmer arabe basé sur un LLM fine-tuné (**Qwen/Qwen2.5-1.5B-Instruct**, LoRA / QLoRA 4 bits) associé à une couche de filtrage morphologique déterministe en 6 règles et une interface web Streamlit minimaliste.

## Structure du projet

```text
jidhai/
├── .streamlit/
│   └── config.toml           # Thème sombre Antigravity
├── config/
│   └── affixes.json          # Affixes autorisés extraits du train
├── data/
│   ├── dataset_200k_mots.tsv # Dataset source (200 000 mots arabes)
│   ├── train.jsonl           # Split train (90 %)
│   ├── val.jsonl             # Split validation (5 %)
│   └── test.jsonl            # Split test (5 %)
├── outputs/
│   ├── jidhai-lora/          # Adaptateur LoRA entraîné
│   ├── results.csv           # Métriques d'évaluation
│   └── comparison.png        # Graphique comparatif matplotlib
├── src/
│   ├── prepare_data.py       # Nettoyage, split 90/5/5 (seed=42), JSONL chat, affixes
│   ├── train.py              # Fine-tuning QLoRA (loss assistant-only)
│   ├── filter_layer.py       # Couche de filtrage (6 règles + relances + fallback)
│   ├── inference.py          # Chargement Qwen2.5 + LoRA (ou mode démo CPU)
│   └── evaluate.py           # Benchmark 3 systèmes + résultats + graphique
├── app.py                    # Interface Streamlit JidhAI
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
# Linux / macOS      : source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Préparation des données

Nettoie `data/dataset_200k_mots.tsv` (UTF-8 avec BOM), effectue le split 90/5/5 (`seed=42`), exporte les fichiers JSONL au format chat Qwen et génère `config/affixes.json` à partir des affixes fréquents du jeu d'entraînement :

```bash
python src/prepare_data.py
```

Options utiles : `--min_affix_freq 10` (seuil de fréquence des affixes), `--seed 42`.

## 2. Entraînement LoRA (GPU CUDA requis pour QLoRA 4 bits)

Fine-tune `Qwen/Qwen2.5-1.5B-Instruct` avec QLoRA 4 bits (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, scheduler `cosine`, warmup 3 %, `max_seq_len=96`) en calculant la loss **uniquement sur la réponse JSON de l'assistant** :

```bash
python src/train.py --max_train_samples 60000 --epochs 2 --lr 2e-4 --batch_size 16 --grad_accum 2
```

L'adaptateur LoRA et l'historique de loss sont sauvegardés dans `outputs/jidhai-lora/`.

## 3. Inférence en ligne de commande

Avec GPU / modèle entraîné :

```bash
python src/inference.py --text "ولينصرن التايوانية شراكة"
```

Sans GPU (mode démo légère par simulation) :

```bash
python src/inference.py --use_cpu --text "ولينصرن التايوانية شراكة"
```

## 4. Évaluation comparative

Compare sur `data/test.jsonl` :
1. **(a) Baseline à règles seule** (retrait des affixes autorisés les plus longs)
2. **(b) LLM seul sans filtre**
3. **(c) LLM + couche de filtrage** (validation + max 2 relances à `temperature=0.3` + fallback)

```bash
# Avec GPU et adaptateur LoRA :
python src/evaluate.py --max_samples 1000

# Sans GPU (mode démo légère) :
python src/evaluate.py --use_cpu --max_samples 1000
```

Génère `outputs/results.csv` et `outputs/comparison.png`.

## 5. Interface Web Streamlit (JidhAI)

```bash
# Standard (utilise le GPU + adaptateur LoRA s'il existe, sinon modèle de base ou démo CPU)
streamlit run app.py

# Mode démo légère sans GPU (mock du modèle)
streamlit run app.py -- --use_cpu

# Ou en précisant un port libre explicitement (les flags Streamlit doivent précéder `--`)
streamlit run app.py --server.port 8950 -- --use_cpu
```
