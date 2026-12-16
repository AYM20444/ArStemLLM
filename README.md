# ArStemLLM

Stemmer arabe basé sur un LLM fine-tuné (**Qwen/Qwen2.5-1.5B-Instruct**, QLoRA 4 bits) associé à un **filtre en aval par vocabulaire** simple et explicable, et une interface web **Streamlit**.

> **Modèle pré-entraîné inclus :** L'adaptateur LoRA entraîné (`outputs/arstemllm-lora/`) ainsi que les ressources de filtrage (`config/vocab_stems.txt`, `config/affixes.json`) et les résultats d'évaluation (`outputs/`) sont fournis directement dans le dépôt pour permettre un test immédiat sans ré-entraînement.

---

## Architecture générale

```text
data/dataset_200k_mots.tsv (200 000 mots arabes)
        │
        ▼  src/prepare_data.py (split 90/5/5, seed=42)
  train / val / test (.jsonl)  +  config/affixes.json
        │                                  │
        ├──► src/train.py (QLoRA 4 bits)   │
        │         └──► outputs/arstemllm-lora/
        │                                  │
        └──► src/build_vocab.py            │
                  └──► config/vocab_stems.txt (44 053 stems)
                                           │
        ┌──────────────────────────────────┘
        ▼
  src/inference.py  ──►  src/filter_layer.py::validate()
        │                    ├── Règle 1 : reconstruction exacte
        │                    ├── Règle 2 : stem ∈ vocab_stems.txt
        │                    └── Si échec : rule_based_segment() (fallback)
        ▼
  app.py (Streamlit)  |  src/evaluate.py (benchmark 3 configurations)
```

### Principe du filtre en aval (comparaison avec le vocabulaire)

Après génération de la segmentation JSON (`prefixe`, `stem`, `suffixe`) par le LLM, une validation déterministe en aval (`validate(word, prediction, vocab)` dans `src/filter_layer.py`) vérifie deux règles simples :

1. **Reconstruction** : `prefixe (sans '+') + stem + suffixe (sans '+') == mot`.
2. **Vocabulaire** : le `stem` prédit appartient au vocabulaire de référence (`config/vocab_stems.txt`), extrait de l'intégralité de `data/train.jsonl` via `src/build_vocab.py` (couverture sur `data/val.jsonl` : **97,91 %**).

Si les deux règles sont satisfaites, la sortie est marquée `status="valide"`. Si l'une échoue, aucune relance coûteuse n'est effectuée : le système bascule sur le segmenteur déterministe à base de règles (`rule_based_segment`) et marque `status="fallback"` avec la raison exacte (`"reconstruction"` ou `"hors_vocabulaire"`).

---

## Structure du projet

```text
ArStemLLM/
├── .gitattributes            # Suivi Git LFS pour les poids (*.safetensors, *.bin)
├── .gitignore                # Exclut caches, checkpoints intermédiaires et splits JSONL
├── .streamlit/
│   └── config.toml           # Thème sombre minimaliste de l'interface
├── config/
│   ├── affixes.json          # Affixes autorisés extraits du train (fallback à règles)
│   └── vocab_stems.txt       # 44 053 stems distincts extraits de tout train.jsonl
├── data/
│   └── dataset_200k_mots.tsv # Dataset source (200 000 mots arabes)
├── outputs/
│   ├── arstemllm-lora/       # Adaptateur LoRA entraîné + tokenizer (prêt à l'emploi)
│   ├── training_log.csv      # Historique loss train / validation
│   ├── loss_curve.png        # Courbe d'apprentissage train vs val
│   ├── results.csv           # Métriques comparatives (3 configurations + IC 95 % Wilson)
│   ├── errors_sample.csv     # Échantillon d'erreurs avec la raison du rejet
│   └── comparison.png        # Graphique comparatif en barres groupées
├── scripts/
│   └── run_all.ps1           # Pipeline complet Windows PowerShell
├── src/
│   ├── __init__.py
│   ├── prepare_data.py       # Nettoyage, split 90/5/5 (seed=42), JSONL chat, affixes
│   ├── train.py              # Fine-tuning QLoRA (RTX 4060 8 Go, bf16/fp16 auto)
│   ├── build_vocab.py        # Extraction de config/vocab_stems.txt + couverture val
│   ├── filter_layer.py       # Validation en aval (reconstruction + vocabulaire + fallback)
│   ├── inference.py          # Chargement Qwen2.5 + LoRA, vocabulaire et batch generation
│   └── evaluate.py           # Benchmark comparatif des 3 configurations + IC 95 % Wilson
├── app.py                    # Interface Web Streamlit ArStemLLM
├── requirements.txt
└── README.md
```

---

## Installation et test rapide (avec le modèle fourni)

> **Prérequis Git LFS :** L'adaptateur LoRA `outputs/arstemllm-lora/adapter_model.safetensors` (~141 Mo) est stocké via **Git LFS**. Assurez-vous d'avoir installé Git LFS (`git lfs install`) avant de cloner le dépôt.

Toutes les commandes ci-dessous s'exécutent depuis la **racine du projet** (`ArStemLLM/`).

### 1. Installation sous Windows (Python 3.12 + PyTorch CUDA 12.x)

```powershell
# 1. Créer et activer un environnement virtuel Python 3.12
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Mettre à jour pip et installer PyTorch avec support CUDA 12.4 (ou CPU si pas de GPU)
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Installer les dépendances du projet
pip install -r requirements.txt
```

> Vérification du GPU CUDA :
> ```powershell
> python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
> ```

### 2. Tester immédiatement le modèle entraîné

**Via l'interface Web Streamlit :**

```powershell
# Avec GPU + adaptateur LoRA (outputs/arstemllm-lora)
streamlit run app.py

# Sans GPU (mode simulation légère CPU pour tester l'interface)
streamlit run app.py -- --use_cpu
```

**Via la ligne de commande (inférence) :**

```powershell
# Avec GPU / adaptateur LoRA (filtre vocabulaire actif par défaut)
python src/inference.py --text "ولينصرن التايوانية شراكة"

# Sans filtre (sortie brute du LLM)
python src/inference.py --no_filter --text "ولينصرن التايوانية شراكة"

# Sans GPU (mode démo légère CPU)
python src/inference.py --use_cpu --text "ولينصرن التايوانية شراكة"
```

---

## Résultats observés (`data/test.jsonl`, N = 200 mots, GPU)

Résultats enregistrés dans `outputs/results.csv` et `outputs/comparison.png` (intervalles de confiance à 95 % calculés par la méthode de Wilson) :

| Configuration | Accuracy stem (IC 95 %) | Segmentation exacte | Sorties invalides | Taux de fallback | Temps / mot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `(1) Baseline à règles` | 63,00 % `[56,12 ; 69,39]` | 62,50 % | 0,00 % | 0,00 % | 0,081 ms |
| `(2) LLM seul` | 84,50 % `[78,84 ; 88,86]` | 83,00 % | 5,00 % | 0,00 % | 146,964 ms |
| `(3) LLM + filtre vocabulaire` | **88,50 %** `[83,34 ; 92,21]` | **87,00 %** | **0,00 %** | 12,00 % | 146,969 ms |

---

## Reproduire le pipeline complet de zéro

### Pipeline automatisé en une commande

Enchaîne `prepare_data` -> `train` -> `build_vocab` -> `evaluate` :

```powershell
.\scripts\run_all.ps1
```

Test rapide sans GPU (ignore l'entraînement QLoRA et évalue en mode simulation CPU) :

```powershell
.\scripts\run_all.ps1 -UseCpu -MaxTestSamples 500
```

### Exécution étape par étape

1. **Préparation des données** (génère `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl` et `config/affixes.json`) :
   ```powershell
   python src/prepare_data.py
   ```

2. **Entraînement QLoRA local** (RTX 4060 8 Go VRAM, `bf16`/`fp16` auto, loss assistant-only) :
   ```powershell
   python src/train.py
   # Ou sur un sous-ensemble pour test rapide :
   python src/train.py --max_train_samples 10000 --epochs 1
   # Reprendre depuis le dernier checkpoint :
   python src/train.py --resume_from_checkpoint
   ```

3. **Construction du vocabulaire des stems** (lit tout `data/train.jsonl`, écrit `config/vocab_stems.txt`) :
   ```powershell
   python src/build_vocab.py
   ```

4. **Évaluation comparative (3 configurations)** :
   ```powershell
   # Avec GPU et adaptateur LoRA (batch generation 16–32 mots) :
   python src/evaluate.py --max_test_samples 1000 --batch_size 24

   # Sans GPU (mode simulation CPU) :
   python src/evaluate.py --use_cpu --max_test_samples 1000
   ```
