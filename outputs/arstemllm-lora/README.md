---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
language:
  - ar
  - fr
tags:
  - arabic
  - stemming
  - morphological-segmentation
  - qlora
  - qwen2.5
---

# ArStemLLM — Adaptateur LoRA (`Qwen/Qwen2.5-1.5B-Instruct`)

Adaptateur LoRA entraîné en QLoRA 4 bits (NF4) pour la segmentation morphologique de mots arabes au format JSON (`{"prefixe": ..., "stem": ..., "suffixe": ...}`).

## Configuration d'entraînement

- **Modèle de base :** `Qwen/Qwen2.5-1.5B-Instruct`
- **Méthode :** QLoRA 4 bits NF4 (`double_quant=True`), calcul de loss uniquement sur la réponse assistant
- **Hyperparamètres LoRA :** `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, modules linéaires attention + MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Données :** `data/train.jsonl` (180 000 mots, split 90/5/5 depuis `data/dataset_200k_mots.tsv` avec `seed=42`)

## Utilisation

Depuis la racine du dépôt :

```powershell
python src/inference.py --text "ولينصرن التايوانية شراكة"
streamlit run app.py
```
