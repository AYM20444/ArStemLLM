"""Package principal ArStemLLM.

Ce package regroupe les modules du pipeline de stemming arabe par LLM :
- ``prepare_data`` : nettoyage du dataset TSV, split 90/5/5 et extraction des affixes.
- ``train`` : fine-tuning QLoRA 4 bits de Qwen2.5-1.5B-Instruct (loss assistant-only).
- ``build_vocab`` : construction du vocabulaire complet des stems depuis ``train.jsonl``.
- ``filter_layer`` : validation déterministe en aval (reconstruction + vocabulaire) et fallback.
- ``inference`` : chargement du modèle/LoRA, génération unitaire ou par lots et CLI.
- ``evaluate`` : benchmark comparatif des 3 configurations et export des graphiques/CSV.
"""
