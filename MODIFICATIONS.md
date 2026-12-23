# Modifications par rapport à NInfer-all

Base : [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all), commit `0c54e9c` (22/12/2026).
20 fichiers de `src/` sont modifiés ; chacun le signale sur sa première ligne. Le deuxième commit de ce dépôt montre toutes les différences.
Les dossiers `.github/workflows`, `.github/scripts` et `.github/linux-toolchain` d'origine sont retirés.
Le README d'origine est devenu `README.ninfer-all.md`.

Mesures : Mistral 5 Nano (MXFP4), 2 × V100 SXM2 16 Go, 2 × Xeon E5-2697A v4. Bruit : environ ±1 tok/s.
Les séries ne se comparent pas exactement entre elles : le banc a été élargi pendant l'étape 3.

## Ce qui a fait gagner

### 1. Experts manquants et calculs partagés (18 au 20/12) : 45 → 74 tok/s

| Modification | Réglage | tok/s |
|---|---|---|
| Moteur d'origine, réglages adaptés | `--tensor-split`, `--prefill-chunk 512` | 45 → 50 |
| Experts absents des cartes calculés par les processeurs, en mode deux cartes | `NINFER_TP_CPU=2`, `NINFER_TP_CPU_THREADS=16`, `--expert-dma-share 0` | 62 |
| Devineur MTP à 2 jetons, avec un seuil | `--draft-min-p` | 68 |
| Couche de sortie et entrées d'attention partagées entre les cartes | `NINFER_DENSE_SPLIT` | 72 |
| Sortie du devineur partagée, calcul des experts par table de 8 Ko | `NINFER_DRAFT_SPLIT=0.5` | 73,4 |
| Les deux phases de calcul des processeurs enchaînées | toujours actif | 74 |

### 2. Échanges entre cartes (22/12) : 74 → 105 tok/s

| Modification | Réglage | tok/s |
|---|---|---|
| Reprise des changements de l'auteur | | 81,5 |
| Échanges directs par NVLink, sans passer par la RAM | `NINFER_EXCHANGE_DIRECT=1` | 91 |
| Poids partagés déplacés au lieu d'être copiés : plus de place pour les experts | `NINFER_WEIGHT_MOVE=1` | 93,4 |
| Noyaux denses de l'auteur à la place des nôtres | `PJ_OFF=1 PJC_OFF=1` | 95 |
| Chaque expert dans la RAM du processeur qui le calcule, lecture anticipée | `NINFER_NUMA_SPLIT`, `NINFER_CPU_AHEAD=2048` | 98 |
| Experts de la carte 0 calculés en même temps que l'attention | `NINFER_FORK_HOST=1` | 104,7 |

### 3. Cache d'experts et lancements (22/12) : 105 → 126 tok/s

| Modification | Réglage | tok/s |
|---|---|---|
| Cache qui déplace 2 à 3 fois moins d'experts | `NINFER_TIER_EVERY`, `_RATIO`, `_GAIN`, `_DECAY` | 112,9 |
| Choix des experts dans une file prioritaire | `NINFER_SIDE_PRIORITY=1` | 115,8 |
| Partage des experts 3/4 | `--tensor-split` | 118,2 |
| Fils par paire de cœurs logiques, tâches plus fines | `NINFER_CPU_PAIR=1`, `NINFER_CPU_TASKS_UP/DOWN=6` | dans le bruit |
| Six petits calculs en un lancement (à partir d'ici : banc élargi, environ 2 tok/s de moins) | `NINFER_CONV_ONE=1` | 118,8 |
| Tous les experts manquants aux processeurs | `NINFER_CPU_ALL=1` | 122,0 |
| Tables mises à jour directement | `NINFER_TABLE_PATCH=1` | 124,2 |
| Envoi et tri en un lancement, produits combinés sur place | `NINFER_FUSE=6` | 125,8 |

### 4. Sortie et devineur (22/12) : 126 → 140 tok/s

| Modification | Réglage | tok/s |
|---|---|---|
| Tri du cache pendant la couche de sortie | `NINFER_ROUND_EARLY=1` | 127,5 |
| Noyaux denses exacts pour 1, 2, 3 et 4 jetons | toujours actif | 128,4 |
| Plus de calcul dense sur la carte 1 | `NINFER_DENSE_SPLIT=0.55`, `NINFER_DENSE_SPLIT_DMLP=0.5` | 129,5 |
| Sortie en deux temps : calcul léger, puis calcul exact des seuls mots possibles | `NINFER_HEAD_SCREEN=1` | 132,7 |
| Mise à jour du cache après le calcul des processeurs | `NINFER_LEARN_LATE=1` | 133,5 |
| Copies du contexte limitées à 3 jetons | `--lookup-ngram 6 --lookup-draft-tokens 3` | 134,8 |
| Le devineur s'arrête quand son premier jeton est peu sûr | `NINFER_DRAFT_STOP=1`, `NINFER_DRAFT_SET=1` | 137,1 |
| Places prêtées par les tampons de lecture remplies selon l'usage | `NINFER_LENT_TIER=1` | 137,7 |
| Partage 4/5, seuil du devineur à 0,75 | `--tensor-split 4,5 --draft-min-p 0.75` | 138,7 |
| Lectures mémoire lancées au début, choix des 10 experts en un tri | toujours actif | 138,9 |
| Seuil de sortie commun aux cartes, partage dense à 0,6 | `NINFER_SCREEN_SHARE=1`, `NINFER_DENSE_SPLIT=0.6` | **140,3** |

La sortie en deux temps garde une marge de 8 écarts-types ; la pire erreur mesurée est de 5,4 sur 42 millions de valeurs.
Ce n'est donc pas une garantie mathématique. Le calcul complet est utilisé dès qu'un masque, une pénalité ou des
probabilités sont demandés.

## Ce qui n'a pas marché

| Essai | tok/s | Référence |
|---|---|---|
| Deux fils par cœur physique | 51 | 73 |
| Attention et MLP partagés entre les cartes | 68,7 | 72,2 |
| Échange du cache à chaque pas | 78 | 93,4 |
| Entraide entre les deux processeurs | 87,5 | 91,0 |
| Petit réseau dense entier sur la carte 1 (`NINFER_FAR_MLP`) | 112,9 | 116,5 |
| Chaque expert coupé entre les deux processeurs (code retiré) | 129,4 | 133,5 |
| Premiers calculs du devineur lancés en avance (`NINFER_DRAFT_LEAD`) | 136,4 | 138,7 |

Les réglages de ces essais encore présents dans le code sont éteints par défaut.

## Défaut connu

Avec `--max-concurrency 2`, deux lectures d'environ 80 000 jetons en même temps arrêtent le serveur
(`cudaErrorIllegalAddress`). La cause n'est pas trouvée. `NINFER_LENT_TIER` est le premier suspect.
