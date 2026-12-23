# Mistral NemoChonk Nano 95B à 140 tok/s sur deux Tesla V100 16 Go

[English version](README.en.md)

Version modifiée de [NInfer-all](https://github.com/iamwavecut/ninfer-all), le moteur d'inférence de iamwavecut.
Elle fait tourner **Mistral 5 Nano Preview (NemoChonk 95B-A7B)** plus vite sur une machine précise :
deux Tesla V100 SXM2 16 Go (2017) reliées en NVLink et deux processeurs Xeon.

Le modèle pèse 53,8 Gio et ne tient pas dans les 32 Go des cartes. Les experts les plus utilisés restent
sur les cartes ; les autres sont calculés par les processeurs, en même temps.

| Sur la même machine | Écriture |
|---|---|
| llama.cpp, réglage automatique (Q4) | 35 tok/s |
| NInfer-all d'origine (18/12/2026) | 45 tok/s |
| **Cette version (22/12/2026)** | **140 tok/s** |

| Démonstration (23/12/2026, température 0,7) | Écriture |
|---|---|
| Texte en français | 129 tok/s |
| Code Python | 160 tok/s |
| Modification d'un code existant | 229 tok/s |
| Résumé d'un document de 16 754 jetons (lu à 924 tok/s) | 125 tok/s |

Le « 140 » est la moyenne de nos questions de mesure, à ±1 près. Le NInfer-all d'origine a progressé depuis
le 18/12 : nous n'avons pas mesuré sa toute dernière version avec tous ses réglages.

## Qualité

- À température 0, nos textes de contrôle sont identiques à ceux du modèle sans décodage spéculatif.
- Banc maison de 60 questions : 57/60, contre 56/60 avec notre version précédente à 74 tok/s.
- Un code caché dans des textes de 18 000, 53 000 et 80 000 jetons est retrouvé à chaque fois.

## Matériel utilisé

- 2 × Tesla V100 SXM2 16 Go en NVLink. **Le NVLink est nécessaire** : les cartes lisent leur mémoire l'une l'autre.
- 2 × Xeon E5-2697A v4 (16 cœurs chacun, AVX2)
- 62 Go de RAM DDR4 ; environ 55 Go sont occupés quand le modèle tourne
- Debian 13, pilote NVIDIA 550.163.01, CUDA 12.8 (CUDA 13 ne compile plus pour la V100)

## Compiler

Installez d'abord les outils décrits dans [docs/build-linux.md](docs/build-linux.md), avec CUDA 12.8 ou 12.9, puis :

```bash
scripts/fetch-media-sources.sh
v100/build.sh
```

## Lancer

Téléchargez le modèle (53,8 Gio), converti par l'auteur de NInfer-all :
[WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all)

```bash
v100/serve.sh /chemin/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
```

Le serveur répond sur `http://127.0.0.1:8000/v1` (API compatible OpenAI). Tous nos réglages sont dans
[v100/serve.sh](v100/serve.sh). Sans eux, la plupart des modifications restent éteintes.

## Limites connues

- **Une seule conversation à la fois.** Avec `--max-concurrency 2`, le total monte à 148 tok/s, mais le serveur
  **plante** quand deux longs textes sont lus en même temps. Ce n'est pas corrigé.
- Les réglages sont faits pour cette machine. Avec d'autres cartes ou processeurs, il faut les refaire.
- Seul Mistral 5 Nano a été mesuré. Les autres modèles de NInfer-all n'ont pas été essayés avec cette version.
- Les tests automatiques de NInfer-all n'ont pas été relancés après nos modifications.

## En savoir plus

- [MODIFICATIONS.md](MODIFICATIONS.md) : chaque modification, son gain, et les essais qui n'ont pas marché
- [README.ninfer-all.md](README.ninfer-all.md) : la présentation du moteur d'origine

## Licence et auteur d'origine

Licence [Apache 2.0](LICENSE), comme NInfer-all. Le moteur est l'œuvre de
[iamwavecut et de ses contributeurs](CONTRIBUTORS.md). Ce dépôt n'est pas un projet officiel de NInfer-all, de Mistral
ou de NVIDIA. Pour soutenir le moteur, voyez [la page de son auteur](https://github.com/iamwavecut/ninfer-all).
Le modèle a sa propre licence, à lire sur sa page.
