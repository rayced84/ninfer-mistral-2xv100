#!/bin/bash
# Lance Mistral 5 Nano (NemoChonk 95B) avec nos réglages : 2 x V100 16 Go en NVLink, 2 processeurs de 16 cœurs.
# Usage : v100/serve.sh MODELE.ninfer [options de ninfer-serve]
# Variables : HOST (127.0.0.1 par défaut), PORT (8000), CPUS (cœurs autorisés, 0-62), BIN (programme).
set -e
[ -f "$1" ] || { echo "Usage : $0 MODELE.ninfer [options]"; exit 1; }
MODELE=$1; shift
BIN=${BIN:-$(dirname "$0")/../build-v100/apps/ninfer-serve}
[ -x "$BIN" ] || { echo "Programme introuvable : lancez d'abord v100/build.sh"; exit 1; }

# Experts absents des cartes : calculés par les processeurs, 16 fils par carte
export NINFER_TP_CPU=2 NINFER_TP_CPU_THREADS=16 NINFER_CPU_ALL=1 NINFER_CPU_PAIR=1
export NINFER_CPU_TASKS_UP=6 NINFER_CPU_TASKS_DOWN=6 NINFER_CPU_AHEAD=2048
export NINFER_NUMA_SPLIT=0.4444   # = 4/(4+5) : à changer avec --tensor-split
# Partage des calculs denses entre les cartes (part de la carte 1)
export NINFER_DENSE_SPLIT=0.6 NINFER_DENSE_SPLIT_DMLP=0.5 NINFER_DENSE_SPLIT_OUT=0 NINFER_DRAFT_SPLIT=0.5
export NINFER_WEIGHT_MOVE=1 PJ_OFF=1 PJC_OFF=1
# Échanges par NVLink et calculs en parallèle
export NINFER_EXCHANGE_DIRECT=1 NINFER_FORK_HOST=1 NINFER_SIDE_PRIORITY=1
export NINFER_CONV_ONE=1 NINFER_TABLE_PATCH=1 NINFER_FUSE=6 NINFER_ROUND_EARLY=1
# Cache d'experts sur les cartes
export NINFER_TIER_EVERY=2 NINFER_TIER_RATIO=1 NINFER_TIER_GAIN=8 NINFER_TIER_DECAY=0.97
export NINFER_LEARN_LATE=1 NINFER_LENT_TIER=1
# Sortie en deux temps et devineur
export NINFER_HEAD_SCREEN=1 NINFER_SCREEN_SHARE=1 NINFER_DRAFT_SET=1 NINFER_DRAFT_STOP=1

exec taskset -c "${CPUS:-0-62}" numactl --interleave=all "$BIN" "$MODELE" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" --max-context 131072 --host-kv-mib 1024 \
  --devices 0,1 --tensor-parallel --expert-residency host --expert-dma-share 0 --tensor-split 4,5 \
  --prefill-chunk 512 --draft-min-p 0.75 --lookup-ngram 6 --lookup-draft-tokens 3 "$@"
