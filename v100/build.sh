#!/bin/bash
# Compile ninfer-serve pour Tesla V100 (sm_70). CUDA 12.8 ou 12.9 ; outils : docs/build-linux.md.
# Variables : CUDACXX (nvcc à utiliser), JOBS (compilations en parallèle, 8 par défaut).
set -e
cd "$(dirname "$0")/.."
NVCC=${CUDACXX:-$(command -v nvcc || true)}
[ -x "$NVCC" ] || { echo "nvcc introuvable : installez CUDA 12.8 ou 12.9, ou indiquez CUDACXX=/chemin/nvcc"; exit 1; }
"$NVCC" --version | grep -qE "release 12\.(8|9)" || { echo "Il faut CUDA 12.8 ou 12.9 pour la V100 :"; "$NVCC" --version | grep release; exit 1; }
cmake -S . -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=OFF -DBUILD_TESTING=OFF
cmake --build build-v100 --parallel "${JOBS:-8}" --target ninfer-serve
echo "Prêt : build-v100/apps/ninfer-serve"
