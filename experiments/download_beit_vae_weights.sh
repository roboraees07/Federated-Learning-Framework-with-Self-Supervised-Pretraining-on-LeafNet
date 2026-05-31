#!/usr/bin/env bash
# Download DALL·E discrete VAE weights required for Fed-BEiT pretraining (SSL-FL / paper).
# Usage:
#   bash download_beit_vae_weights.sh "/home/mehak/Mehak Thesis/FL Implementation/data/tokenizer_weight"
set -euo pipefail
DEST="${1:-/home/mehak/Mehak Thesis/FL Implementation/data/tokenizer_weight}"
mkdir -p "${DEST}"
cd "${DEST}"
if [[ -f encoder.pkl && -f decoder.pkl ]]; then
  echo "Already present: ${DEST}/encoder.pkl and decoder.pkl"
  exit 0
fi
echo "Downloading OpenAI DALL·E VAE pickles into ${DEST} ..."
if command -v wget >/dev/null 2>&1; then
  wget -q --show-progress -O encoder.pkl "https://cdn.openai.com/dall-e/encoder.pkl"
  wget -q --show-progress -O decoder.pkl "https://cdn.openai.com/dall-e/decoder.pkl"
elif command -v curl >/dev/null 2>&1; then
  curl -fL -o encoder.pkl "https://cdn.openai.com/dall-e/encoder.pkl"
  curl -fL -o decoder.pkl "https://cdn.openai.com/dall-e/decoder.pkl"
else
  echo "Need wget or curl"
  exit 1
fi
echo "Done. Export: export BEIT_VAE_WEIGHTS=\"${DEST}\""
