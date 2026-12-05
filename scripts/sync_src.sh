#!/usr/bin/env bash
# Upload src/ to Kaggle as the private dataset <KAGGLE_USER>/mambavision-sp-src (create it, or add a version).
# Usage: KAGGLE_USER=<you> scripts/sync_src.sh ["version message"]
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi
USER_NAME=${KAGGLE_USER:-desaiaarjav}
DATASET="$USER_NAME/mambavision-sp-src"
STAGE=build/kaggle_src

rm -rf "$STAGE"
mkdir -p "$STAGE/src"
cp src/*.py "$STAGE/src/"
cat > "$STAGE/dataset-metadata.json" <<JSON
{"title": "mambavision-sp-src", "id": "$DATASET", "licenses": [{"name": "CC0-1.0"}]}
JSON

if kaggle datasets status "$DATASET" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE" -m "${1:-update src}" --dir-mode zip
else
  kaggle datasets create -p "$STAGE" --dir-mode zip   # private by default
fi
