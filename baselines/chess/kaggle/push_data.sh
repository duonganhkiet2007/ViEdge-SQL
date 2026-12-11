#!/bin/bash
# Upload Ket_Qua/chess/chess_kaggle (DB archive with CHESS's LSH, data, patch, embed server) as the PRIVATE Kaggle
# dataset kazutojourney/chess-vitext2sql-data (create the first time, new version afterwards), then remove the copies.
# Usage: code/chess/kaggle/push_data.sh "message"
set -e
cd "$(dirname "$0")/../../.."        # VIR2/
KAGGLE=${KAGGLE:-../.venv/bin/kaggle}
D=code/chess/kaggle/dataset
cp -r Ket_Qua/chess/chess_kaggle/* $D/
ls -la $D
if $KAGGLE datasets status kazutojourney/chess-vitext2sql-data >/dev/null 2>&1; then
  $KAGGLE datasets version -p $D -m "$1"
else
  $KAGGLE datasets create -p $D        # private unless --public
fi
rm -f $D/*.json.tmp $D/vitext_*.json $D/*.tar.gz $D/*.patch $D/embed_server.py
