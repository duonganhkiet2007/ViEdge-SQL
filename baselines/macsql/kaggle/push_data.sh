#!/bin/bash
# Upload Ket_Qua/macsql/macsql_kaggle (DB archive, Spider-format data, tables_vi.json, patch, run_shards.py) as the
# PRIVATE Kaggle dataset kazutojourney/macsql-vitext2sql-data (create the first time, new version afterwards),
# then remove the copies.
# Usage: code/macsql/kaggle/push_data.sh "message"
set -e
cd "$(dirname "$0")/../../.."        # VIR2/
KAGGLE=${KAGGLE:-../.venv/bin/kaggle}
D=code/macsql/kaggle/dataset
cp -r Ket_Qua/macsql/macsql_kaggle/* $D/
ls -la $D
if $KAGGLE datasets status kazutojourney/macsql-vitext2sql-data >/dev/null 2>&1; then
  $KAGGLE datasets version -p $D -m "$1"
else
  $KAGGLE datasets create -p $D        # private unless --public
fi
rm -f $D/vitext_*.json $D/tables_vi.json $D/*.tar.gz $D/*.patch $D/run_shards.py
