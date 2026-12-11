#!/bin/bash
# Push the two private Kaggle datasets the BIRD kernels attach:
#   kazutojourney/bird-viedge-code : src/ scripts/ data/ (prepared BIRD json + MultiSpider few-shot pool; no ViText2SQL DBs)
#   kazutojourney/bird-dev-dbs     : BIRD dev_databases (11 DBs + database_description), only with "dbs"
# Usage: push_datasets.sh code "message"    |   push_datasets.sh dbs
set -e
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
ROOT=/data/work/kietda/local/NCKH/bird_viedge
STAGE=/data/work/kietda/local/NCKH/bird_viedge/kaggle/stage
what=$1; msg=${2:-update}
if [ "$what" = code ]; then
  D=$STAGE/code; rm -rf $D; mkdir -p $D
  cp -r $ROOT/src $ROOT/scripts $ROOT/data $D/
  find $D -name __pycache__ -prune -exec rm -rf {} +
  cat > $D/dataset-metadata.json <<J
{"title": "bird-viedge-code", "id": "kazutojourney/bird-viedge-code", "licenses": [{"name": "other"}],
 "description": "Private. ViEdge-SQL (BIRD port) code + prepared BIRD dev / MultiSpider few-shot pool."}
J
  if $K datasets status kazutojourney/bird-viedge-code >/dev/null 2>&1; then
    $K datasets version -p $D -m "$msg" --dir-mode zip
  else
    $K datasets create -p $D --dir-mode zip
  fi
elif [ "$what" = dbs ]; then
  D=$STAGE/dbs; rm -rf $D; mkdir -p $D
  cp -al /data/work/kietda/local/NCKH/data/BIRD_dev/dev_20240627/dev_databases $D/dev_databases   # hard links, no extra space
  cat > $D/dataset-metadata.json <<J
{"title": "bird-dev-dbs", "id": "kazutojourney/bird-dev-dbs", "licenses": [{"name": "CC-BY-SA-4.0"}],
 "description": "Private copy of the BIRD-SQL dev databases (bird-bench.github.io), for evaluation runs."}
J
  $K datasets create -p $D --dir-mode zip
else
  echo "usage: $0 code|dbs [message]"; exit 1
fi
