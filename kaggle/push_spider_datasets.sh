#!/bin/bash
# Private Kaggle datasets for the Spider kernel:
#   kazutojourney/spider-viedge-code : src/ scripts/ data_spider/ (Spider dev + train pool + tables, English)
#   kazutojourney/spider-dev-dbs     : the 20 Spider dev databases
# Usage: push_spider_datasets.sh code "message" | push_spider_datasets.sh dbs
set -e
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
ROOT=/data/work/kietda/local/NCKH/bird_viedge
SPIDER=/data/work/kietda/local/NCKH/data/spider_data
STAGE=$ROOT/kaggle/stage_spider
what=$1; msg=${2:-update}
if [ "$what" = code ]; then
  D=$STAGE/code; rm -rf $D; mkdir -p $D
  cp -r $ROOT/src $ROOT/scripts $ROOT/data_spider $D/
  find $D -name __pycache__ -prune -exec rm -rf {} +
  cat > $D/dataset-metadata.json <<J
{"title": "spider-viedge-code", "id": "kazutojourney/spider-viedge-code", "licenses": [{"name": "other"}],
 "description": "Private. ViEdge-SQL code + prepared English Spider dev / train few-shot pool."}
J
  if $K datasets status kazutojourney/spider-viedge-code >/dev/null 2>&1; then
    $K datasets version -p $D -m "$msg" --dir-mode zip
  else
    $K datasets create -p $D --dir-mode zip
  fi
elif [ "$what" = dbs ]; then
  D=$STAGE/dbs; rm -rf $D; mkdir -p $D/database
  for db in $(python3 -c "import json; print(' '.join(sorted({x['db_id'] for x in json.load(open('$SPIDER/dev.json'))})))"); do
    cp -al $SPIDER/database/$db $D/database/$db
  done
  cat > $D/dataset-metadata.json <<J
{"title": "spider-dev-dbs", "id": "kazutojourney/spider-dev-dbs", "licenses": [{"name": "CC-BY-SA-4.0"}],
 "description": "Private copy of the 20 Spider dev databases (yale-lily.github.io/spider), for evaluation runs."}
J
  $K datasets create -p $D --dir-mode zip
else
  echo "usage: $0 code|dbs [message]"; exit 1
fi
