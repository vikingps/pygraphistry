#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data build evidence
export PATH="$PWD/.venv/bin:$PATH"
for ext in properties stats md5sums; do
    file="uk-2007-05.$ext"
    if [[ ! -e "data/$file" ]]; then
        curl -fsSL --retry 3 "http://data.law.di.unimi.it/webdata/uk-2007-05/$file" -o "data/$file.part"
        mv "data/$file.part" "data/$file"
    fi
done
python src/download.py graph
python src/download.py urls.gz
(cd data && sha256sum -c ../reference/SHA256SUMS)
bash src/setup.sh
bash src/prepare.sh graph
bash src/prepare.sh urls
c++ -O3 -std=c++17 -march=native -fopenmp -shared -fPIC src/crawl.cpp -o build/crawl.so
c++ -O3 -std=c++17 -march=native -shared -fPIC src/witness.cpp -o build/witness.so
c++ -O3 -std=c++17 src/url_pack.cpp -o build/url_pack
if [[ ! -e data/layout/urlpack.complete ]]; then build/url_pack data/layout 16; fi
python src/cases.py
bash src/oracle.sh --self-test
bash src/oracle.sh
if [[ ! -f evidence/holdout/oracle.json ]]; then python src/holdout_reference.py; fi
cmp reference/oracle.json evidence/oracle.json
cmp reference/census-oracle.json evidence/census-oracle.json
cmp reference/holdout-oracle.json evidence/holdout/oracle.json
cmp reference/holdout-provenance.json evidence/holdout/provenance.json
