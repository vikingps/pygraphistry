#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build data/layout evidence
data=data/uk-2007-05
if [[ "$1" == graph ]]; then
    cat "$data.md5sums" | awk '$2=="uk-2007-05.graph" || $2=="uk-2007-05.properties"' | (cd data && md5sum -c -)
    classpath=$(cat build/classpath)
    tools/jdk/bin/javac -cp "$classpath" -d build src/Expand.java
    if [[ ! -e data/layout/complete ]]; then
        tools/jdk/bin/java -Xmx1500m -cp "build:$classpath" Expand "$data" data/layout
    fi
elif [[ "$1" == urls ]]; then
    if [[ ! -e data/layout/urls.complete ]]; then
        (cd data && awk '$2=="uk-2007-05.urls.gz"' uk-2007-05.md5sums | md5sum -c -)
        c++ -O3 -std=c++17 src/url_index.cpp -lz -o build/url_index
        build/url_index "$data.urls.gz" data/layout/urls.bin data/layout/url.u64 105896555 > data/layout/urls.receipt
        mv data/layout/urls.receipt data/layout/urls.complete
    fi
else
    exit 2
fi
