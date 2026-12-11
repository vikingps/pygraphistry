#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
mkdir -p tools build
jdk_url='https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/OpenJDK17U-jdk_x64_linux_hotspot_17.0.21.1_2.tar.gz'
maven_url='https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/3.9.9/apache-maven-3.9.9-bin.tar.gz'
for var in jdk maven; do
    dest="tools/$var"
    [[ -x "$dest/bin/java" || -x "$dest/bin/mvn" ]] && continue
    url_var="${var}_url"
    url=${!url_var}
    curl --fail --location --retry 3 --continue-at - "$url" -o "$dest.tgz"
    if [[ "$var" == jdk ]]; then
        expected=$(curl --fail -Ls "$url.sha256.txt" | awk 'NR==1 {print $1}')
        echo "$expected  $dest.tgz" | sha256sum -c -
    else
        expected=$(curl --fail -Ls "$url.sha512")
        echo "$expected  $dest.tgz" | sha512sum -c -
    fi
    mkdir -p "$dest"
    tar -xf "$dest.tgz" -C "$dest" --strip-components=1
done
export JAVA_HOME=$base/tools/jdk
tools/maven/bin/mvn -B -q -f src/pom.xml "-Dmaven.repo.local=$base/tools/repository" org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath "-Dmdep.outputFile=$base/build/classpath"
