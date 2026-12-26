#!/usr/bin/env bash
# Build + install org.bytedeco:llmfit{,-native,-parent}:1.1.27-1.5.14 to ~/.m2
set -euo pipefail
cd "$(dirname "$0")/.."
mvn -q clean install -DskipTests
echo "== artifacts =="
ls -lh llmfit/target/*.jar llmfit-native/target/*.jar
