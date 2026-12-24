#!/usr/bin/env bash
# Rebuild libnb_llmfit_cabi.so + libllmfit_jni.so from llmfit-core (repo root).
set -euo pipefail
cd "$(dirname "$0")/.."   # bindings/java
export PATH="$HOME/.cargo/bin:$PATH"
JAVA_HOME="${JAVA_HOME:-$(dirname $(dirname $(readlink -f $(which javac))))}"
echo "== [1/3] cargo build --release (native/rust-cabi -> ../../../llmfit-core)"
cargo build --release --manifest-path native/rust-cabi/Cargo.toml
mkdir -p build/native
cp native/rust-cabi/target/release/libnb_llmfit_cabi.so build/native/
echo "== [2/3] link JNI bridge =="
g++ -O2 -fPIC -shared -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
  -Inative/rust-cabi/include native/jni/llmfit_jni.cpp \
  -Lbuild/native -lnb_llmfit_cabi -Wl,-rpath,'$ORIGIN' -o build/native/libllmfit_jni.so
echo "== [3/3] verify =="
ls -lh build/native/
nm -D build/native/libnb_llmfit_cabi.so | grep -c " T nb_" || true
echo "native build OK -> build/native/"
