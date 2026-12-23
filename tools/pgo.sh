#!/bin/sh
# Profile guided native build: usage tools/pgo.sh [output]
set -e
cd "$(dirname "$0")/.."
out=${1:-wizard-pgo}
data=$PWD/target/pgo
profdata=$(find "$(rustc --print sysroot)" -name llvm-profdata | head -1)
rm -rf "$data"
RUSTFLAGS="-C target-cpu=native -Cprofile-generate=$data" cargo build --release --features parallel-search,fixed-params --bin uci_binary --target-dir target/pgo-gen
python3 tools/bench.py target/pgo-gen/release/uci_binary 14
${profdata:-llvm-profdata} merge -o "$data/merged.profdata" "$data"
RUSTFLAGS="-C target-cpu=native -Cprofile-use=$data/merged.profdata" cargo build --release --features parallel-search,fixed-params --bin uci_binary --target-dir target/pgo-use
cp target/pgo-use/release/uci_binary "$out"
