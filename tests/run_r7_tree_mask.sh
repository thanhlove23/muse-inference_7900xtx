#!/bin/sh
set -eu
et=${1:?patched ExecuTorch checkout}
out=${2:?test output directory}
mkdir -p "$out"
"${CXX:-c++}" -std=c++17 -O2 -I"$et" "$(dirname "$0")/r7_tree_mask.cpp" -o "$out/r7_tree_mask"
"$out/r7_tree_mask"
