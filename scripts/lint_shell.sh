#!/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../" && pwd)"

filelist=$(find "$PROJECT_ROOT/src" \( -name "*.[ch]pp" -or -name "*.cu" \) ! -name "clipper.[ch]pp" -type f)

for f in $filelist; do
  clang-format-6.0 -style="Google" -i "$f"
done

changelist=$(git status --porcelain -- "$filelist" | grep '^ M' | cut -c4-)

if [[ -n $changelist ]]; then
  echo "The following files have clang-format problems";
  for f in $changelist; do
    echo "$f"
  done
  exit 1
fi
