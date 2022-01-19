#!/bin/bash

set -e

if [ -x "$(command -v clang-format)" ]; then
  CLANG_FORMAT_BIN="clang-format"
elif [ -x "$(command -v clang-format-10)" ]; then
  CLANG_FORMAT_BIN="clang-format-10"
else
  echo "Can not find clang-format executable"
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "$0")/../" && pwd)"

filelist=$(find "$PROJECT_ROOT/src" \( -name "*.[ch]pp" -or -name "*.cu" \) ! -name "clipper.[ch]pp" -type f)

for f in $filelist; do
  ${CLANG_FORMAT_BIN} -style=file -i "$f"
  changed=$(git status --porcelain -- "$f" | grep '^ M' | cut -c4-)
  if [[ -n $changed ]]; then
    changelist+=("${changed}")
  fi
done

if [[ ${#changelist[@]} -gt 0 ]]; then
  echo "The following files have clang-format problems"
  for f in "${changelist[@]}"; do
    echo "$f"
  done
  if [[ -n $CI_TOKEN ]]; then
    export REMOTE_REPO="$(echo "$CI_REPOSITORY_URL" | sed -e "s|.*@\(.*\)|https://oauth2:$CI_TOKEN@\1|")"
    git config --global user.email "$GITLAB_USER_EMAIL"
    git config --global user.name "$GITLAB_USER_NAME"
    git checkout -b $CI_JOB_ID && git add -u && git commit -m "ci: auto lint"
    git push $REMOTE_REPO $CI_JOB_ID:$CI_COMMIT_REF_NAME
    echo "Auto lint commit has been pushed to your branch"
  fi
  exit 1
fi
