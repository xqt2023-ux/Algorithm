#!/bin/bash

set -e

if [ -x "$(command -v clang-format)" ]; then
  CLANG_FORMAT_BIN="clang-format"
elif [ -x "$(command -v clang-format-12)" ]; then
  CLANG_FORMAT_BIN="clang-format-12"
else
  echo "Can not find clang-format executable"
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "$0")/../" && pwd)"

for f in $(git ls-files $PROJECT_ROOT); do
  if [[ "$f" =~ .*\.([ch]pp|cu)$ ]] && [[ ! "$f" =~ .*clipper\.[ch]pp$ ]]; then
    ${CLANG_FORMAT_BIN} -style=file -i "$PROJECT_ROOT/$f"
    changed=$(git ls-files -m "$PROJECT_ROOT/$f")
    if [[ -n $changed ]]; then
      changelist+=("${changed}")
    fi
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
