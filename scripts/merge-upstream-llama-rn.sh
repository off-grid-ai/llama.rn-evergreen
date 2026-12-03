#!/bin/bash
#
# Nightly step 1 of 2: merge mybigday/llama.rn main into the current branch, so
# the fork carries upstream's features and fixes. Step 2 (update-llama-cpp.sh)
# then syncs llama.cpp and re-vendors it with our patches.
#
# Conflicts in paths this fork rebuilds or owns resolve to our side:
#   vendor/                    re-vendored from llama.cpp by the next step
#   scripts/patches/           ours target a newer llama.cpp than upstream's
#   package.json, lockfile,    our own version scheme
#   src/version.ts
#   .github/workflows/, README our own CI and docs
# A conflict anywhere else is real source (cpp/, src/, ios/, android/, ...):
# the merge is aborted and the script exits non-zero, naming the files, so the
# nightly PR says what to merge by hand.
set -euo pipefail

UPSTREAM_URL="${LLAMA_RN_UPSTREAM_URL:-https://github.com/mybigday/llama.rn.git}"
UPSTREAM_REF="${LLAMA_RN_UPSTREAM_REF:-main}"

OURS_PATTERNS=(
  'vendor/*'
  'scripts/patches/*'
  'package.json'
  'package-lock.json'
  'src/version.ts'
  '.github/workflows/*'
  'README.md'
)

echo "🔍 Fetching $UPSTREAM_URL $UPSTREAM_REF..."
git fetch --no-tags "$UPSTREAM_URL" "$UPSTREAM_REF"
UPSTREAM_SHA=$(git rev-parse FETCH_HEAD)

if git merge-base --is-ancestor "$UPSTREAM_SHA" HEAD; then
  echo "✅ Already contains upstream llama.rn ${UPSTREAM_SHA:0:8}"
  exit 0
fi

echo "📥 Merging upstream llama.rn ${UPSTREAM_SHA:0:8} ($(git rev-list --count "HEAD..$UPSTREAM_SHA") commits)"
MESSAGE="chore: merge upstream llama.rn ${UPSTREAM_SHA:0:8}"
if git merge --no-ff --no-edit -m "$MESSAGE" "$UPSTREAM_SHA"; then
  echo "🚀 Merged cleanly"
  exit 0
fi

ours_wins() {
  local path="$1" pattern
  for pattern in "${OURS_PATTERNS[@]}"; do
    # shellcheck disable=SC2053 # glob match on purpose
    [[ "$path" == $pattern ]] && return 0
  done
  return 1
}

UNRESOLVED=()
while IFS= read -r -d '' path; do
  if ours_wins "$path"; then
    if git cat-file -e "HEAD:$path" 2>/dev/null; then
      git checkout --ours -- "$path"
      git add -- "$path"
    else
      git rm -q --cached -- "$path"
      rm -f -- "$path"
    fi
  else
    UNRESOLVED+=("$path")
  fi
done < <(git diff --name-only --diff-filter=U -z)

if [[ ${#UNRESOLVED[@]} -gt 0 ]]; then
  git merge --abort
  echo "❌ Upstream llama.rn conflicts in source; merge ${UPSTREAM_SHA:0:8} by hand:" >&2
  printf '  %s\n' "${UNRESOLVED[@]}" >&2
  exit 1
fi

git commit -q --no-edit -m "$MESSAGE" -m "Conflicts in vendor/, patches, version files, workflows and README kept ours."
echo "🚀 Merged; conflicts in rebuilt or fork-owned paths kept ours"
