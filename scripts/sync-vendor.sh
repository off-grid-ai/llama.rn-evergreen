#!/bin/bash
#
# Re-vendors vendor/ from the pins in vendor/VERSIONS.
#
# For each dependency:
#   1. clone (once) or fetch the upstream repo into $LLAMA_RN_CACHE_DIR
#   2. export the subset llama.rn builds, keeping the upstream directory layout
#      and file contents untouched. vendor/llama.cpp is also consumed by
#      llama.node through upstream's own CMake project, so it additionally
#      carries the build files and the desktop backends that project needs.
#   3. apply scripts/patches/<dep>/*.patch (-p1, paths relative to the tree).
#      A patch that no longer applies is rebased with a 3-way merge and
#      rewritten; only a real conflict fails the run.
#   4. regenerate the version files upstream normally produces at build time
#
# Before step 2 a drop gate checks that every commit made straight into
# vendor/<dep> since the last sync (the last commit that changed vendor/VERSIONS)
# is still in the incoming tree (upstream export + scripts/patches). If one would
# be overwritten, the run stops before touching vendor/ and lists them: land the
# change upstream or turn it into a scripts/patches/<dep>/*.patch first.
# LLAMA_RN_ALLOW_DROP=1 overrides. `--gate-only` runs just the gate for
# llama.cpp; SYNC_LLAMA_CPP_REPO / SYNC_LLAMA_CPP_REF try another repo or ref.
#
# Everything this script writes is committed. Builds and `npm run bootstrap`
# never run it, so CI always compiles the tree as checked in. Run it after
# editing vendor/VERSIONS or scripts/patches/.
# No `set -u`: empty manifest arrays are expanded indirectly (bash 3.2 compatible).
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="$ROOT_DIR/vendor"
PATCHES_DIR="$ROOT_DIR/scripts/patches"
CACHE_DIR="${LLAMA_RN_CACHE_DIR:-$HOME/.cache/llama.rn}"

# shellcheck source=../vendor/VERSIONS
source "$VENDOR_DIR/VERSIONS"

# Try a repo or ref before pinning it in VERSIONS (e.g. the drop gate on a fork branch)
LLAMA_CPP_REPO="${SYNC_LLAMA_CPP_REPO:-$LLAMA_CPP_REPO}"
LLAMA_CPP_REF="${SYNC_LLAMA_CPP_REF:-$LLAMA_CPP_REF}"

GATE_ONLY=""
[ "${1:-}" = "--gate-only" ] && GATE_ONLY=1

# ---------------------------------------------------------------------------
# Subset manifests. Paths are upstream pathspecs; a directory takes everything
# below it. Prefer listing files where upstream keeps unrelated siblings, so a
# new upstream file is opted in deliberately and a removed one fails loudly.
# ---------------------------------------------------------------------------

LLAMA_CPP_PATHS=(
  LICENSE

  # Upstream CMake project. llama.rn's builds list sources themselves
  # (cmake/rnllama-sources.cmake, llama-rn.podspec); llama.node builds this
  # tree with add_subdirectory(), so the project files are part of the subset.
  CMakeLists.txt
  cmake

  include
  src

  ggml/CMakeLists.txt
  ggml/cmake
  ggml/include
  ggml/src/CMakeLists.txt
  ggml/src/ggml.c
  ggml/src/ggml.cpp
  ggml/src/ggml-alloc.c
  ggml/src/ggml-alloc-impl.h
  ggml/src/ggml-backend.cpp
  ggml/src/ggml-backend-dl.cpp
  ggml/src/ggml-backend-dl.h
  ggml/src/ggml-backend-impl.h
  ggml/src/ggml-backend-meta.cpp
  ggml/src/ggml-backend-reg.cpp
  ggml/src/ggml-common.h
  ggml/src/ggml-ext-impl.h
  ggml/src/ggml-ext.cpp
  ggml/src/ggml-feats.h
  ggml/src/ggml-graph.cpp
  ggml/src/ggml-impl.h
  ggml/src/ggml-opt.cpp
  ggml/src/ggml-quants.c
  ggml/src/ggml-quants.h
  ggml/src/ggml-threading.cpp
  ggml/src/ggml-threading.h
  ggml/src/ggml-version.h.in
  ggml/src/gguf.cpp

  # ggml-cpu minus the arch dirs llama.rn/llama.node never target
  # (loongarch, powerpc, riscv, s390 and spacemit)
  ggml/src/ggml-cpu/CMakeLists.txt
  ggml/src/ggml-cpu/cmake
  ggml/src/ggml-cpu/arch-fallback.h
  ggml/src/ggml-cpu/binary-ops.cpp
  ggml/src/ggml-cpu/binary-ops.h
  ggml/src/ggml-cpu/common.h
  ggml/src/ggml-cpu/ggml-cpu-impl.h
  ggml/src/ggml-cpu/ggml-cpu.c
  ggml/src/ggml-cpu/ggml-cpu.cpp
  ggml/src/ggml-cpu/hbm.cpp
  ggml/src/ggml-cpu/hbm.h
  ggml/src/ggml-cpu/ops.cpp
  ggml/src/ggml-cpu/ops.h
  ggml/src/ggml-cpu/quants.c
  ggml/src/ggml-cpu/quants.h
  ggml/src/ggml-cpu/repack.cpp
  ggml/src/ggml-cpu/repack.h
  ggml/src/ggml-cpu/simd-gemm.h
  ggml/src/ggml-cpu/simd-mappings.h
  ggml/src/ggml-cpu/tiled
  ggml/src/ggml-cpu/traits.cpp
  ggml/src/ggml-cpu/traits.h
  ggml/src/ggml-cpu/unary-ops.cpp
  ggml/src/ggml-cpu/unary-ops.h
  ggml/src/ggml-cpu/vec.cpp
  ggml/src/ggml-cpu/vec.h
  ggml/src/ggml-cpu/amx
  ggml/src/ggml-cpu/kleidiai
  ggml/src/ggml-cpu/llamafile
  ggml/src/ggml-cpu/arch/arm
  ggml/src/ggml-cpu/arch/wasm
  ggml/src/ggml-cpu/arch/x86

  # Backends. llama.rn builds Metal, BLAS, OpenCL and Hexagon; llama.node
  # additionally builds CUDA, Vulkan and WebGPU (its WASM package).
  ggml/src/ggml-blas
  ggml/src/ggml-cuda
  ggml/src/ggml-hexagon
  ggml/src/ggml-metal
  ggml/src/ggml-opencl
  ggml/src/ggml-vulkan
  ggml/src/ggml-webgpu

  # All of common/: upstream's common/CMakeLists.txt lists every file, so the
  # CLI-only ones (arg, console, download, preset, ...) come along even though
  # llama.rn's own source lists leave them out.
  common

  tools/mtmd/CMakeLists.txt
  tools/mtmd/debug
  tools/mtmd/models
  # Every mtmd source and header, by glob (git archive pathspec): upstream adds
  # files here often (b12939: mtmd-helper-impl.h) and a missing one only
  # fails in the native builds. mtmd-cli.cpp is pruned below.
  'tools/mtmd/mtmd*.h'
  'tools/mtmd/mtmd*.cpp'

  # vendor/CMakeLists.txt adds every one of these; cpp-httplib and sheredom
  # are only reached through common/ (download.cpp, subproc.cpp).
  vendor/CMakeLists.txt
  vendor/cpp-httplib
  vendor/hash
  vendor/miniaudio
  vendor/nlohmann
  vendor/sheredom
  vendor/wuffs
)

# Exported by a directory pathspec above but not wanted.
LLAMA_CPP_PRUNE=(
  # Has its own main(); the builds compile every tools/mtmd/*.cpp.
  tools/mtmd/mtmd-cli.cpp
)

# Files that live inside the tree but are not upstream content: generated by
# this script (version files) or by builds (Metal embeds, HTP stubs). They are
# never deleted or overwritten by the export.
LLAMA_CPP_KEEP=(
  /ggml/src/ggml-version.h
  /src/llama-version.h
  /common/build-info.cpp
  /ggml/src/ggml-metal/ggml-metal-embed-*.s
  /ggml/src/ggml-hexagon/htp/v73/
)

CODEC_CPP_PATHS=(
  LICENSE
  include
  src
  # audio_lm.cpp + codec_common.h (+ utils/wav_io); tts_runner*.cpp are
  # excluded by the builds
  common
  # npy helpers used by the host test probes
  examples/utils
)
# codec.cpp's own llama.cpp submodule (exported as an empty directory)
CODEC_CPP_PRUNE=(
  common/third-party
)
CODEC_CPP_KEEP=()

OPENCL_HEADERS_PATHS=(
  LICENSE
  CL
)
OPENCL_HEADERS_PRUNE=()
OPENCL_HEADERS_KEEP=()

# Only what its CMake project needs to build libOpenCL.so (scripts/build-opencl.sh);
# README.md is referenced by its CPack config.
OPENCL_ICD_LOADER_PATHS=(
  LICENSE
  README.md
  CMakeLists.txt
  OpenCL.pc.in
  cmake
  include
  loader
)
OPENCL_ICD_LOADER_PRUNE=()
OPENCL_ICD_LOADER_KEEP=()

# ---------------------------------------------------------------------------

log() { printf '\n==> %s\n' "$*"; }

# Clone once into the cache, then only fetch when the pinned ref is unknown.
# A previous submodule checkout under .git/modules seeds the clone so nothing
# is downloaded twice.
ensure_repo() {
  local name="$1" url="$2" ref="$3"
  local repo="$CACHE_DIR/$name"

  if [ ! -d "$repo/.git" ]; then
    log "Cloning $url into $repo"
    mkdir -p "$CACHE_DIR"
    local seed="$ROOT_DIR/.git/modules/vendor/$name"
    if [ -d "$seed/objects" ]; then
      git clone --quiet --no-checkout --reference "$seed" --dissociate "$url" "$repo"
    else
      git clone --quiet --no-checkout "$url" "$repo"
    fi
  fi

  local commit=""
  if [[ "$ref" =~ ^[0-9a-f]{40}$ ]]; then
    git -C "$repo" cat-file -e "$ref^{commit}" 2>/dev/null && commit="$ref"
  else
    commit="$(git -C "$repo" rev-parse -q --verify "refs/tags/$ref^{commit}" 2>/dev/null || true)"
  fi
  if [ -z "$commit" ]; then
    log "Fetching $ref from $url"
    git -C "$repo" fetch --quiet origin "$ref"
    commit="$(git -C "$repo" rev-parse --verify FETCH_HEAD^{commit})"
  fi
  RESOLVED_COMMIT="$commit"
}

# Export the pinned subset into vendor/<name> (or into <dest>). Files upstream
# removed disappear; entries in KEEP survive.
export_subset() {
  local name="$1" commit="$2" prefix="$3"
  local paths_ref="${prefix}_PATHS[@]" prune_ref="${prefix}_PRUNE[@]" keep_ref="${prefix}_KEEP[@]"
  local paths=("${!paths_ref}") prune=("${!prune_ref}") keep=("${!keep_ref}")
  local repo="$CACHE_DIR/$name"
  local dest="${4:-$VENDOR_DIR/$name}"
  local tmp
  tmp="$(mktemp -d)"

  git -C "$repo" archive --format=tar "$commit" "${paths[@]}" | tar -xf - -C "$tmp"

  local p
  for p in "${prune[@]}"; do
    rm -rf "${tmp:?}/$p"
  done
  # git archive stamps files with the commit time. Keep rsync from carrying
  # that over (no -t): a file moving back to an older commit would otherwise
  # look older than its build objects and never recompile. --checksum leaves
  # unchanged files, and their mtimes, alone.
  local rsync_args=(-rlp --checksum --delete)
  for p in "${keep[@]}"; do
    rsync_args+=("--exclude=$p")
  done
  mkdir -p "$dest"
  rsync "${rsync_args[@]}" "$tmp/" "$dest/"
  rm -rf "$tmp"
}

# Patches left for a human, as ready-to-run update-patch.sh arguments.
FAILED_PATCHES=()

# Upstream commits a patch may have been written against, most likely first:
# the pin this run started from, then the pin at the llama.rn commit that last
# changed the patch file (the two differ once a failed sync has been committed).
patch_base_candidates() {
  local prefix="$1" patch_file="$2" prev_commit="$3"
  echo "$prev_commit"
  local rev
  rev="$(git -C "$ROOT_DIR" log -1 --format=%H -- "$patch_file" 2>/dev/null || true)"
  [ -n "$rev" ] || return 0
  git -C "$ROOT_DIR" show "$rev:vendor/VERSIONS" 2>/dev/null | sed -n "s/^${prefix}_COMMIT=//p" || true
}

# Filters a `git merge-file --diff3` result. A conflict with an empty base
# section means both sides only added lines at the same spot, typically one
# more entry at the end of the same list: keep both, upstream's first. Any
# other conflict keeps its markers. Exits 1 when markers remain.
resolve_added_lines() {
  awk '
    !side && /^<<<<<<< /                 { side = "ours"; ours = base = theirs = ""; head = $0; next }
    side == "ours" && /^\|\|\|\|\|\|\| / { side = "base"; mid = $0; next }
    side == "base" && /^=======$/        { side = "theirs"; next }
    side == "theirs" && /^>>>>>>> / {
      if (base == "") {
        printf "%s%s", theirs, ours
      } else {
        printf "%s\n%s%s\n%s=======\n%s%s\n", head, ours, mid, base, theirs, $0
        left++
      }
      side = ""; next
    }
    side == "ours"   { ours = ours $0 "\n"; next }
    side == "base"   { base = base $0 "\n"; next }
    side == "theirs" { theirs = theirs $0 "\n"; next }
    { print }
    END { exit left > 0 }
  '
}

# A patch stops applying when upstream changes the lines it touches or the
# ones around them. Redo it as a 3-way merge: "ours" is the patch applied to
# the upstream file it was written against, "theirs" the new upstream file.
# On success the vendored file holds the merge and the patch is regenerated
# from it. Returns 1 when a human has to merge; the vendored file then carries
# the conflict markers (or, without a usable base, a .rej next to it).
rebase_patch() {
  local name="$1" prefix="$2" patch_file="$3" prev_commit="$4"
  local repo="$CACHE_DIR/$name" dest="$VENDOR_DIR/$name"
  local label path tmp base_commit base_found=""
  label="$(basename "$patch_file")"
  path="$(sed -n 's|^+++ b/||p' "$patch_file" | head -n 1)"
  tmp="$(mktemp -d)"

  while read -r base_commit; do
    git -C "$repo" cat-file -e "$base_commit^{commit}" 2>/dev/null ||
      git -C "$repo" fetch --quiet origin "$base_commit" 2>/dev/null || continue
    git -C "$repo" show "$base_commit:$path" > "$tmp/base" 2>/dev/null || continue
    if patch -s -N -o "$tmp/ours" "$tmp/base" < "$patch_file" >/dev/null 2>&1; then
      base_found=1
      break
    fi
  done < <(patch_base_candidates "$prefix" "$patch_file" "$prev_commit")

  if [ -z "$base_found" ] || [ ! -f "$dest/$path" ]; then
    rm -rf "$tmp"
    echo "  patch: $label FAILED, no upstream version to merge from"
    patch -p1 -N -d "$dest" < "$patch_file" || true
    return 1
  fi

  # Exit status: number of conflicts, or 255 on error
  local conflicts=0 note="rebased onto upstream's changes"
  git merge-file -p --diff3 -L "llama.rn patch" -L "upstream, previous pin" -L "upstream, new pin" \
    "$tmp/ours" "$tmp/base" "$dest/$path" > "$tmp/merged" || conflicts=$?
  if [ "$conflicts" -ge 128 ]; then
    rm -rf "$tmp"
    echo "  patch: $label FAILED, git merge-file error"
    return 1
  fi

  local unresolved=0
  if [ "$conflicts" -gt 0 ]; then
    resolve_added_lines < "$tmp/merged" > "$tmp/resolved" || unresolved=1
    mv "$tmp/resolved" "$tmp/merged"
    note="$note, kept both sides where upstream added lines at the same spot"
  fi
  # cat keeps the vendored file's mode
  cat "$tmp/merged" > "$dest/$path"
  rm -rf "$tmp"

  if [ "$unresolved" -ne 0 ]; then
    echo "  patch: $label FAILED, conflict markers left in $path"
    return 1
  fi
  "$ROOT_DIR/scripts/update-patch.sh" "$name" "$path" "${label%.patch}" >/dev/null || return 1
  if [ -f "$patch_file" ]; then
    echo "  patch: $label ($note)"
  else
    echo "  patch: $label (dropped, upstream now has the change)"
  fi
}

# Applies every patch of a dependency, rebasing the ones that no longer apply.
# Failures are collected instead of aborting, so the tree ends up as complete
# as it can be and one run reports everything that needs fixing.
apply_patches() {
  local name="$1" prefix="$2" prev_commit="$3"
  local dest="$VENDOR_DIR/$name"
  local dir="$PATCHES_DIR/$name"
  [ -d "$dir" ] || return 0

  local patch_file failed=0
  for patch_file in "$dir"/*.patch; do
    [ -e "$patch_file" ] || continue
    if patch -p1 -N -s -d "$dest" --dry-run < "$patch_file" >/dev/null 2>&1; then
      echo "  patch: $(basename "$patch_file")"
      patch -p1 -N -d "$dest" < "$patch_file"
    elif ! rebase_patch "$name" "$prefix" "$patch_file" "$prev_commit"; then
      failed=1
      FAILED_PATCHES+=("$name $(sed -n 's|^+++ b/||p' "$patch_file" | head -n 1) $(basename "$patch_file" .patch)")
    fi
  done
  find "$dest" -name '*.orig' -delete
  # A .rej is what is left to fix by hand; anything else is stale
  [ "$failed" -ne 0 ] || find "$dest" -name '*.rej' -delete
}

# Rewrite <PREFIX>_COMMIT in VERSIONS so the pin is reproducible even if the
# ref was a branch or a tag that later moves.
record_commit() {
  local prefix="$1" commit="$2"
  local tmp
  tmp="$(mktemp)"
  sed "s/^${prefix}_COMMIT=.*/${prefix}_COMMIT=${commit}/" "$VENDOR_DIR/VERSIONS" > "$tmp"
  mv "$tmp" "$VENDOR_DIR/VERSIONS"
}

# Lines a vendor commit added that are still in vendor/ at HEAD but not in the
# incoming tree. Prints "<count> line(s) missing, first: <file>: <line>", or
# nothing. Lines a later commit changed again are left to that commit's check.
gate_missing_lines() {  # <vendor dir> <commit diff> <incoming tree> <tmp dir>
  local vdir="$1" diff="$2" tree="$3" tmp="$4" f rel n=0 first="" missing
  norm() { sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | LC_ALL=C sort -u; }
  while read -r f; do
    rel="${f#"$vdir"/}"
    awk -v F="b/$f" '$1 == "+++" { on = ($2 == F); next } on && /^\+/ { print substr($0, 2) }' "$diff" |
      norm | awk 'length($0) >= 12' > "$tmp/added"
    [ -s "$tmp/added" ] || continue
    git -C "$ROOT_DIR" show "HEAD:$f" 2>/dev/null | norm > "$tmp/now" || true
    if [ -f "$tree/$rel" ]; then norm < "$tree/$rel" > "$tmp/incoming"; else : > "$tmp/incoming"; fi
    missing="$(LC_ALL=C comm -12 "$tmp/added" "$tmp/now" | LC_ALL=C comm -23 - "$tmp/incoming")"
    [ -n "$missing" ] || continue
    n=$((n + $(wc -l <<< "$missing")))
    [ -n "$first" ] || first="$rel: $(head -n 1 <<< "$missing" | cut -c1-100)"
  done < <(sed -n 's|^+++ b/||p' "$diff")
  [ "$n" -eq 0 ] || echo "$n line(s) missing, first: $first"
}

# Drop gate: commits made straight into vendor/<name> since the last sync must
# survive this one. The incoming tree (export + patches) is built in a temp dir;
# each commit's vendor diff must reverse-apply to it, or else every line it
# added that is still at HEAD must be in it. Returns 1 with the list otherwise.
drop_gate() {
  local name="$1" prefix="$2" commit="$3"
  local vdir="vendor/$name" base commits repo_var="${prefix}_REPO"
  base="$(git -C "$ROOT_DIR" log -1 --format=%H -- vendor/VERSIONS)"
  [ -n "$base" ] || return 0
  commits="$(git -C "$ROOT_DIR" rev-list --reverse "$base..HEAD" -- "$vdir")"
  if [ -z "$commits" ]; then
    echo "  drop gate: no commits in $vdir since the last sync"
    return 0
  fi

  local tmp p c miss strip
  tmp="$(mktemp -d)"
  export_subset "$name" "$commit" "$prefix" "$tmp/tree"
  for p in "$PATCHES_DIR/$name"/*.patch; do
    [ -e "$p" ] || continue
    patch -p1 -N -s -d "$tmp/tree" < "$p" >/dev/null 2>&1 || true
  done

  # a/vendor/<name>/... -> strip 3 components
  strip=$(( $(tr -cd / <<< "$vdir" | wc -c) + 2 ))
  local dropped=() n=0
  for c in $commits; do
    git -C "$ROOT_DIR" show --format= "$c" -- "$vdir" > "$tmp/c.diff"
    [ -s "$tmp/c.diff" ] || continue
    n=$((n + 1))
    if (cd "$tmp/tree" && git apply --check -R -p"$strip" "$tmp/c.diff") >/dev/null 2>&1; then
      continue
    fi
    miss="$(gate_missing_lines "$vdir" "$tmp/c.diff" "$tmp/tree" "$tmp")"
    [ -n "$miss" ] || continue
    dropped+=("$(git -C "$ROOT_DIR" log -1 --format='%h %s' "$c" | cut -c1-110)")
    dropped+=("      $miss")
  done
  rm -rf "$tmp"

  if [ "${#dropped[@]}" -eq 0 ]; then
    echo "  drop gate: all $n commit(s) in $vdir since $(git -C "$ROOT_DIR" rev-parse --short "$base") are in the incoming tree"
    return 0
  fi
  echo "  drop gate: FAILED, this sync would drop $(( ${#dropped[@]} / 2 )) of $n commit(s) made in $vdir since $(git -C "$ROOT_DIR" rev-parse --short "$base"):" >&2
  printf '    %s\n' "${dropped[@]}" >&2
  echo "  Land them in ${!repo_var:-upstream} or add them to scripts/patches/$name/, then run again (LLAMA_RN_ALLOW_DROP=1 overrides)." >&2
  [ -n "${LLAMA_RN_ALLOW_DROP:-}" ] && return 0
  return 1
}

sync_dep() {
  local name="$1" prefix="$2"
  local repo_var="${prefix}_REPO" ref_var="${prefix}_REF"

  local commit_var="${prefix}_COMMIT"
  local prev_commit="${!commit_var}"

  log "Syncing $name @ ${!ref_var}"
  ensure_repo "$name" "${!repo_var}" "${!ref_var}"
  echo "  commit: $RESOLVED_COMMIT"
  drop_gate "$name" "$prefix" "$RESOLVED_COMMIT" || exit 1
  [ -z "$GATE_ONLY" ] || return 0
  export_subset "$name" "$RESOLVED_COMMIT" "$prefix"
  # Recorded before patching: update-patch.sh diffs against this pin, also
  # when a patch below is left for a human to fix
  record_commit "$prefix" "$RESOLVED_COMMIT"
  apply_patches "$name" "$prefix" "$prev_commit"
}

# llama.cpp derives these from its own CMake project and git history; llama.rn
# compiles the sources directly, so fill the upstream templates here.
generate_llama_cpp_version_files() {
  local repo="$CACHE_DIR/llama.cpp"
  local dest="$VENDOR_DIR/llama.cpp"
  local commit
  commit="$(sed -n 's/^LLAMA_CPP_COMMIT=//p' "$VENDOR_DIR/VERSIONS")"

  local build_number build_commit
  build_number="$(git -C "$repo" rev-list --count "$commit")"
  build_commit="$(git -C "$repo" rev-parse --short=7 "$commit")"

  # sed program filling @<PREFIX>_VERSION@ and @<PREFIX>_VERSION_{MAJOR,MINOR,PATCH}@
  # from the set(<PREFIX>_VERSION_* N) lines of an upstream CMakeLists.txt
  cmake_version_sed() {  # <CMakeLists.txt path in upstream> <PREFIX>
    local file="$1" prefix="$2" major minor patch
    local content
    content="$(git -C "$repo" show "$commit:$file")"
    major="$(sed -n "s/^set(${prefix}_VERSION_MAJOR \([0-9][0-9]*\))$/\1/p" <<< "$content")"
    minor="$(sed -n "s/^set(${prefix}_VERSION_MINOR \([0-9][0-9]*\))$/\1/p" <<< "$content")"
    patch="$(sed -n "s/^set(${prefix}_VERSION_PATCH \([0-9][0-9]*\))$/\1/p" <<< "$content")"
    if [ -z "$major" ] || [ -z "$minor" ] || [ -z "$patch" ]; then
      echo "Failed to read ${prefix}_VERSION_* from upstream $file" >&2
      exit 1
    fi
    printf 's|@%s_VERSION@|%s|g\n' "$prefix" "$major.$minor.$patch-dev"
    printf 's|@%s_VERSION_MAJOR@|%s|g\n' "$prefix" "$major"
    printf 's|@%s_VERSION_MINOR@|%s|g\n' "$prefix" "$minor"
    printf 's|@%s_VERSION_PATCH@|%s|g\n' "$prefix" "$patch"
  }
  local llama_version_sed ggml_version_sed
  llama_version_sed="$(cmake_version_sed CMakeLists.txt LLAMA)"
  ggml_version_sed="$(cmake_version_sed ggml/CMakeLists.txt GGML)"

  log "Generating version files (build $build_number, commit $build_commit)"
  sed -e "$llama_version_sed" \
      -e "s|@LLAMA_BUILD_COMMIT@|$build_commit|g" \
      "$dest/src/llama-version.h.in" > "$dest/src/llama-version.h"
  sed -e "$ggml_version_sed" \
      -e "s|@GGML_BUILD_COMMIT@|$build_commit|g" \
      "$dest/ggml/src/ggml-version.h.in" > "$dest/ggml/src/ggml-version.h"
  sed -e "s|@LLAMA_BUILD_NUMBER@|$build_number|g" \
      -e "s|@LLAMA_BUILD_COMMIT@|$build_commit|g" \
      -e "s|@BUILD_COMPILER@|unknown|g" \
      -e "s|@BUILD_TARGET@|unknown|g" \
      "$dest/common/build-info.cpp.in" > "$dest/common/build-info.cpp"

  # A placeholder upstream adds to a template would otherwise only surface as
  # a compile error in the builds
  if grep -n '@[A-Za-z0-9_]*@' "$dest/src/llama-version.h" "$dest/ggml/src/ggml-version.h" "$dest/common/build-info.cpp"; then
    echo "Unfilled placeholder in a generated version file, teach generate_llama_cpp_version_files about it" >&2
    exit 1
  fi

  cat > "$ROOT_DIR/src/version.ts" <<TS
export const BUILD_NUMBER = '$build_number'
export const BUILD_COMMIT = '$build_commit'
TS
}

# cpp/rn-decision.* is a port of llama-server's decision code, which is not vendored:
# warn when the pinned upstream changes the files it was ported from
check_decision_port() {
  local repo="$CACHE_DIR/llama.cpp"
  local header="$ROOT_DIR/cpp/rn-decision.h"
  local commit path blob current
  commit="$(sed -n 's/^LLAMA_CPP_COMMIT=//p' "$VENDOR_DIR/VERSIONS")"
  while read -r path blob; do
    current="$(git -C "$repo" rev-parse -q --verify "$commit:$path" 2>/dev/null || echo missing)"
    if [[ "$current" != "$blob" ]]; then
      echo "  WARNING: upstream $path changed since cpp/rn-decision was ported ($blob -> $current)," >&2
      echo "           review: git -C $repo diff $blob $current" >&2
    fi
  done < <(sed -n 's|^// upstream-blob: ||p' "$header")
}

sync_dep llama.cpp LLAMA_CPP
if [ -n "$GATE_ONLY" ]; then
  exit 0
fi
generate_llama_cpp_version_files
check_decision_port
sync_dep codec.cpp CODEC_CPP
sync_dep OpenCL-Headers OPENCL_HEADERS
sync_dep OpenCL-ICD-Loader OPENCL_ICD_LOADER

if [ "${#FAILED_PATCHES[@]}" -gt 0 ]; then
  log "Some patches need a manual rebase. Fix each vendored file, then run:"
  for failed_patch in "${FAILED_PATCHES[@]}"; do
    echo "  scripts/update-patch.sh $failed_patch"
  done
  echo "and run this script again."
  exit 1
fi

log "Done. Review with: git status vendor scripts/patches src/version.ts"
