#!/usr/bin/env bash
# Run the validation suite on this checkout inside a skasim runtime image.
#
#   validation/docker.sh [IMAGE] [-- run.py options]
#
#   validation/docker.sh                          # all cases, skasim:main-local
#   validation/docker.sh skasim:0.5.0-local -- --only catalogue --keep
#
# The checkout is mounted read-only at /src and put first on PYTHONPATH, so the
# image supplies the tools (Karabo, OSKAR, WSClean, CASA) and this checkout
# supplies skasim. Git state is read here, on the host, and passed in.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="skasim:main-local"
if [ "$#" -gt 0 ] && [ "$1" != "--" ]; then
    image="$1"
    shift
fi
[ "${1:-}" = "--" ] && shift

commit="$(git -C "$repo" rev-parse --short=12 HEAD)"
branch="$(git -C "$repo" rev-parse --abbrev-ref HEAD)"
dirty=0
[ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ] && dirty=1

out_root="$repo/validation-runs"
stamp="$(date -u +%Y%m%dT%H%M%SZ)-$commit"
mkdir -p "$out_root/$stamp"

tty=()
[ -t 1 ] && tty=(-t)

docker run --rm "${tty[@]}" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e PYTHONPATH=/src/src \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e VALIDATION_GIT_COMMIT="$commit" \
    -e VALIDATION_GIT_BRANCH="$branch" \
    -e VALIDATION_GIT_DIRTY="$dirty" \
    -e MPLCONFIGDIR=/tmp/mpl \
    -v "$repo:/src:ro" \
    -v "$out_root/$stamp:/out" \
    -w /src \
    "$image" python -m validation.run --out /out "$@" && status=0 || status=$?
echo "Host path: $out_root/$stamp"
exit "$status"
