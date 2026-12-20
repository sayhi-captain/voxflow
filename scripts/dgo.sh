#!/usr/bin/env bash
# Run any `go` command in the pinned toolchain container (no local Go needed).
#   scripts/dgo.sh test ./...      scripts/dgo.sh vet ./...      scripts/dgo.sh fmt
set -euo pipefail
cd "$(dirname "$0")/.."
IMG="${VOXFLOW_GO_IMAGE:-golang:1.24-bookworm}"
if [ "${1:-}" = "imports" ]; then shift; set -- go run golang.org/x/tools/cmd/goimports@v0.30.0 -w "${@:-.}"
elif [ "${1:-}" = "fmt" ]; then set -- gofmt -l -w .; elif [ "${1:-}" != "gofmt" ]; then set -- go "$@"; fi
exec docker run --rm -v "$PWD":/src -w /src \
  -v voxflow-gomod:/go/pkg/mod -v voxflow-gobuild:/root/.cache/go-build \
  -e CGO_ENABLED="${CGO_ENABLED:-0}" "$IMG" "$@"
