#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
image=token-factory:0.1.14
context="$(mktemp -d)"
trap 'rm -rf "$context"' EXIT

if [[ -r /etc/ssl/certs/ca-certificates.crt ]]; then
  bundle=/etc/ssl/certs/ca-certificates.crt
elif [[ -r /etc/ssl/cert.pem ]]; then
  bundle=/etc/ssl/cert.pem
else
  echo 'No system CA bundle at /etc/ssl/certs/ca-certificates.crt or /etc/ssl/cert.pem' >&2
  exit 1
fi

cp "$bundle" "$context/ca-certificates.crt"
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags='-s -w' -o "$context/token-factory" .
docker build --platform linux/amd64 --tag "$image" --file Dockerfile "$context"
