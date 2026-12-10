#!/usr/bin/env bash
set -euo pipefail

# Run on the dedicated Ubuntu GPU VM.
readonly k3s_version='v1.36.7+k3s1'
readonly helm_version='v3.20.0'

nvidia-smi
command -v nvidia-container-runtime
work_dir=$(mktemp -d)
trap 'rm -rf "$work_dir"' EXIT

curl --fail --silent --show-error --location --retry 3 \
  https://get.k3s.io -o "$work_dir/install-k3s.sh"
sudo env INSTALL_K3S_VERSION="$k3s_version" sh "$work_dir/install-k3s.sh" \
  server --disable=traefik --disable=servicelb --secrets-encryption

mkdir -p "$HOME/.kube"
sudo install -m 0600 -o "$(id -u)" -g "$(id -g)" \
  /etc/rancher/k3s/k3s.yaml "$HOME/.kube/config"
kubectl --kubeconfig "$HOME/.kube/config" wait --for=condition=Ready node --all --timeout=180s

archive="helm-${helm_version}-linux-amd64.tar.gz"
curl --fail --silent --show-error --location --retry 3 \
  "https://get.helm.sh/$archive" -o "$work_dir/$archive"
curl --fail --silent --show-error --location --retry 3 \
  "https://get.helm.sh/$archive.sha256sum" -o "$work_dir/$archive.sha256sum"
(
  cd "$work_dir"
  sha256sum --check "$archive.sha256sum"
  tar -xzf "$archive"
)
sudo install -m 0755 "$work_dir/linux-amd64/helm" /usr/local/bin/helm
