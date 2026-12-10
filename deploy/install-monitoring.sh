#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

helm upgrade --install monitoring kube-prometheus-stack \
  --repo https://prometheus-community.github.io/helm-charts --version 83.4.0 \
  -n monitoring --create-namespace -f values/monitoring.yaml --wait --timeout 8m
helm upgrade --install dcgm-exporter dcgm-exporter --repo https://nvidia.github.io/dcgm-exporter/helm-charts \
  --version 4.10.0 -n monitoring --set runtimeClassName=nvidia --set serviceMonitor.enabled=true \
  --wait --timeout 8m
helm upgrade --install opencost opencost --repo https://opencost.github.io/opencost-helm-chart \
  --version 2.5.35 -n opencost --create-namespace -f values/opencost.yaml --wait --timeout 8m
