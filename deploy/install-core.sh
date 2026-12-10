#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

kubectl get runtimeclass nvidia
kubectl label node --all gpu=on --overwrite

helm upgrade --install hami hami --repo https://project-hami.github.io/HAMi \
  --version 2.11.1 -n hami-system --create-namespace -f values/hami.yaml \
  --wait --timeout 8m

kubectl apply --server-side -f https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.7.0/standard-install.yaml
kubectl apply --server-side -f https://github.com/kubernetes-sigs/lws/releases/download/v0.10.0/manifests.yaml
kubectl -n lws-system scale deployment lws-controller-manager --replicas=1
kubectl -n lws-system set resources deployment lws-controller-manager --requests=cpu=100m,memory=256Mi

helm upgrade --install cert-manager cert-manager --repo https://charts.jetstack.io \
  --version v1.17.0 -n cert-manager --create-namespace --set crds.enabled=true \
  --wait --timeout 8m

helm upgrade --install kserve-llmisvc-crd oci://ghcr.io/kserve/charts/kserve-llmisvc-crd \
  --version v0.21.0 -n kserve --create-namespace --wait --timeout 8m
helm upgrade --install kserve-llmisvc-resources oci://ghcr.io/kserve/charts/kserve-llmisvc-resources \
  --version v0.21.0 -n kserve -f values/kserve.yaml --wait --timeout 8m
helm upgrade --install kserve-runtime-configs oci://ghcr.io/kserve/charts/kserve-runtime-configs \
  --version v0.21.0 -n kserve --set kserve.llmisvcConfigs.enabled=true --wait --timeout 8m

# KServe installs the transitional CRDs and llm-d CRDs. Apply the final GIE
# bundle after the chart so AgentGateway discovers the final stable schema.
kubectl apply --server-side --force-conflicts \
  -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/manifests.yaml
helm upgrade --install agentgateway-crds oci://cr.agentgateway.dev/charts/agentgateway-crds \
  --version v1.8.1 -n agentgateway-system --create-namespace --wait --timeout 8m
helm upgrade --install agentgateway oci://cr.agentgateway.dev/charts/agentgateway \
  --version v1.8.1 -n agentgateway-system -f values/agentgateway.yaml --wait --timeout 8m
