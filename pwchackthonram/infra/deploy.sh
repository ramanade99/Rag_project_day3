#!/usr/bin/env bash
# Deploy to Azure Container Apps.   Usage: infra/deploy.sh <resource-group> <prefix> [location]
# Prereqs: az CLI logged in, Docker not required (uses `az acr build`). Secrets are generated, never committed.
set -euo pipefail
RG=${1:?resource group}; PREFIX=${2:?prefix (3-12 chars)}; LOC=${3:-eastus}
API_KEYS=${HCG_API_KEYS:-"$(openssl rand -hex 16):hospital_A,$(openssl rand -hex 16):hospital_B"}
ADMIN_KEY=${HCG_ADMIN_KEY:-$(openssl rand -hex 24)}
cd "$(dirname "$0")/.."

az group create -n "$RG" -l "$LOC" >/dev/null
echo "[1/5] infrastructure (placeholder image)"
OUT=$(az deployment group create -g "$RG" -f infra/main.bicep -p prefix="$PREFIX" apiKeys="$API_KEYS" adminKey="$ADMIN_KEY" --query properties.outputs -o json)
ACR=$(jq -r .acrName.value <<<"$OUT"); LOGIN=$(jq -r .acrLoginServer.value <<<"$OUT"); ST=$(jq -r .storageAccount.value <<<"$OUT")
echo "[2/5] build image in ACR"
az acr build -r "$ACR" -t hcgrag:latest --build-arg WITH_BGE=true .
echo "[3/5] roll out image"
az deployment group create -g "$RG" -f infra/main.bicep -p prefix="$PREFIX" apiKeys="$API_KEYS" adminKey="$ADMIN_KEY" image="$LOGIN/hcgrag:latest" >/dev/null
FQDN=$(az deployment group show -g "$RG" -n main --query properties.outputs.fqdn.value -o tsv)
echo "[4/5] upload synthetic corpus to Blob (raw/<tenant>/...)"
for t in hospital_A hospital_B; do
  az storage blob upload-batch --auth-mode login --account-name "$ST" -d hcgrag -s "data/corpus/$t" --destination-path "raw/$t" --overwrite >/dev/null
done
echo "[5/5] ingest tenants"
for t in hospital_A hospital_B; do
  curl -sf -X POST "https://$FQDN/v1/admin/ingest" -H "X-Admin-Key: $ADMIN_KEY" -H 'content-type: application/json' -d "{\"tenant\":\"$t\"}" | jq -c '{tenant,chunks,triples,edges}'
done
echo; echo "Endpoint : https://$FQDN"; echo "UI       : https://$FQDN/ui/"; echo "API keys : $API_KEYS"; echo "Admin key: $ADMIN_KEY  (store in Key Vault; shown once)"
