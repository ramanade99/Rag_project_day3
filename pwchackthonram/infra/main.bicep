// Healthcare Graph RAG - Azure footprint: Container Apps + ACR + Blob + Cosmos DB (vector/DiskANN) + Redis + Log Analytics.
// NOTE: authored without access to an Azure subscription; run `az bicep build -f infra/main.bicep` and a what-if before use.
targetScope = 'resourceGroup'

@description('Short unique prefix (3-12 lowercase letters/digits)')
@minLength(3)
@maxLength(12)
param prefix string
param location string = resourceGroup().location
@description('Container image (set after `az acr build`; defaults to a placeholder so infra can be created first)')
param image string = 'mcr.microsoft.com/k8se/quickstart:latest'
@secure()
param apiKeys string
@secure()
param adminKey string
param minReplicas int = 2
param maxReplicas int = 20
@description('Embedding dimension of BAAI/bge-base-en-v1.5')
param embeddingDim int = 768

var uniq = uniqueString(resourceGroup().id, prefix)
var acrName = toLower('${prefix}acr${uniq}')
var stName = toLower('${prefix}st${take(uniq, 8)}')
var cosmosName = toLower('${prefix}-cosmos-${take(uniq, 6)}')
var redisName = '${prefix}-redis-${take(uniq, 6)}'

resource law 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${prefix}-law'
  location: location
  properties: { sku: { name: 'PerGB2018' }, retentionInDays: 30 }
}

resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  sku: { name: 'Standard' }
  properties: { adminUserEnabled: false }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: stName
  location: location
  sku: { name: 'Standard_ZRS' }
  kind: 'StorageV2'
  properties: { minimumTlsVersion: 'TLS1_2', allowBlobPublicAccess: false, supportsHttpsTrafficOnly: true, allowSharedKeyAccess: false }
}
resource blobSvc 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = { parent: storage, name: 'default' }
resource blobContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobSvc
  name: 'hcgrag'
  properties: { publicAccess: 'None' }
}

resource cosmos 'Microsoft.DocumentDB/databaseAccounts@2024-05-15' = {
  name: cosmosName
  location: location
  kind: 'GlobalDocumentDB'
  properties: {
    databaseAccountOfferType: 'Standard'
    locations: [ { locationName: location, failoverPriority: 0, isZoneRedundant: false } ]
    consistencyPolicy: { defaultConsistencyLevel: 'Session' }
    capabilities: [ { name: 'EnableNoSQLVectorSearch' } ]
    disableLocalAuth: true  // Entra ID (managed identity) only
    minimalTlsVersion: 'Tls12'
  }
}
resource cosmosDb 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases@2024-05-15' = {
  parent: cosmos
  name: 'hcgrag'
  properties: { resource: { id: 'hcgrag' } }
}
// Partitioned by hospital_tenant_id (tenant isolation, single-partition point reads). DiskANN vector index on /embedding.
resource graphContainer 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers@2024-05-15' = {
  parent: cosmosDb
  name: 'graph'
  properties: {
    resource: {
      id: 'graph'
      partitionKey: { paths: [ '/hospital_tenant_id' ], kind: 'Hash', version: 2 }
      vectorEmbeddingPolicy: {
        vectorEmbeddings: [ { path: '/embedding', dataType: 'float32', dimensions: embeddingDim, distanceFunction: 'cosine' } ]
      }
      indexingPolicy: {
        indexingMode: 'consistent'
        includedPaths: [ { path: '/*' } ]
        excludedPaths: [ { path: '/embedding/*' }, { path: '/"_etag"/?' } ]
        vectorIndexes: [ { path: '/embedding', type: 'diskANN' } ]
      }
    }
    options: { autoscaleSettings: { maxThroughput: 4000 } }
  }
}
resource telemetryContainer 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers@2024-05-15' = {
  parent: cosmosDb
  name: 'telemetry'
  properties: {
    resource: {
      id: 'telemetry'
      partitionKey: { paths: [ '/tenant' ], kind: 'Hash', version: 2 }
      defaultTtl: 2592000  // 30 days
    }
  }
}

resource redis 'Microsoft.Cache/redis@2024-03-01' = {
  name: redisName
  location: location
  properties: {
    sku: { name: 'Standard', family: 'C', capacity: 1 }
    enableNonSslPort: false
    minimumTlsVersion: '1.2'
    redisConfiguration: { 'maxmemory-policy': 'allkeys-lru' }
  }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-cae'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: { customerId: law.properties.customerId, sharedKey: law.listKeys().primarySharedKey }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${prefix}-hcgrag'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      ingress: { external: true, targetPort: 8000, transport: 'auto', allowInsecure: false }
      registries: [ { server: acr.properties.loginServer, identity: 'system' } ]
      secrets: [
        { name: 'api-keys', value: apiKeys }
        { name: 'admin-key', value: adminKey }
        { name: 'redis-url', value: 'rediss://:${redis.listKeys().primaryKey}@${redis.properties.hostName}:6380/0' }
      ]
    }
    template: {
      containers: [ {
        name: 'hcgrag'
        image: image
        resources: { cpu: json('2.0'), memory: '4Gi' }
        env: [
          { name: 'HCG_STORAGE_BACKEND', value: 'azure' }
          { name: 'HCG_AZURE_STORAGE_ACCOUNT_URL', value: storage.properties.primaryEndpoints.blob }
          { name: 'HCG_COSMOS_ENDPOINT', value: cosmos.properties.documentEndpoint }
          { name: 'HCG_COSMOS_DATABASE', value: 'hcgrag' }
          { name: 'HCG_EMBEDDING_BACKEND', value: 'bge' }
          { name: 'HCG_REDIS_URL', secretRef: 'redis-url' }
          { name: 'HCG_API_KEYS', secretRef: 'api-keys' }
          { name: 'HCG_ADMIN_KEY', secretRef: 'admin-key' }
          { name: 'WEB_CONCURRENCY', value: '2' }
        ]
        probes: [
          { type: 'Liveness', httpGet: { path: '/healthz', port: 8000 }, periodSeconds: 15 }
          { type: 'Readiness', httpGet: { path: '/readyz', port: 8000 }, periodSeconds: 10, initialDelaySeconds: 20 }
          { type: 'Startup', httpGet: { path: '/healthz', port: 8000 }, periodSeconds: 5, failureThreshold: 36 }
        ]
      } ]
      scale: {
        minReplicas: minReplicas
        maxReplicas: maxReplicas
        rules: [ { name: 'http-concurrency', http: { metadata: { concurrentRequests: '40' } } } ]
      }
    }
  }
}

// ---- RBAC for the app's managed identity -------------------------------------------------
var acrPull = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var blobContributor = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
resource raAcr 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: acr
  name: guid(acr.id, app.id, acrPull)
  properties: { principalId: app.identity.principalId, principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPull) }
}
resource raBlob 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: storage
  name: guid(storage.id, app.id, blobContributor)
  properties: { principalId: app.identity.principalId, principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', blobContributor) }
}
// Cosmos DB built-in "Data Contributor" data-plane role
resource raCosmos 'Microsoft.DocumentDB/databaseAccounts/sqlRoleAssignments@2024-05-15' = {
  parent: cosmos
  name: guid(cosmos.id, app.id, 'data-contributor')
  properties: {
    principalId: app.identity.principalId
    roleDefinitionId: '${cosmos.id}/sqlRoleDefinitions/00000000-0000-0000-0000-000000000002'
    scope: cosmos.id
  }
}

output fqdn string = app.properties.configuration.ingress.fqdn
output acrName string = acr.name
output acrLoginServer string = acr.properties.loginServer
output storageAccount string = storage.name
output cosmosEndpoint string = cosmos.properties.documentEndpoint
