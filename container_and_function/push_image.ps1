# push_image.ps1
# Push the Docker image to Azure Container Registry (ACR)

$ImageName = "<your-image-name>"  # should match image_build.ps1
$Version = "1.11.0"   # should match image_build.ps1
$ACRName = "<your-acr-name>"

Write-Host "=== Azure Container Registry Push Script ===" -ForegroundColor Cyan
Write-Host ""

# Step 1: Check Azure login status and login if needed
Write-Host "[1/6] Checking Azure login status..." -ForegroundColor Yellow
$azAccount = az account show 2>$null | ConvertFrom-Json
if (-not $azAccount) {
    Write-Host "Not logged in to Azure. Initiating login..." -ForegroundColor Yellow
    az login
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Azure login failed" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "Already logged in as: $($azAccount.user.name)" -ForegroundColor Green
    Write-Host "Subscription: $($azAccount.name)" -ForegroundColor Green
}

# Uncomment and modify if you need to set a specific subscription:
# az account set --subscription "<your-subscription-name-or-id>"

Write-Host ""

# Step 2: Get ACR login server (handles unique suffixes)
Write-Host "[2/6] Fetching ACR login server..." -ForegroundColor Yellow
$ACRLoginServer = az acr show --name $ACRName --query loginServer --output tsv
if ($LASTEXITCODE -ne 0 -or -not $ACRLoginServer) {
    Write-Host "Failed to get ACR login server. Check ACR name and permissions." -ForegroundColor Red
    exit 1
}
Write-Host "ACR login server: $ACRLoginServer" -ForegroundColor Green
Write-Host ""

# Step 3: Log Docker into ACR
Write-Host "[3/6] Logging Docker into ACR: $ACRName..." -ForegroundColor Yellow
az acr login --name $ACRName
if ($LASTEXITCODE -ne 0) {
    Write-Host "ACR login failed. Ensure you have AcrPush role assigned." -ForegroundColor Red
    Write-Host "Go to Azure Portal -> Container Registry -> Access control (IAM) -> Add role assignment" -ForegroundColor Yellow
    exit 1
}
Write-Host "ACR login succeeded" -ForegroundColor Green
Write-Host ""

# Step 4: Verify local image exists
Write-Host "[4/6] Verifying local image exists..." -ForegroundColor Yellow
$localImage = docker images --format "{{.Repository}}:{{.Tag}}" | Where-Object { $_ -eq "${ImageName}:${Version}" }
if (-not $localImage) {
    Write-Host "Local image '${ImageName}:${Version}' not found." -ForegroundColor Red
    Write-Host "Please run image_build.ps1 first." -ForegroundColor Yellow
    exit 1
}
Write-Host "Found local image: ${ImageName}:${Version}" -ForegroundColor Green
Write-Host ""

# Step 5: Tag images for ACR
Write-Host "[5/6] Tagging images for ACR..." -ForegroundColor Yellow

# Tag with version
$ACRImageVersioned = "${ACRLoginServer}/${ImageName}:${Version}"
docker tag "${ImageName}:${Version}" $ACRImageVersioned
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to tag image with version" -ForegroundColor Red
    exit 1
}
Write-Host "Tagged: $ACRImageVersioned" -ForegroundColor Green

# Tag with latest
$ACRImageLatest = "${ACRLoginServer}/${ImageName}:latest"
docker tag "${ImageName}:latest" $ACRImageLatest
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to tag image as latest" -ForegroundColor Red
    exit 1
}
Write-Host "Tagged: $ACRImageLatest" -ForegroundColor Green

# Tag with date (for historical tracking)
$DateTag = Get-Date -Format "yyyy-MM-dd"
$ACRImageDated = "${ACRLoginServer}/${ImageName}:${DateTag}"
docker tag "${ImageName}:${Version}" $ACRImageDated
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to tag image with date" -ForegroundColor Red
    exit 1
}
Write-Host "Tagged: $ACRImageDated" -ForegroundColor Green
Write-Host ""

# Step 6: Push images to ACR
Write-Host "[6/6] Pushing images to ACR..." -ForegroundColor Yellow

Write-Host "Pushing: $ACRImageVersioned" -ForegroundColor Cyan
docker push $ACRImageVersioned
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to push versioned image" -ForegroundColor Red
    exit 1
}

Write-Host "Pushing: $ACRImageLatest" -ForegroundColor Cyan
docker push $ACRImageLatest
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to push latest image" -ForegroundColor Red
    exit 1
}

Write-Host "Pushing: $ACRImageDated" -ForegroundColor Cyan
docker push $ACRImageDated
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to push dated image" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== Push completed successfully! ===" -ForegroundColor Green
Write-Host ""
Write-Host "Images pushed to ACR:" -ForegroundColor Cyan
Write-Host "  - $ACRImageVersioned"
Write-Host "  - $ACRImageLatest"
Write-Host "  - $ACRImageDated"
Write-Host ""
Write-Host "Verify with: az acr repository list --name $ACRName" -ForegroundColor Yellow
Write-Host "Or view in Azure Portal: ACR -> Repositories" -ForegroundColor Yellow
