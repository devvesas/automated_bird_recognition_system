# image_build.ps1
# Build the Docker image for bird image processing

$ImageName = "<your-image-name>"  # e.g. bird-image-processor
$Version = "1.11.0"  

Write-Host "Building Docker image: ${ImageName}:${Version}" -ForegroundColor Cyan

docker build `
  -t "${ImageName}:${Version}" `
  -t "${ImageName}:latest" `
  .

if ($LASTEXITCODE -eq 0) {
    Write-Host "Image built successfully:" -ForegroundColor Green
    Write-Host "  - ${ImageName}:${Version}"
    Write-Host "  - ${ImageName}:latest"
} else {
    Write-Host "Image build failed" -ForegroundColor Red
    exit 1
}