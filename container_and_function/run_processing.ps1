# run_processing.ps1
# Run the bird image processing container

$ImageName = "<your-image-name>"  # should match image_build.ps1
$Tag = "latest"

# Load environment variables
. "$PSScriptRoot\set_envars.ps1"

Write-Host "Running container: ${ImageName}:${Tag}" -ForegroundColor Cyan

docker run --rm `
    -e STORAGE_ACCOUNT_NAME="$env:STORAGE_ACCOUNT_NAME" `
    -e BIRD_IMAGES_CONTAINER="$env:BIRD_IMAGES_CONTAINER" `
    -e PROCESSED_CONTAINER="$env:PROCESSED_CONTAINER" `
    -e FAILED_CONTAINER="$env:FAILED_CONTAINER" `
    -e SQL_SERVER="$env:SQL_SERVER" `
    -e SQL_DATABASE="$env:SQL_DATABASE" `
    -e WEIGHTS_CONTAINER="$env:WEIGHTS_CONTAINER" `
    -e MODEL_WEIGHTS_BLOB_PATH="$env:MODEL_WEIGHTS_BLOB_PATH" `
    -e SCORE_THRESH_TEST="$env:SCORE_THRESH_TEST" `
    -e SQL_USERNAME="$env:SQL_USERNAME" `
    -e SQL_PASSWORD="$env:SQL_PASSWORD" `
    -e AZURE_STORAGE_CONNECTION_STRING="$env:AZURE_STORAGE_CONNECTION_STRING" `
    "${ImageName}:${Tag}"

if ($LASTEXITCODE -eq 0) {
    Write-Host "Container finished successfully" -ForegroundColor Green
} else {
    Write-Host "Container exited with error code: $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
