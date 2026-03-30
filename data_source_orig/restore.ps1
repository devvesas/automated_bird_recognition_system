# loop through $pwd/images and $pwd/labels
# for each image in $pwd/images/<SPECIES>/* delete all augmented images *_flipped.???, *_jitter.???, *_cutout.???
# for each label in $pwd/labels/<SPECIES>/* delete all augmented labels *_flipped.txt, *_jitter.txt, *_cutout.txt

$imagesPath = Join-Path $PWD "images"
$labelsPath = Join-Path $PWD "labels"

# Process images
if (Test-Path $imagesPath) {
    Write-Host "Processing images directory..." -ForegroundColor Cyan
    
    $speciesFolders = Get-ChildItem -Path $imagesPath -Directory
    
    foreach ($speciesFolder in $speciesFolders) {
        Write-Host "  Checking species: $($speciesFolder.Name)" -ForegroundColor Yellow
        
        # Delete augmented images
        $augmentedImages = Get-ChildItem -Path $speciesFolder.FullName -File | 
            Where-Object { $_.Name -match '_(flipped|jitter|cutout)\.\w{3}$' }
        
        foreach ($image in $augmentedImages) {
            Write-Host "    Deleting image: $($image.Name)" -ForegroundColor Red
            Remove-Item $image.FullName -Force
        }
    }
}

# Process labels
if (Test-Path $labelsPath) {
    Write-Host "`nProcessing labels directory..." -ForegroundColor Cyan
    
    $speciesFolders = Get-ChildItem -Path $labelsPath -Directory
    
    foreach ($speciesFolder in $speciesFolders) {
        Write-Host "  Checking species: $($speciesFolder.Name)" -ForegroundColor Yellow
        
        # Delete augmented labels
        $augmentedLabels = Get-ChildItem -Path $speciesFolder.FullName -Filter "*.txt" | 
            Where-Object { $_.Name -match '_(flipped|jitter|cutout)\.txt$' }
        
        foreach ($label in $augmentedLabels) {
            Write-Host "    Deleting label: $($label.Name)" -ForegroundColor Red
            Remove-Item $label.FullName -Force
        }
    }
}

Write-Host "`nDone! All augmented files have been removed." -ForegroundColor Green