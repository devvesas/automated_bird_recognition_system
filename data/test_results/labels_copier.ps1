# get all folder paths in the current directory
$folderPaths = Get-ChildItem -Directory

foreach ($folderPath in $folderPaths) {
    $folder = Get-Item -Path $folderPath
    
    # create labels directory if it doesn't exist
    $labelsDir = Join-Path -Path $folder.FullName -ChildPath "labels"
    if (-not (Test-Path -Path $labelsDir)) {
        New-Item -Path $labelsDir -ItemType Directory | Out-Null
    }

    # move all .txt files to labels directory
    $txtFiles = Get-ChildItem -Path $folder.FullName -Filter *.txt
    foreach ($file in $txtFiles) {
        $destination = Join-Path -Path $labelsDir -ChildPath $file.Name
        Move-Item -Path $file.FullName -Destination $destination
    }

}