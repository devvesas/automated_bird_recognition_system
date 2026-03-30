<#
.SYNOPSIS
Checks for inconsistencies between images and labels by species folders.

.DESCRIPTION
Iterates species subfolders under 'out/images', and for each image file, checks for a corresponding
label file in 'out/labels/<species>' with the same base name and extension '.txt'. If the label is
missing, prints a warning line with the image path. At the end, prints a summary totals line.

.PARAMETER OutRoot
Path to the root 'out' folder. Defaults to '<script folder>\\out'.

.PARAMETER ImageExtensions
Image extensions to consider (without dots). Defaults: jpg,jpeg,png,webp,bmp,tif,tiff,gif.

.PARAMETER Quiet
If specified, suppresses per-file warnings and only prints the summary.

.EXAMPLE
PS> .\check_inconsistency.ps1
Scans .\out\images and checks for missing labels in .\out\labels.

.NOTES
Non-recursive: only files directly inside each species image folder are checked.
#>

[CmdletBinding()]
param(
	[string]$OutRoot,
	[string[]]$ImageExtensions = @('jpg','jpeg','png','webp','bmp','tif','tiff','gif'),
	[switch]$Quiet
)

function Write-Info { param([string]$Message) Write-Host "[check-inconsistency] $Message" }

try {
	# Determine script root and default OutRoot if not provided
	$scriptRoot = $PSScriptRoot
	if (-not $scriptRoot) { $scriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Path }
	if (-not $PSBoundParameters.ContainsKey('OutRoot') -or [string]::IsNullOrWhiteSpace($OutRoot)) {
		$OutRoot = Join-Path -Path $scriptRoot -ChildPath 'out'
	}

	$imagesRoot = Join-Path -Path $OutRoot -ChildPath 'images'
	$labelsRoot = Join-Path -Path $OutRoot -ChildPath 'labels'

	if (-not (Test-Path -LiteralPath $imagesRoot)) { throw "Images root not found: $imagesRoot" }
	if (-not (Get-Item -LiteralPath $imagesRoot).PSIsContainer) { throw "Images root is not a directory: $imagesRoot" }
	if (-not (Test-Path -LiteralPath $labelsRoot)) { Write-Info "Labels root not found: $labelsRoot (all labels will appear missing)" }

	Write-Info "Images root: $imagesRoot"
	Write-Info "Labels root: $labelsRoot"

	# Build extension set for filtering
	$extSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
	foreach ($e in $ImageExtensions) { if ($e) { [void]$extSet.Add($e.Trim('.')) } }

	$speciesDirs = Get-ChildItem -LiteralPath $imagesRoot -Directory -ErrorAction SilentlyContinue
	if (-not $speciesDirs -or $speciesDirs.Count -eq 0) {
		Write-Info "No species directories found under: $imagesRoot"
		return
	}

	$totalImages = 0
	$missingLabels = 0
	$speciesCount = 0

	foreach ($species in $speciesDirs) {
		$speciesCount++
		$speciesName = $species.Name
		$speciesImageFiles = Get-ChildItem -LiteralPath $species.FullName -File -ErrorAction SilentlyContinue | Where-Object {
			$ext = $_.Extension.Trim('.') ; $extSet.Contains($ext)
		}

		if (-not $speciesImageFiles) { continue }

		$speciesLabelDir = Join-Path -Path $labelsRoot -ChildPath $speciesName
		foreach ($img in $speciesImageFiles) {
			$totalImages++
			$labelName = ("{0}.txt" -f [System.IO.Path]::GetFileNameWithoutExtension($img.Name))
			$labelPath = Join-Path -Path $speciesLabelDir -ChildPath $labelName
			if (-not (Test-Path -LiteralPath $labelPath)) {
				$missingLabels++
				if (-not $Quiet) { Write-Warning "Missing label for: $($img.FullName)" }
			}
		}
	}

	Write-Output ""
	Write-Output ("Species scanned: {0}" -f $speciesCount)
	Write-Output ("Images checked: {0}" -f $totalImages)
	Write-Output ("Missing labels: {0}" -f $missingLabels)

} catch {
	Write-Error $_
	exit 1
}