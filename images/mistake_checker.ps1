<#
.SYNOPSIS
Checks YOLO prediction output folders for images missing corresponding label files.

.DESCRIPTION
Relative to the script location, scans 'out/preds_*' species folders. Each species folder is
expected to contain one or more model-run directories (e.g., 'yolov8x_bird') that include a
'labels' subfolder. For each image file directly within a run directory, the script checks for a
corresponding label file in the 'labels' subfolder with the same base name and '.txt' extension.
If a label file is missing, the image's full path is printed (indicating the image was not deleted
despite having no detections).

At the end, a summary is printed showing how many species folders were checked and the total number
of missing-label images found ("mistakes").

.PARAMETER OutRoot
Root path to 'out'. Defaults to a folder named 'out' next to this script.

.PARAMETER SpeciesGlob
Glob for species prediction folders. Defaults to 'preds_*'.

.PARAMETER ImageExtensions
Image extensions to consider (without dots). Defaults to jpg,jpeg,png,webp,bmp,tif,tiff,gif.

.EXAMPLE
PS> .\mistake_checker.ps1
Scans .\out\preds_* folders and reports images missing labels.

.EXAMPLE
PS> .\mistake_checker.ps1 -OutRoot d:\data\out -SpeciesGlob preds_* -ImageExtensions jpg,png

.NOTES
Only files at the top level of the run directory are considered images; the 'labels' folder is
searched for .txt files matching image basenames.
#>

[CmdletBinding()]
param(
	[string]$OutRoot,
	[string]$SpeciesGlob = 'preds_*',
	[string[]]$ImageExtensions = @('jpg','jpeg','png','webp','bmp','tif','tiff','gif')
)

function Write-Info { param([string]$Message) Write-Host "[mistake-checker] $Message" }

try {
	# Determine script root reliably (works even if $PSScriptRoot is empty)
	$scriptRoot = $PSScriptRoot
	if (-not $scriptRoot) { $scriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Path }

	# Set default OutRoot if not provided
	if (-not $PSBoundParameters.ContainsKey('OutRoot') -or [string]::IsNullOrWhiteSpace($OutRoot)) {
		$OutRoot = Join-Path -Path $scriptRoot -ChildPath 'out'
	}

	if (-not (Test-Path -LiteralPath $OutRoot)) {
		Write-Error "OutRoot not found: $OutRoot"
		return
	}

	$speciesPathGlob = Join-Path -Path $OutRoot -ChildPath $SpeciesGlob
	$speciesFolders = Get-ChildItem -Path $speciesPathGlob -Directory -ErrorAction SilentlyContinue

	if (-not $speciesFolders -or $speciesFolders.Count -eq 0) {
		Write-Info "No species folders matched at: $speciesPathGlob"
		return
	}

	$extSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
	foreach ($e in $ImageExtensions) { if ($e) { [void]$extSet.Add($e.Trim('.')) } }

	$speciesChecked = 0
	$mistakesTotal = 0

	foreach ($species in $speciesFolders) {
		$speciesChecked++

		# Find run directories that have a 'labels' subfolder
		$runDirs = Get-ChildItem -Path $species.FullName -Directory -ErrorAction SilentlyContinue |
				  Where-Object { Test-Path -LiteralPath (Join-Path -Path $_.FullName -ChildPath 'labels') }

		if (-not $runDirs -or $runDirs.Count -eq 0) {
			Write-Verbose "No run directories with 'labels' under: $($species.FullName)"
			continue
		}

		foreach ($run in $runDirs) {
			$labelsDir = Join-Path -Path $run.FullName -ChildPath 'labels'

			# Image files at the top level of the run directory (not recursive)
			$images = Get-ChildItem -Path $run.FullName -File -ErrorAction SilentlyContinue | Where-Object {
				$ext = $_.Extension.Trim('.'); $extSet.Contains($ext)
			}

			foreach ($img in $images) {
				$labelName = ("{0}.txt" -f [System.IO.Path]::GetFileNameWithoutExtension($img.Name))
				$labelPath = Join-Path -Path $labelsDir -ChildPath $labelName
				if (-not (Test-Path -LiteralPath $labelPath)) {
					# Missing label for existing image => mistake
					Write-Output $img.FullName
					$mistakesTotal++
				}
			}
		}
	}

	Write-Output ""
	Write-Output ("Checked species folders: {0}" -f $speciesChecked)
	Write-Output ("Total mistakes found: {0}" -f $mistakesTotal)

} catch {
	Write-Error $_
	exit 1
}
