<#
.SYNOPSIS
Create empty label files for background images that contain no objects.

.DESCRIPTION
Scans 'images/Background' for image files and ensures a corresponding empty label file exists in
'labels/Background'. If a label file is missing, creates an empty '.txt' file with the same base name.
Existing labels are left unchanged. Non-recursive; operates only at the top level of the 'Background' folders.

.PARAMETER ImageExtensions
Image file extensions to consider (without dots). Defaults: jpg,jpeg,png,webp,bmp,tif,tiff,gif.

.EXAMPLE
PS> .\Create_empty_labels.ps1
Creates empty labels under .\labels\Background for images under .\images\Background.

.NOTES
Supports -WhatIf/-Confirm via ShouldProcess.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
	[string[]]$ImageExtensions = @('jpg','jpeg','png','webp','bmp','tif','tiff','gif')
)

function Write-Info { param([string]$Message) Write-Host "[create-empty-labels] $Message" }

try {
	# Resolve script root
	$scriptRoot = $PSScriptRoot
	if (-not $scriptRoot) { $scriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Path }

	$imagesDir = Join-Path -Path $scriptRoot -ChildPath 'images/Background'
	$labelsDir = Join-Path -Path $scriptRoot -ChildPath 'labels/Background'

	if (-not (Test-Path -LiteralPath $imagesDir)) { throw "Images Background folder not found: $imagesDir" }
	if (-not (Get-Item -LiteralPath $imagesDir).PSIsContainer) { throw "Not a directory: $imagesDir" }

	if (-not (Test-Path -LiteralPath $labelsDir)) {
		New-Item -ItemType Directory -Path $labelsDir -Force | Out-Null
	}

	# Build extension filter set
	$extSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
	foreach ($e in $ImageExtensions) { if ($e) { [void]$extSet.Add($e.Trim('.')) } }

	$images = Get-ChildItem -LiteralPath $imagesDir -File -ErrorAction SilentlyContinue | Where-Object {
		$ext = $_.Extension.Trim('.') ; $extSet.Contains($ext)
	}

	if (-not $images -or $images.Count -eq 0) { Write-Info "No images found in: $imagesDir"; return }

	$created = 0
	$skipped = 0

	foreach ($img in $images) {
		$labelPath = Join-Path -Path $labelsDir -ChildPath (([System.IO.Path]::GetFileNameWithoutExtension($img.Name)) + '.txt')
		if (Test-Path -LiteralPath $labelPath) { $skipped++; continue }

		if ($PSCmdlet.ShouldProcess($labelPath, 'Create empty label')) {
			try {
				# Create an empty file
				New-Item -ItemType File -Path $labelPath -Force -ErrorAction Stop | Out-Null
				$created++
			} catch {
				Write-Warning "Failed to create: $labelPath => $($_.Exception.Message)"
			}
		}
	}

	Write-Info ("Labels created: {0}" -f $created)
	Write-Info ("Skipped (exists): {0}" -f $skipped)

} catch {
	Write-Error $_
	exit 1
}