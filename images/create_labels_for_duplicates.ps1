<#
.SYNOPSIS
Creates label files for augmented (duplicate) images by copying original labels and appending the augmentation suffix.

.DESCRIPTION
For each species folder under 'out/images/<species>', detects augmented images whose base names end with
known augmentation suffixes (e.g., _flipped, _jitter, _jitter_2, _cutout, _cutout_3, _flipped_cutout).
If an augmented image is found, the script:
  1) Derives the original base name (without the augmentation suffix),
  2) Looks up the original label file at 'out/labels/<species>/<original>.txt',
  3) If present and the augmented label 'out/labels/<species>/<original><suffix>.txt' does not exist,
	 copies the original label content to the new augmented label file.
Already-existing augmented labels are left untouched. Images without augmentation suffix are ignored.

.PARAMETER OutRoot
Path to the 'out' root directory. Defaults to '<script folder>\\out'.

.PARAMETER ImageExtensions
Image file extensions to consider (without dots). Defaults: jpg,jpeg,png,webp,bmp,tif,tiff,gif.

.PARAMETER Tags
Augmentation tags to detect. Defaults: flipped, jitter, cutout, flipped_cutout.

.EXAMPLE
PS> .\create_labels_for_duplicates.ps1
Scans .\out\images by species and creates missing augmented labels in .\out\labels.

.EXAMPLE
PS> .\create_labels_for_duplicates.ps1 -OutRoot d:\data\out -Tags flipped,jitter,cutout
Uses a custom out root and a custom set of augmentation tags.

.NOTES
Supports -WhatIf/-Confirm via ShouldProcess. Non-recursive per species directory.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
	[string]$OutRoot,
	[string[]]$ImageExtensions = @('jpg','jpeg','png','webp','bmp','tif','tiff','gif'),
	[string[]]$Tags = @('flipped','jitter','cutout','flipped_cutout')
)

function Write-Info { param([string]$Message) Write-Host "[create-dup-labels] $Message" }

function Get-AugmentationInfo {
	param([string]$baseName, [string[]]$tags)
	# Returns a PSCustomObject with OriginalBase and Suffix if augmented; otherwise $null
	# Pattern: (original)_(tag)(_(\d+))?$ where tag in supplied tags
	$tagAlternation = ($tags | ForEach-Object { [Regex]::Escape($_) }) -join '|'
	$regex = "^(?<orig>.+?)_(?<tag>" + $tagAlternation + ")(?:_(?<n>\d+))?$"
	$m = [Regex]::Match($baseName, $regex, [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
	if ($m.Success) {
		$orig = $m.Groups['orig'].Value
		$tag  = $m.Groups['tag'].Value
		$n    = $m.Groups['n'].Value
		$suffix = if ($n) { "_" + $tag + "_" + $n } else { "_" + $tag }
		return [PSCustomObject]@{ OriginalBase = $orig; Suffix = $suffix }
	}
	return $null
}

try {
	# Determine script root and default OutRoot
	$scriptRoot = $PSScriptRoot
	if (-not $scriptRoot) { $scriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Path }
	if (-not $PSBoundParameters.ContainsKey('OutRoot') -or [string]::IsNullOrWhiteSpace($OutRoot)) {
		$OutRoot = Join-Path -Path $scriptRoot -ChildPath 'out'
	}

	$imagesRoot = Join-Path -Path $OutRoot -ChildPath 'images'
	$labelsRoot = Join-Path -Path $OutRoot -ChildPath 'labels'

	if (-not (Test-Path -LiteralPath $imagesRoot)) { throw "Images root not found: $imagesRoot" }
	if (-not (Get-Item -LiteralPath $imagesRoot).PSIsContainer) { throw "Images root is not a directory: $imagesRoot" }
	if (-not (Test-Path -LiteralPath $labelsRoot)) { throw "Labels root not found: $labelsRoot" }

	Write-Info "Images root: $imagesRoot"
	Write-Info "Labels root: $labelsRoot"

	# Prepare extension filter set
	$extSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
	foreach ($e in $ImageExtensions) { if ($e) { [void]$extSet.Add($e.Trim('.')) } }

	$speciesDirs = Get-ChildItem -LiteralPath $imagesRoot -Directory -ErrorAction SilentlyContinue
	if (-not $speciesDirs -or $speciesDirs.Count -eq 0) { Write-Info "No species directories under: $imagesRoot"; return }

	$speciesProcessed = 0
	$imagesConsidered = 0
	$labelsCreated = 0
	$labelsSkippedExists = 0
	$originalMissing = 0

	foreach ($species in $speciesDirs) {
		$speciesProcessed++
		$speciesName = $species.Name
		$speciesImages = Get-ChildItem -LiteralPath $species.FullName -File -ErrorAction SilentlyContinue | Where-Object {
			$ext = $_.Extension.Trim('.') ; $extSet.Contains($ext)
		}

		if (-not $speciesImages) { continue }

		$speciesLabelDir = Join-Path -Path $labelsRoot -ChildPath $speciesName
		if (-not (Test-Path -LiteralPath $speciesLabelDir)) {
			# If there's no labels dir for this species, skip but report
			Write-Info "[skip] No labels directory for species: $speciesName"
			continue
		}

		foreach ($img in $speciesImages) {
			$imagesConsidered++
			$base = [System.IO.Path]::GetFileNameWithoutExtension($img.Name)
			$aug = Get-AugmentationInfo -baseName $base -tags $Tags
			if ($null -eq $aug) { continue }

			$origLabel = Join-Path -Path $speciesLabelDir -ChildPath ($aug.OriginalBase + '.txt')
			$augLabel  = Join-Path -Path $speciesLabelDir -ChildPath ($aug.OriginalBase + $aug.Suffix + '.txt')

			if (-not (Test-Path -LiteralPath $origLabel)) {
				$originalMissing++
				Write-Warning "Original label missing for augmented image: $($img.FullName) (expected: $origLabel)"
				continue
			}

			if (Test-Path -LiteralPath $augLabel) { $labelsSkippedExists++; continue }

			if ($PSCmdlet.ShouldProcess($augLabel, 'Create augmented label')) {
				try {
					Copy-Item -LiteralPath $origLabel -Destination $augLabel -Force -ErrorAction Stop
					$labelsCreated++
				} catch {
					Write-Warning "Failed to create label: $augLabel => $($_.Exception.Message)"
				}
			}
		}
	}

	Write-Info ("Species processed:    {0}" -f $speciesProcessed)
	Write-Info ("Images considered:    {0}" -f $imagesConsidered)
	Write-Info ("Labels created:       {0}" -f $labelsCreated)
	Write-Info ("Skipped (exists):     {0}" -f $labelsSkippedExists)
	if ($originalMissing -gt 0) { Write-Info ("Missing original labels: {0}" -f $originalMissing) }

} catch {
	Write-Error $_
	exit 1
}