<#
.SYNOPSIS
Copy YOLO label files from prediction run folders into a consolidated labels tree.

.DESCRIPTION
Scans the 'out' directory (by default, next to this script) for species prediction folders
matching 'preds_*'. For each species, copies files from
  out\preds_<SPECIES>\<RunDir>\labels\
into
  out\labels\<SPECIES>\
creating the destination directory if necessary. Only immediate files in the source labels
folder are copied (non-recursive). By default, copies '*.txt' files.

.PARAMETER OutRoot
Path to the 'out' directory. Defaults to '<script folder>\\out'.

.PARAMETER SpeciesGlob
Glob pattern for species prediction folders under OutRoot. Defaults to 'preds_*'.

.PARAMETER RunDir
Name of the prediction run directory under each species folder. Defaults to 'yolov8x_bird'.

.PARAMETER LabelExtensions
Label file extensions to copy (without dots). Defaults to 'txt'.

.EXAMPLE
PS> .\copy_labels.ps1
Copies label .txt files from out\preds_*\yolov8x_bird\labels to out\labels\<species>.

.EXAMPLE
PS> .\copy_labels.ps1 -OutRoot d:\data\out -RunDir yolov8s_bird
Same operation using a custom out root and run directory.

.NOTES
Non-recursive copy of files only. You can use -WhatIf/-Confirm for safety.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
	[string]$OutRoot,
	[string]$SpeciesGlob = 'preds_*',
	[string]$RunDir = 'yolov8x_bird',
	[string[]]$LabelExtensions = @('txt')
)

function Write-Info { param([string]$Message) Write-Host "[copy-labels] $Message" }

try {
	# Determine script root and default OutRoot if not provided
	$scriptRoot = $PSScriptRoot
	if (-not $scriptRoot) { $scriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Path }
	if (-not $PSBoundParameters.ContainsKey('OutRoot') -or [string]::IsNullOrWhiteSpace($OutRoot)) {
		$OutRoot = Join-Path -Path $scriptRoot -ChildPath 'out'
	}

	if (-not (Test-Path -LiteralPath $OutRoot)) { throw "OutRoot not found: $OutRoot" }
	if (-not (Get-Item -LiteralPath $OutRoot).PSIsContainer) { throw "OutRoot is not a directory: $OutRoot" }

	Write-Info "OutRoot: $OutRoot"
	Write-Info "Species glob: $SpeciesGlob"
	Write-Info "Run directory: $RunDir"

	$speciesPathGlob = Join-Path -Path $OutRoot -ChildPath $SpeciesGlob
	$speciesFolders = Get-ChildItem -Path $speciesPathGlob -Directory -ErrorAction SilentlyContinue
	if (-not $speciesFolders -or $speciesFolders.Count -eq 0) {
		Write-Info "No species folders matched at: $speciesPathGlob"
		return
	}

	# Build extension filter set (case-insensitive)
	$extSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
	foreach ($e in $LabelExtensions) { if ($e) { [void]$extSet.Add($e.Trim('.')) } }

	$totalSpecies = 0
	$totalCopied = 0
	$totalSkipped = 0
	$totalMissingSrc = 0

	foreach ($species in $speciesFolders) {
		$totalSpecies++
		$speciesName = $species.Name
		if ($speciesName.StartsWith('preds_')) { $speciesName = $speciesName.Substring(6) }

		$runPath = Join-Path -Path $species.FullName -ChildPath $RunDir
		$labelsSrc = Join-Path -Path $runPath -ChildPath 'labels'
		if (-not (Test-Path -LiteralPath $labelsSrc)) {
			Write-Info "[skip] No labels folder for: $($species.Name) at $labelsSrc"
			$totalMissingSrc++
			continue
		}

		$labelsRoot = Join-Path -Path $OutRoot -ChildPath 'labels'
		$destDir = Join-Path -Path $labelsRoot -ChildPath $speciesName
		if (-not (Test-Path -LiteralPath $destDir)) {
			New-Item -ItemType Directory -Path $destDir -Force | Out-Null
		}

		# Enumerate files (non-recursive) and copy matching extensions
		$files = Get-ChildItem -LiteralPath $labelsSrc -File -ErrorAction SilentlyContinue
		if (-not $files) { Write-Info "[info] No files found in: $labelsSrc"; continue }

		foreach ($f in $files) {
			$ext = $f.Extension.Trim('.')
			if ($extSet.Count -gt 0 -and -not $extSet.Contains($ext)) { $totalSkipped++; continue }

			$destPath = Join-Path -Path $destDir -ChildPath $f.Name
			if ($PSCmdlet.ShouldProcess($destPath, "Copy label")) {
				try {
					Copy-Item -LiteralPath $f.FullName -Destination $destPath -Force -ErrorAction Stop
					$totalCopied++
				} catch {
					Write-Warning "Failed to copy: $($f.FullName) => $($_.Exception.Message)"
				}
			}
		}
	}

	Write-Info ("Species processed: {0}" -f $totalSpecies)
	Write-Info ("Copied files: {0}" -f $totalCopied)
	Write-Info ("Skipped (extension): {0}" -f $totalSkipped)
	if ($totalMissingSrc -gt 0) { Write-Info ("Species without labels folder: {0}" -f $totalMissingSrc) }

} catch {
	Write-Error $_
	exit 1
}