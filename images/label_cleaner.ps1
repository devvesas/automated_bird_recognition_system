<#
.SYNOPSIS
Cleans YOLO label files by removing optional confidence values and setting class IDs by species folder index.

.DESCRIPTION
For each species folder under 'out/labels', assigns a class ID based on alphabetical order of species
folders (first is 0, second is 1, etc.). Then processes every .txt file in each species folder:
  - Rewrites each line to: "<classId> x_center y_center width height" (drops optional confidence)
  - If a line has at least 5 columns, keeps columns 2-5 (x,y,w,h) and ignores extras
  - If a line is blank or malformed (<5 tokens), it is kept unchanged with a warning

.PARAMETER OutRoot
Path to the 'out' root directory. Defaults to '<script folder>\\out'.

.PARAMETER LabelExtension
Extension of label files to process (without dot). Defaults to 'txt'.

.PARAMETER WhatIf
Shows what would happen if the command runs. The command is not run.

.EXAMPLE
PS> .\label_cleaner.ps1
Assigns class IDs by alphabetical species order and cleans label lines under .\out\labels.

.EXAMPLE
PS> .\label_cleaner.ps1 -OutRoot d:\data\out -WhatIf
Shows what would be changed without modifying any files.

.NOTES
Deterministic species order is alphabetical by folder name. Adjust if you need a different mapping.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
	[string]$OutRoot,
	[string]$LabelExtension = 'txt'
)

function Write-Info { param([string]$Message) Write-Host "[label-cleaner] $Message" }

try {
	# Resolve script root and OutRoot
	$scriptRoot = $PSScriptRoot
	if (-not $scriptRoot) { $scriptRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Path }
	if (-not $PSBoundParameters.ContainsKey('OutRoot') -or [string]::IsNullOrWhiteSpace($OutRoot)) {
		$OutRoot = Join-Path -Path $scriptRoot -ChildPath 'out'
	}

	$labelsRoot = Join-Path -Path $OutRoot -ChildPath 'labels'
	if (-not (Test-Path -LiteralPath $labelsRoot)) { throw "Labels root not found: $labelsRoot" }
	if (-not (Get-Item -LiteralPath $labelsRoot).PSIsContainer) { throw "Labels root is not a directory: $labelsRoot" }

	Write-Info "Labels root: $labelsRoot"

	# Determine species order (alphabetical) and assign class IDs
	$speciesDirs = Get-ChildItem -LiteralPath $labelsRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name
	if (-not $speciesDirs -or $speciesDirs.Count -eq 0) {
		Write-Info "No species directories found under: $labelsRoot"
		return
	}

	$mapping = @{}
	$idx = 0
	foreach ($d in $speciesDirs) { $mapping[$d.Name] = $idx; $idx++ }

	Write-Info "Species to class ID mapping (alphabetical):"
	foreach ($kv in ($mapping.GetEnumerator() | Sort-Object Name)) { Write-Host ("  {0} => {1}" -f $kv.Key, $kv.Value) }

	$ext = $LabelExtension.Trim('.')

	$filesProcessed = 0
	$filesChanged = 0
	$linesUpdated = 0
	$linesWarned = 0

	foreach ($species in $speciesDirs) {
		$classId = $mapping[$species.Name]
		$labelFiles = Get-ChildItem -LiteralPath $species.FullName -File -Filter "*.${ext}" -ErrorAction SilentlyContinue
		foreach ($file in $labelFiles) {
			$filesProcessed++
			$originalLines = @()
			try {
				$originalLines = Get-Content -LiteralPath $file.FullName -ErrorAction Stop
			} catch {
				Write-Warning "Failed to read: $($file.FullName) => $($_.Exception.Message)"
				continue
			}

			$newLines = New-Object System.Collections.Generic.List[string]
			$changedThisFile = $false

			foreach ($line in $originalLines) {
				if ([string]::IsNullOrWhiteSpace($line)) { $newLines.Add($line); continue }
				$tokens = $line -split '\s+' | Where-Object { $_ -ne '' }
				if ($tokens.Count -ge 5) {
					# Build new line: <classId> x y w h; ignore any extra columns beyond 5
					$x = $tokens[1]; $y = $tokens[2]; $w = $tokens[3]; $h = $tokens[4]
					$rebuilt = ("{0} {1} {2} {3} {4}" -f $classId, $x, $y, $w, $h)
					if ($rebuilt -ne $line) { $changedThisFile = $true; $linesUpdated++ }
					$newLines.Add($rebuilt)
				} else {
					# Malformed line; keep as-is but warn once per occurrence
					$newLines.Add($line)
					$linesWarned++
					Write-Warning "Malformed label line (kept unchanged): $($file.FullName) => '$line'"
				}
			}

			if ($changedThisFile) {
				if ($PSCmdlet.ShouldProcess($file.FullName, 'Rewrite label file')) {
					try {
						Set-Content -LiteralPath $file.FullName -Value $newLines -Encoding UTF8 -ErrorAction Stop
						$filesChanged++
					} catch {
						Write-Warning "Failed to write: $($file.FullName) => $($_.Exception.Message)"
					}
				}
			}
		}
	}

	Write-Info ("Files processed: {0}" -f $filesProcessed)
	Write-Info ("Files changed:   {0}" -f $filesChanged)
	Write-Info ("Lines updated:   {0}" -f $linesUpdated)
	if ($linesWarned -gt 0) { Write-Info ("Malformed lines:  {0}" -f $linesWarned) }

} catch {
	Write-Error $_
	exit 1
}