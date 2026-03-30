<#
.SYNOPSIS
Restores the images in out folders by removing augmented images like _flipped, _jitter, _cutout.

.DESCRIPTION
Scans the specified output directory (recursively by default) and removes augmented image files
that end with one of the known augmentation tags (e.g., _flipped, _jitter, _cutout) before the
file extension. The original images (without the tag) are kept intact.

.PARAMETER ImagesPath
Path to the output folder that contains images. Defaults to "$PWD/out".

.PARAMETER Tags
Augmentation tags to remove. Defaults to flipped, jitter, cutout.

.PARAMETER Recurse
Search recursively in subfolders. Enabled by default.

.PARAMETER Extensions
Optional image file extensions filter (without dots). If not specified, a common set is used:
jpg,jpeg,png,webp,bmp,tif,tiff,gif.

.PARAMETER PruneEmptyDirs
After deletions, remove any now-empty directories under ImagesPath. Disabled by default.

.PARAMETER WhatIf
Shows what would happen if the command runs. The command is not run.

.EXAMPLE
PS> .\cleaner.ps1
Removes augmented images from .\images and its subfolders.

.EXAMPLE
PS> .\cleaner.ps1 -ImagesPath d:\data\images\out -Tags flipped,jitter -WhatIf
Shows which files would be removed without actually deleting them.

.NOTES
This script uses ShouldProcess, so you can pass -WhatIf or -Confirm for safety.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
	[Parameter(Position=0)]
	[string]$ImagesPath = (Join-Path -Path (Get-Location) -ChildPath 'images'),

	[string[]]$Tags = @('flipped','jitter','cutout'),

	[switch]$Recurse = $true,

	[string[]]$Extensions = @('jpg','jpeg','png','webp','bmp','tif','tiff','gif'),

	[switch]$PruneEmptyDirs
)

function Write-Info {
	param([string]$Message)
	Write-Host "[cleaner] $Message"
}

try {
	# Validate ImagesPath
	if (-not (Test-Path -LiteralPath $ImagesPath)) {
		throw "ImagesPath '$ImagesPath' does not exist."
	}
	if (-not (Get-Item -LiteralPath $ImagesPath).PSIsContainer) {
		throw "ImagesPath '$ImagesPath' is not a directory."
	}

	Write-Info "Scanning: $ImagesPath"
	Write-Info ("Tags: {0}" -f ($Tags -join ', '))
	Write-Info ("Extensions: {0}" -f ($Extensions -join ', '))
	if ($Recurse) { Write-Info "Mode: recursive" } else { Write-Info "Mode: current folder only" }

	# Build regex for basenames ending exactly with _<tag>
	# Pattern accounts for bird count prefix: <digit(s)>_<id>_<tag>
	$tagPattern = ($Tags | ForEach-Object { [Regex]::Escape($_) }) -join '|'
	$baseNameRegex = "^\d+_.+_(" + $tagPattern + ")$"

	# Prepare file enumeration
	$searchParams = @{ Path = $ImagesPath; File = $true }
	if ($Recurse) { $searchParams["Recurse"] = $true }

	# Filter by extension first for performance
	$extSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
	foreach ($e in $Extensions) {
		if ($null -ne $e -and $e.Trim() -ne '') { [void]$extSet.Add($e.Trim('.')) }
	}

	$toDelete = New-Object System.Collections.Generic.List[System.IO.FileInfo]

	Get-ChildItem @searchParams | ForEach-Object {
		$file = $_
		$ext = $file.Extension.Trim('.').ToLowerInvariant()
		if ($extSet.Count -gt 0 -and -not $extSet.Contains($ext)) { return }
		if ($file.BaseName -match $baseNameRegex) {
			[void]$toDelete.Add($file)
		}
	}

	if ($toDelete.Count -eq 0) {
		Write-Info "No augmented images found to remove."
		return
	}

	Write-Info ("Found {0} augmented files to remove." -f $toDelete.Count)

	$removed = 0
	foreach ($file in $toDelete) {
		if ($PSCmdlet.ShouldProcess($file.FullName, 'Remove augmented image')) {
			try {
				Remove-Item -LiteralPath $file.FullName -Force -ErrorAction Stop
				$removed++
			} catch {
				Write-Warning "Failed to remove: $($file.FullName) => $($_.Exception.Message)"
			}
		}
	}

	Write-Info ("Removed {0} files." -f $removed)

	if ($PruneEmptyDirs) {
		# Remove empty directories bottom-up
		$dirs = Get-ChildItem -LiteralPath $ImagesPath -Directory -Recurse | Sort-Object FullName -Descending
		$pruned = 0
		foreach ($d in $dirs) {
			try {
				$hasEntries = Get-ChildItem -LiteralPath $d.FullName -Force -ErrorAction Stop | Select-Object -First 1
				if (-not $hasEntries) {
					if ($PSCmdlet.ShouldProcess($d.FullName, 'Remove empty directory')) {
						Remove-Item -LiteralPath $d.FullName -Force -Recurse -ErrorAction Stop
						$pruned++
					}
				}
			} catch {
				Write-Warning "Failed to inspect/remove directory: $($d.FullName) => $($_.Exception.Message)"
			}
		}
		Write-Info ("Pruned {0} empty directories." -f $pruned)
	}

} catch {
	Write-Error $_
	exit 1
}
