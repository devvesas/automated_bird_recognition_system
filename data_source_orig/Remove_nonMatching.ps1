<#
.SYNOPSIS
Removes files in a folder that do not have a matching base filename in a target list folder.

.DESCRIPTION
Builds a set of base filenames (name without extension) from all files in the folder
specified by -TargetList. Then enumerates all files in -FolderToClean and removes those
whose base filename is NOT present in the target list set. File extensions are ignored when
comparing names. When -Recurse is used, files must also match the relative folder structure.

Safety:
- If -DryRun is supplied, no deletions occur; the script lists what WOULD be removed.
- If the target list folder contains zero files, the script aborts (to avoid accidentally deleting
  everything) unless -AllowEmptyTarget is specified.
- Script supports -WhatIf / -Confirm via ShouldProcess.

.PARAMETER TargetList
Folder containing the reference set of files. Without -Recurse, only immediate files are considered.

.PARAMETER FolderToClean
Folder whose files will be removed if they don't appear (by base name) in TargetList.

.PARAMETER Recurse
Process subfolders recursively. Files must match both basename (without extension) AND relative folder path.

.PARAMETER DryRun
Show which files would be removed without deleting them.

.PARAMETER AllowEmptyTarget
Allows proceeding even if TargetList has zero files (otherwise script aborts to be safe).

.EXAMPLE
PS> .\Remove_nonMatching.ps1 -TargetList C:\data\list -FolderToClean C:\data\images\out -DryRun
Lists files in out that would be removed because their base names aren't in the list folder.

.EXAMPLE
PS> .\Remove_nonMatching.ps1 -TargetList C:\data\list -FolderToClean C:\data\images\out
Removes non-matching files.

.NOTES
Assumptions: Non-recursive for both folders (adjust easily by adding -Recurse handling if needed).
Author: Auto-generated implementation.

Original brief:
  takes two mandatory parameters: -TargetList and -FoldertoClean
  both parameters are full paths, must be a folder path.
  optional parameter:-DryRun
  gets all files in the target list and removes all files in the folder to clean that do not match the target list
  if -DryRun is specified, it only lists the files that would be removed
  file extensions are not considered, only the base file names
  example usage:
	.\Remove_nonMatching.ps1 -TargetList C:\data\ -FoldertoClean C:\data\images\out -DryRun
  after running the example, non-matching files are removed.
#>

[CmdletBinding(SupportsShouldProcess)]
param(
	[Parameter(Mandatory, Position=0)]
	[ValidateNotNullOrEmpty()]
	[string]$TargetList,

	[Parameter(Mandatory, Position=1)]
	[ValidateNotNullOrEmpty()]
	[string]$FolderToClean,

	[switch]$Recurse,

	[switch]$DryRun,

	[switch]$AllowEmptyTarget
)

function Write-Info { param([string]$Message) Write-Host "[remove-nonmatching] $Message" }

try {
	# Resolve full paths (handles relative inputs)
	$TargetList = (Resolve-Path -LiteralPath $TargetList -ErrorAction Stop).ProviderPath
	$FolderToClean = (Resolve-Path -LiteralPath $FolderToClean -ErrorAction Stop).ProviderPath

	# Validate directories
	foreach ($p in @($TargetList, $FolderToClean)) {
		if (-not (Test-Path -LiteralPath $p)) { throw "Path not found: $p" }
		if (-not (Get-Item -LiteralPath $p).PSIsContainer) { throw "Not a directory: $p" }
	}

	Write-Info "Target list folder: $TargetList"
	Write-Info "Folder to clean:   $FolderToClean"
	if ($Recurse) { Write-Info "Mode: RECURSIVE (matching folder structure)" }
	if ($DryRun) { Write-Info "Mode: DRY RUN (no deletions)" }

	# Gather files from target list
	if ($Recurse) {
		$targetFiles = Get-ChildItem -LiteralPath $TargetList -File -Recurse -ErrorAction Stop
	} else {
		$allEntries = Get-ChildItem -LiteralPath $TargetList -ErrorAction Stop
		$targetFiles = @()
		$ignoredDirs = 0
		foreach ($entry in $allEntries) {
			if ($entry.PSIsContainer) { $ignoredDirs++; continue }
			$targetFiles += $entry
		}
		if ($ignoredDirs -gt 0) { Write-Info ("Ignored {0} subfolder(s) in target list." -f $ignoredDirs) }
	}

	Write-Info ("Files in target list folder: {0}" -f $targetFiles.Count)
	if ($targetFiles.Count -eq 0 -and -not $AllowEmptyTarget) {
		Write-Warning "Target list is empty. Aborting to avoid mass deletion. Use -AllowEmptyTarget to override."
		return
	}

	# Build lookup set based on mode
	if ($Recurse) {
		# Store relative directory + basename (without extension) as key
		$pathSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
		foreach ($f in $targetFiles) {
			$relativePath = $f.FullName.Substring($TargetList.Length).TrimStart('\', '/')
			$relativeDir = if ($f.Directory.FullName -eq $TargetList) { "" } else { $f.Directory.FullName.Substring($TargetList.Length).TrimStart('\', '/') }
			$key = if ($relativeDir) { "$relativeDir\$($f.BaseName)" } else { $f.BaseName }
			[void]$pathSet.Add($key)
		}
		Write-Info ("Collected {0} unique relative paths (folder+basename) from target list." -f $pathSet.Count)
	} else {
		# Store only basename as key (original behavior)
		$nameSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
		foreach ($f in $targetFiles) { [void]$nameSet.Add($f.BaseName) }
		Write-Info ("Collected {0} unique base names from target list." -f $nameSet.Count)
	}

	# Enumerate files in folder to clean
	if ($Recurse) {
		$cleanCandidates = Get-ChildItem -LiteralPath $FolderToClean -File -Recurse -ErrorAction Stop
	} else {
		$cleanCandidates = Get-ChildItem -LiteralPath $FolderToClean -File -ErrorAction Stop
	}
	Write-Info ("Files in folder to be cleaned: {0}" -f $cleanCandidates.Count)
	if ($cleanCandidates.Count -eq 0) {
		Write-Info "No files found in folder to clean. Nothing to do."
		return
	}

	$toRemove = New-Object System.Collections.Generic.List[System.IO.FileInfo]
	foreach ($c in $cleanCandidates) {
		if ($Recurse) {
			# Match by relative folder path + basename (extension ignored)
			$relativeDir = if ($c.Directory.FullName -eq $FolderToClean) { "" } else { $c.Directory.FullName.Substring($FolderToClean.Length).TrimStart('\', '/') }
			$key = if ($relativeDir) { "$relativeDir\$($c.BaseName)" } else { $c.BaseName }
			if (-not $pathSet.Contains($key)) { [void]$toRemove.Add($c) }
		} else {
			# Match by basename only (original behavior)
			if (-not $nameSet.Contains($c.BaseName)) { [void]$toRemove.Add($c) }
		}
	}

	if ($toRemove.Count -eq 0) {
		Write-Info "All files match target list. No removals needed."
		return
	}

	Write-Info ("Files to remove (non-matching): {0}" -f $toRemove.Count)
	foreach ($f in $toRemove) { Write-Output $f.FullName }

	if ($DryRun) {
		Write-Info "Dry run complete. No files were deleted."
		return
	}

	$removed = 0
	foreach ($f in $toRemove) {
		if ($PSCmdlet.ShouldProcess($f.FullName, 'Remove non-matching file')) {
			try {
				Remove-Item -LiteralPath $f.FullName -Force -ErrorAction Stop
				$removed++
			} catch {
				Write-Warning "Failed to remove $($f.FullName): $($_.Exception.Message)"
			}
		}
	}

	Write-Info ("Removed {0} files." -f $removed)

} catch {
	Write-Error $_
	exit 1
}
