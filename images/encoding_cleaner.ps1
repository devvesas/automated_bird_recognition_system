<#
Synopsis:
	Normalize YOLO label files encodings to UTF-8 (without BOM) to avoid training issues.

Description:
	Recursively scans label files under a root (default: out/labels relative to this script)
	and rewrites each *.txt file to UTF-8 without BOM. Optionally normalizes line endings to LF.

Usage examples:
	# Dry-run (preview only)
	powershell -ExecutionPolicy Bypass -File encoding_cleaner.ps1 -WhatIf

	# Actually rewrite files under the default root (out/labels)
	powershell -ExecutionPolicy Bypass -File encoding_cleaner.ps1

	# Target a specific root and keep CRLF endings
	powershell -ExecutionPolicy Bypass -File encoding_cleaner.ps1 -Root "D:\workspace\bird_detection\images\zips\out\labels" -KeepCRLF

Notes:
	- Uses .NET StreamReader with detectEncodingFromByteOrderMarks to decode safely.
	- Writes using UTF-8 without BOM via System.Text.UTF8Encoding($false).
	- Supports -WhatIf and -Confirm for safety.
#>

[CmdletBinding(SupportsShouldProcess = $true)]
param(
	# Root folder containing label .txt files (default: <script_dir>\out\labels)
	[string]$Root = (Join-Path $PSScriptRoot 'out\labels'),

	# Recurse into subfolders
	[switch]$Recurse = $true,

	# Keep original CRLF endings; by default endings are normalized to LF
	[switch]$KeepCRLF
)

function Convert-ToUtf8NoBom {
	[CmdletBinding()]
	param(
		[Parameter(Mandatory, ValueFromPipeline)]
		[System.IO.FileInfo]$File,

		[switch]$KeepCRLF
	)
	process {
		try {
			# Read bytes and decode using BOM detection with UTF-8 fallback
			$bytes = [System.IO.File]::ReadAllBytes($File.FullName)
			$ms = New-Object System.IO.MemoryStream(,$bytes)
			$sr = New-Object System.IO.StreamReader($ms, [System.Text.Encoding]::UTF8, $true)
			$content = $sr.ReadToEnd()
			$sr.Dispose()
			$ms.Dispose()

			if (-not $KeepCRLF) {
				# Normalize to LF only
				$content = $content -replace "`r`n", "`n"
				$content = $content -replace "`r", "`n"
			}

			# Prepare UTF-8 without BOM writer
			$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

			if ($PSCmdlet.ShouldProcess($File.FullName, 'Transcode to UTF-8 (no BOM)')) {
				$sw = New-Object System.IO.StreamWriter($File.FullName, $false, $utf8NoBom)
				$sw.Write($content)
				$sw.Flush()
				$sw.Dispose()
			}
			return $true
		}
		catch {
			Write-Warning ("Failed to convert '{0}': {1}" -f $File.FullName, $_.Exception.Message)
			return $false
		}
	}
}

if (-not (Test-Path -LiteralPath $Root)) {
	Write-Error ("Root path not found: {0}" -f $Root)
	exit 1
}

$searchParams = @{ Path = $Root; Filter = '*.txt'; File = $true; ErrorAction = 'Stop' }
if ($Recurse) { $searchParams['Recurse'] = $true }

try {
	$files = Get-ChildItem @searchParams
}
catch {
	Write-Error ("Failed to enumerate files under {0}: {1}" -f $Root, $_.Exception.Message)
	exit 1
}

if (-not $files -or $files.Count -eq 0) {
	Write-Host ("No label files found under: {0}" -f $Root)
	exit 0
}

$total = 0
$ok = 0
$fail = 0

Write-Host '--- Encoding Cleaner ---'
Write-Host ("Root: {0}" -f $Root)
Write-Host ("Files found: {0}" -f $files.Count)
Write-Host ("Normalize EOL to LF: {0}" -f ((-not $KeepCRLF)))
Write-Host ("Dry run: {0}" -f ($WhatIfPreference -eq $true))

foreach ($f in $files) {
	$total++
	if ($PSCmdlet.ShouldProcess($f.FullName, 'Convert encoding to UTF-8 (no BOM)')) {
		$res = Convert-ToUtf8NoBom -File $f -KeepCRLF:$KeepCRLF
		if ($res) { $ok++ } else { $fail++ }
	}
}

Write-Host '--- Summary ---'
Write-Host ("Processed: {0}" -f $total)
Write-Host ("Succeeded: {0}" -f $ok)
Write-Host ("Failed:    {0}" -f $fail)
if ($WhatIfPreference -eq $true) {
	Write-Host 'Note: This was a dry run (-WhatIf). No files were written.'
}

exit 0

