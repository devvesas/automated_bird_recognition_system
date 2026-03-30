<#
Counts images per species (folder under 'out') with category breakdown by filename suffix,
finds the highest total as the target, and prints a table with a final TOTAL row:

Species | TotalCount | Original | Flipped | Jitter | Cutout | FlippedCutout | MissingFromTarget
...
TOTAL   |   sums     |  sums    |  sums   |  sums  |  sums  |     sums      |       sums

Definitions (detected by file name):
- Original: images without the suffixes below
- Flipped:  base name ends with "_flipped" (e.g., name_flipped.jpg)
- Jitter:   base name ends with "_jitter" or "_jitter_<n>" (e.g., name_jitter.jpg, name_jitter_2.jpg)
- Cutout:   base name ends with "_cutout" or "_cutout_<n>" (e.g., name_cutout.jpg, name_cutout_3.jpg)
- FlippedCutout: base name ends with "_flipped_cutout" or "_flipped_cutout_<n>" (double suffix, double effect)

Assumptions:
- A "species" corresponds to each immediate subfolder under the 'out' directory next to this script.
- Supported image types: jpg, jpeg, png, gif, webp, bmp, tif, tiff. Adjust $imagePatterns if needed.
- "MissingFromTarget" is computed as (target - TotalCount).
#>

$scriptRoot = $PSScriptRoot
$outPath = Join-Path $scriptRoot 'out/images'

if (-not (Test-Path -Path $outPath)) {
    Write-Error "The expected 'out' directory was not found at: $outPath"
    return
}

# Define image patterns to include
$imagePatterns = @('*.jpg','*.jpeg','*.png','*.gif','*.webp','*.bmp','*.tif','*.tiff')

function Get-BaseNameNoExt([string]$path) {
    return [System.IO.Path]::GetFileNameWithoutExtension($path)
}

# Classify by suffix rules
function Classify-Image([string]$fileNameNoExt) {
    $n = $fileNameNoExt.ToLowerInvariant()
    # Double-suffix first
    if ($n -match '.*_flipped_cutout(_\d+)?$') { return 'FlippedCutout' }
    # Cutout that is not preceded by '_flipped'
    if ($n -match '(?<!_flipped)_cutout(_\d+)?$') { return 'Cutout' }
    if ($n -match '.*_jitter(_\d+)?$') { return 'Jitter' }
    if ($n -match '.*_flipped$') { return 'Flipped' }
    return 'Original'
}

# Gather per-species counts
$rows = @()
Get-ChildItem -Path $outPath -Directory | ForEach-Object {
    $folder = $_
    $files = Get-ChildItem -Path (Join-Path $folder.FullName '*') -Include $imagePatterns -File -ErrorAction SilentlyContinue

    $counts = @{ Original = 0; Flipped = 0; Jitter = 0; Cutout = 0; FlippedCutout = 0 }
    foreach ($f in $files) {
        $base = Get-BaseNameNoExt $f.Name
        $cls = Classify-Image $base
        $counts[$cls] = $counts[$cls] + 1
    }

    $total = [int]($counts.Original + $counts.Flipped + $counts.Jitter + $counts.Cutout + $counts.FlippedCutout)
    $rows += [PSCustomObject]@{
        Species = $folder.Name
        TotalCount = $total
        Original = [int]$counts.Original
        Flipped  = [int]$counts.Flipped
        Jitter   = [int]$counts.Jitter
        Cutout   = [int]$counts.Cutout
        FlippedCutout = [int]$counts.FlippedCutout
    }
}

if (-not $rows -or $rows.Count -eq 0) {
    Write-Output "No species folders found in: $outPath"
    return
}

# Determine target as the maximum total across species
$target = ($rows | Select-Object -ExpandProperty TotalCount | Measure-Object -Maximum).Maximum

# Build output with missing from target
$output = $rows |
    Select-Object Species,
                  TotalCount,
                  Original,
                  Flipped,
                  Jitter,
                  Cutout,
                  FlippedCutout,
                  @{Name='MissingFromTarget'; Expression = { [int]($target - $_.TotalCount) }} |
    Sort-Object Species

# Append a final TOTAL row with sums of each numeric column
$sumTotalCount     = ($output | Measure-Object -Property TotalCount -Sum).Sum
$sumOriginal       = ($output | Measure-Object -Property Original -Sum).Sum
$sumFlipped        = ($output | Measure-Object -Property Flipped -Sum).Sum
$sumJitter         = ($output | Measure-Object -Property Jitter -Sum).Sum
$sumCutout         = ($output | Measure-Object -Property Cutout -Sum).Sum
$sumFlippedCutout  = ($output | Measure-Object -Property FlippedCutout -Sum).Sum
$sumMissing        = ($output | Measure-Object -Property MissingFromTarget -Sum).Sum

$totalsRow = [PSCustomObject]@{
    Species = 'TOTAL'
    TotalCount = [int]$sumTotalCount
    Original   = [int]$sumOriginal
    Flipped    = [int]$sumFlipped
    Jitter     = [int]$sumJitter
    Cutout     = [int]$sumCutout
    FlippedCutout = [int]$sumFlippedCutout
    MissingFromTarget = [int]$sumMissing
}

$finalOutput = @()
$finalOutput += $output
$finalOutput += $totalsRow

Write-Output "Target (max images across species): $target"
Write-Output ""
$finalOutput | Format-Table -AutoSize
