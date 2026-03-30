# Update Azure SQL Server Firewall Rule with Current IP
# This script gets your current public IP and adds/updates a firewall rule
# to allow access to the Azure SQL Database

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Azure SQL Server - Firewall Rule Update" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""

# Check if Azure CLI is installed and user is logged in
Write-Host "Checking Azure CLI authentication..." -ForegroundColor Yellow
try {
    $account = az account show 2>&1 | ConvertFrom-Json
    Write-Host "✓ Authenticated as: $($account.user.name)" -ForegroundColor Green
} catch {
    Write-Host "✗ Not authenticated with Azure CLI" -ForegroundColor Red
    Write-Host "Please run: az login" -ForegroundColor Yellow
    exit 1
}

# Get current public IP address
Write-Host ""
Write-Host "Detecting your public IP address..." -ForegroundColor Yellow
try {
    $publicIP = (Invoke-RestMethod -Uri "https://api.ipify.org?format=text" -TimeoutSec 10).Trim()
    Write-Host "✓ Your public IP: $publicIP" -ForegroundColor Green
} catch {
    Write-Host "✗ Failed to detect public IP address" -ForegroundColor Red
    Write-Host "Error: $_" -ForegroundColor Red
    exit 1
}

# Configuration - modify these or set as environment variables
$serverName = "<your-sql-server-name>"
$resourceGroup = "<your-resource-group>"

# If not in environment, prompt user
if (-not $serverName) {
    Write-Host ""
    $serverName = Read-Host "Enter Azure SQL Server name (without .database.windows.net)"
}

if (-not $resourceGroup) {
    Write-Host ""
    $resourceGroup = Read-Host "Enter Resource Group name"
}

# Strip .database.windows.net suffix if present (in case user provides full URL)
$serverName = $serverName -replace '\.database\.windows\.net$', ''

# Firewall rule name
$ruleName = "ClientIP-$env:USERNAME-$(Get-Date -Format 'yyyyMMdd')"

Write-Host ""
Write-Host "Configuration:" -ForegroundColor Cyan
Write-Host "  Server: $serverName" -ForegroundColor White
Write-Host "  Resource Group: $resourceGroup" -ForegroundColor White
Write-Host "  Rule Name: $ruleName" -ForegroundColor White
Write-Host "  IP Address: $publicIP" -ForegroundColor White

# Confirm before proceeding
Write-Host ""
$confirm = Read-Host "Update firewall rule? (Y/n)"
if ($confirm -eq 'n' -or $confirm -eq 'N') {
    Write-Host "Cancelled." -ForegroundColor Yellow
    exit 0
}

# Update firewall rule
Write-Host ""
Write-Host "Updating firewall rule..." -ForegroundColor Yellow

try {
    # Check if rule already exists
    $existingRule = az sql server firewall-rule show `
        --resource-group $resourceGroup `
        --server $serverName `
        --name $ruleName `
        2>$null | ConvertFrom-Json
    
    if ($existingRule) {
        Write-Host "Updating existing rule '$ruleName'..." -ForegroundColor Yellow
        az sql server firewall-rule update `
            --resource-group $resourceGroup `
            --server $serverName `
            --name $ruleName `
            --start-ip-address $publicIP `
            --end-ip-address $publicIP | Out-Null
    } else {
        Write-Host "Creating new rule '$ruleName'..." -ForegroundColor Yellow
        az sql server firewall-rule create `
            --resource-group $resourceGroup `
            --server $serverName `
            --name $ruleName `
            --start-ip-address $publicIP `
            --end-ip-address $publicIP | Out-Null
    }
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Firewall rule updated successfully!" -ForegroundColor Green
        Write-Host ""
        Write-Host "You can now connect to the database from this IP address." -ForegroundColor Cyan
        
        # List all firewall rules
        Write-Host ""
        Write-Host "Current firewall rules:" -ForegroundColor Cyan
        az sql server firewall-rule list `
            --resource-group $resourceGroup `
            --server $serverName `
            --output table
    } else {
        Write-Host "✗ Failed to update firewall rule" -ForegroundColor Red
        exit 1
    }
} catch {
    Write-Host "✗ Error updating firewall rule" -ForegroundColor Red
    Write-Host "Error: $_" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Done!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""
Write-Host "Tip: Set environment variables to skip prompts:" -ForegroundColor Yellow
Write-Host '  $env:DB_SERVER_NAME = "your-server-name"' -ForegroundColor Gray
Write-Host '  $env:DB_RESOURCE_GROUP = "your-resource-group"' -ForegroundColor Gray
Write-Host ""
