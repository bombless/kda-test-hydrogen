#requires -Version 5.1
<#
.SYNOPSIS
  Push src/, test.sh and torchrun.sh to a GPU Kaggle Notebook through Kaggle's HTTP API.
.DESCRIPTION
  Reads kaggle.json in the project root:
    { "key": "<Kaggle API token>", "remote_data": "owner/dataset-slug" }
  Or remote_data may be a mounted path such as:
    /kaggle/input/datasets/owner/dataset-slug/data
  No Kaggle CLI, Python package, or other client is required locally.
#>
[CmdletBinding()]
param(
    [string]$KernelSlug = "kda-test-hydrogen-run",
    [string]$KernelTitle = "KDA Test Hydrogen Run",
    [switch]$Public,
    [int]$PollSeconds = 30,
    [int]$TimeoutHours = 12
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = (Resolve-Path $PSScriptRoot).Path
$configPath = Join-Path $ProjectRoot "kaggle.json"
if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "Missing $configPath. It must contain key and remote_data."
}
$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
$token = [string]$config.key
$remoteData = ([string]$config.remote_data).Trim().TrimEnd("/")
if ([string]::IsNullOrWhiteSpace($token)) { throw "kaggle.json: 'key' is empty." }
if ([string]::IsNullOrWhiteSpace($remoteData)) { throw "kaggle.json: 'remote_data' is empty." }

# Resolve the authenticated Kaggle username through Kaggle's HTTP API.
$headers = @{
    Authorization = "Bearer $token"
    Accept = "application/json"
}
$whoAmIUri = "https://api.kaggle.com/v1/api.v1.DiagnosticsService/Hello"
try {
    $whoAmI = Invoke-RestMethod -Method Post -Uri $whoAmIUri -Headers $headers -ContentType "application/json" -Body "{}"
}
catch {
    $detail = $_.ErrorDetails.Message
    if ([string]::IsNullOrWhiteSpace($detail)) { $detail = $_.Exception.Message }
    throw "Could not retrieve the authenticated Kaggle username. Check that kaggle.json contains a valid API token. Kaggle API error: $detail"
}
$username = [string]$whoAmI.userName
if ([string]::IsNullOrWhiteSpace($username)) {
    throw "Kaggle API did not return userName. Check that kaggle.json contains a valid API token."
}
if ($username -notmatch '^[A-Za-z0-9_-]+
if ($KernelSlug -notmatch '^[a-zA-Z0-9-]+$') { throw "KernelSlug may contain only letters, numbers, and hyphens." }

if ($remoteData -match '^/kaggle/input/datasets/([^/]+)/([^/]+)(/.*)?$') {
    $dataset = "$($Matches[1])/$($Matches[2])"
    $datasetMount = $remoteData
}
elseif ($remoteData -match '^[^/\s]+/[^/\s]+$') {
    $dataset = $remoteData
    $datasetMount = "/kaggle/input/$($remoteData.Split('/')[1])"
}
else {
    throw "remote_data must be owner/dataset-slug or /kaggle/input/datasets/owner/dataset-slug/..."
}

foreach ($item in @("src", "test.sh", "torchrun.sh")) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $item))) { throw "Missing required project item: $item" }
}

# The notebook writes the uploaded project files into its working directory.
# Convert the hard-coded dataset path in the uploaded shell script to the configured env var.
$files = [ordered]@{}
$srcRoot = Join-Path $ProjectRoot "src"
Get-ChildItem -LiteralPath $srcRoot -File -Recurse | ForEach-Object {
    $relative = "src/" + $_.FullName.Substring($srcRoot.Length).TrimStart([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar).Replace("\", "/")
    $files[$relative] = [Convert]::ToBase64String([IO.File]::ReadAllBytes($_.FullName))
}
foreach ($name in @("test.sh", "torchrun.sh")) {
    $path = Join-Path $ProjectRoot $name
    $raw = [IO.File]::ReadAllText($path)
    if ($name -eq "torchrun.sh") {
        $raw = $raw.Replace('KAGGLE_DIR="/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data"', 'KAGGLE_DIR="${KAGGLE_DATA_DIR:-/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data}"')
    }
    $files[$name] = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($raw))
}
$filesJson = $files | ConvertTo-Json -Compress -Depth 10

$python = @"
import os, json, base64, subprocess
from pathlib import Path

payload = json.loads(r'''$filesJson''')
for name, encoded in payload.items():
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(encoded))

os.environ["KAGGLE_DATA_DIR"] = r"$datasetMount"
print("Dataset directory:", os.environ["KAGGLE_DATA_DIR"])
import torch
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("Kaggle GPU is not available")
print("GPU:", torch.cuda.get_device_name(0))

subprocess.run(["bash", "test.sh"], check=True)
subprocess.run(["bash", "torchrun.sh"], check=True)
"@

$notebook = @{
    nbformat = 4
    nbformat_minor = 5
    metadata = @{
        kernelspec = @{ display_name = "Python 3"; language = "python"; name = "python3" }
        language_info = @{ name = "python" }
    }
    cells = @(@{
        cell_type = "code"
        execution_count = $null
        metadata = @{}
        outputs = @()
        source = @($python -split "(?<=`n)")
    })
}
$notebookText = $notebook | ConvertTo-Json -Depth 30 -Compress

$body = @{
    slug = "$username/$KernelSlug"
    newTitle = $KernelTitle
    text = $notebookText
    language = "python"
    kernelType = "notebook"
    isPrivate = (-not $Public.IsPresent)
    enableGpu = $true
    enableInternet = $true
    datasetDataSources = @($dataset)
}
$uri = "https://www.kaggle.com/api/v1/kernels/push"
Write-Host "Submitting $username/$KernelSlug to Kaggle REST API (GPU enabled)..."
try {
    $push = Invoke-RestMethod -Method Post -Uri $uri -Headers $headers -ContentType "application/json" -Body ($body | ConvertTo-Json -Depth 20 -Compress)
}
catch {
    $detail = $_.ErrorDetails.Message
    if ([string]::IsNullOrWhiteSpace($detail)) { $detail = $_.Exception.Message }
    throw "Kaggle API push failed: $detail"
}
$push | ConvertTo-Json -Depth 10 | Write-Host

Write-Host "Kernel submitted. Polling latest run status..."
$deadline = (Get-Date).AddHours($TimeoutHours)
$encodedUser = [uri]::EscapeDataString($username)
$encodedSlug = [uri]::EscapeDataString($KernelSlug)
$statusUri = "https://www.kaggle.com/api/v1/kernels/status?userName=$encodedUser&kernelSlug=$encodedSlug"
do {
    Start-Sleep -Seconds $PollSeconds
    try {
        $status = Invoke-RestMethod -Method Get -Uri $statusUri -Headers $headers
    }
    catch {
        $detail = $_.ErrorDetails.Message
        if ([string]::IsNullOrWhiteSpace($detail)) { $detail = $_.Exception.Message }
        throw "Could not query Kaggle kernel status: $detail"
    }
    $statusText = $status | ConvertTo-Json -Depth 10 -Compress
    Write-Host $statusText
    if ($statusText -match '(?i)"status"\s*:\s*"(complete|completed|success)"|\bCOMPLETE\b') { break }
    if ($statusText -match '(?i)"status"\s*:\s*"(error|failed)"|\bERROR\b') { throw "Kaggle notebook execution failed: $statusText" }
    if ((Get-Date) -gt $deadline) { throw "Timed out after $TimeoutHours hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }
} while ($true)

Write-Host "Kaggle notebook completed: https://www.kaggle.com/code/$username/$KernelSlug"
) { throw "Kaggle API returned an invalid username." }
if ($KernelSlug -notmatch '^[a-zA-Z0-9-]+$') { throw "KernelSlug may contain only letters, numbers, and hyphens." }

if ($remoteData -match '^/kaggle/input/datasets/([^/]+)/([^/]+)(/.*)?$') {
    $dataset = "$($Matches[1])/$($Matches[2])"
    $datasetMount = $remoteData
}
elseif ($remoteData -match '^[^/\s]+/[^/\s]+$') {
    $dataset = $remoteData
    $datasetMount = "/kaggle/input/$($remoteData.Split('/')[1])"
}
else {
    throw "remote_data must be owner/dataset-slug or /kaggle/input/datasets/owner/dataset-slug/..."
}

foreach ($item in @("src", "test.sh", "torchrun.sh")) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $item))) { throw "Missing required project item: $item" }
}

# The notebook writes the uploaded project files into its working directory.
# Convert the hard-coded dataset path in the uploaded shell script to the configured env var.
$files = [ordered]@{}
$srcRoot = Join-Path $ProjectRoot "src"
Get-ChildItem -LiteralPath $srcRoot -File -Recurse | ForEach-Object {
    $relative = "src/" + $_.FullName.Substring($srcRoot.Length).TrimStart([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar).Replace("\", "/")
    $files[$relative] = [Convert]::ToBase64String([IO.File]::ReadAllBytes($_.FullName))
}
foreach ($name in @("test.sh", "torchrun.sh")) {
    $path = Join-Path $ProjectRoot $name
    $raw = [IO.File]::ReadAllText($path)
    if ($name -eq "torchrun.sh") {
        $raw = $raw.Replace('KAGGLE_DIR="/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data"', 'KAGGLE_DIR="${KAGGLE_DATA_DIR:-/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data}"')
    }
    $files[$name] = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($raw))
}
$filesJson = $files | ConvertTo-Json -Compress -Depth 10

$python = @"
import os, json, base64, subprocess
from pathlib import Path

payload = json.loads(r'''$filesJson''')
for name, encoded in payload.items():
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(encoded))

os.environ["KAGGLE_DATA_DIR"] = r"$datasetMount"
print("Dataset directory:", os.environ["KAGGLE_DATA_DIR"])
import torch
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("Kaggle GPU is not available")
print("GPU:", torch.cuda.get_device_name(0))

subprocess.run(["bash", "test.sh"], check=True)
subprocess.run(["bash", "torchrun.sh"], check=True)
"@

$notebook = @{
    nbformat = 4
    nbformat_minor = 5
    metadata = @{
        kernelspec = @{ display_name = "Python 3"; language = "python"; name = "python3" }
        language_info = @{ name = "python" }
    }
    cells = @(@{
        cell_type = "code"
        execution_count = $null
        metadata = @{}
        outputs = @()
        source = @($python -split "(?<=`n)")
    })
}
$notebookText = $notebook | ConvertTo-Json -Depth 30 -Compress

$body = @{
    slug = "$username/$KernelSlug"
    newTitle = $KernelTitle
    text = $notebookText
    language = "python"
    kernelType = "notebook"
    isPrivate = (-not $Public.IsPresent)
    enableGpu = $true
    enableInternet = $true
    datasetDataSources = @($dataset)
}
$headers = @{
    Authorization = "Bearer $token"
    Accept = "application/json"
}
$uri = "https://www.kaggle.com/api/v1/kernels/push"
Write-Host "Submitting $username/$KernelSlug to Kaggle REST API (GPU enabled)..."
try {
    $push = Invoke-RestMethod -Method Post -Uri $uri -Headers $headers -ContentType "application/json" -Body ($body | ConvertTo-Json -Depth 20 -Compress)
}
catch {
    $detail = $_.ErrorDetails.Message
    if ([string]::IsNullOrWhiteSpace($detail)) { $detail = $_.Exception.Message }
    throw "Kaggle API push failed: $detail"
}
$push | ConvertTo-Json -Depth 10 | Write-Host

Write-Host "Kernel submitted. Polling latest run status..."
$deadline = (Get-Date).AddHours($TimeoutHours)
$encodedUser = [uri]::EscapeDataString($username)
$encodedSlug = [uri]::EscapeDataString($KernelSlug)
$statusUri = "https://www.kaggle.com/api/v1/kernels/status?userName=$encodedUser&kernelSlug=$encodedSlug"
do {
    Start-Sleep -Seconds $PollSeconds
    try {
        $status = Invoke-RestMethod -Method Get -Uri $statusUri -Headers $headers
    }
    catch {
        $detail = $_.ErrorDetails.Message
        if ([string]::IsNullOrWhiteSpace($detail)) { $detail = $_.Exception.Message }
        throw "Could not query Kaggle kernel status: $detail"
    }
    $statusText = $status | ConvertTo-Json -Depth 10 -Compress
    Write-Host $statusText
    if ($statusText -match '(?i)"status"\s*:\s*"(complete|completed|success)"|\bCOMPLETE\b') { break }
    if ($statusText -match '(?i)"status"\s*:\s*"(error|failed)"|\bERROR\b') { throw "Kaggle notebook execution failed: $statusText" }
    if ((Get-Date) -gt $deadline) { throw "Timed out after $TimeoutHours hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }
} while ($true)

Write-Host "Kaggle notebook completed: https://www.kaggle.com/code/$username/$KernelSlug"
