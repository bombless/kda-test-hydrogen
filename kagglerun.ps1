#requires -Version 5.1
<#
.SYNOPSIS
  Upload this project's src/, test.sh and torchrun.sh to a private GPU Kaggle Notebook,
  then wait for its execution.
.DESCRIPTION
  Reads .\kaggle.json (gitignored) with:
    { "key": "<Kaggle API token>", "remote_data": "/kaggle/input/datasets/owner/dataset/path" }
  remote_data may also be a Kaggle dataset slug: "owner/dataset-slug".
  KAGGLE_USERNAME may be set in the environment. If absent, it is prompted for,
  because Kaggle kernel IDs require the account username.
#>
[CmdletBinding()]
param(
    [string]$KernelSlug = "kda-test-hydrogen-run",
    [string]$KernelTitle = "KDA Test Hydrogen Run",
    [switch]$Public
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot ".")).Path
$ConfigPath = Join-Path $ProjectRoot "kaggle.json"
if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
    throw "Missing $ConfigPath. Create it with key and remote_data fields."
}

$config = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace([string]$config.key)) {
    throw "kaggle.json must contain a non-empty 'key' field (Kaggle API token)."
}
if ([string]::IsNullOrWhiteSpace([string]$config.remote_data)) {
    throw "kaggle.json must contain a non-empty 'remote_data' field (Kaggle dataset slug, e.g. owner/dataset-slug)."
}

$remoteData = ([string]$config.remote_data).Trim().TrimEnd("/")
if ($remoteData -match '^/kaggle/input/datasets/([^/]+)/([^/]+)(/.*)?

$username = $env:KAGGLE_USERNAME
if ([string]::IsNullOrWhiteSpace($username)) {
    $username = Read-Host "Kaggle username (needed for the Notebook ID)"
}
if ([string]::IsNullOrWhiteSpace($username) -or $username -match '[/\s]') {
    throw "A valid Kaggle username is required. You can set KAGGLE_USERNAME to avoid this prompt."
}
if ($KernelSlug -notmatch '^[a-zA-Z0-9-]+$') {
    throw "KernelSlug may contain only letters, numbers, and hyphens."
}

# Kaggle CLI's token-based authentication.
$env:KAGGLE_API_TOKEN = [string]$config.key
$env:KAGGLE_USERNAME = $username

$kaggle = Get-Command kaggle -ErrorAction SilentlyContinue
if (-not $kaggle) {
    throw "Kaggle CLI was not found. Install it with: py -m pip install --upgrade kaggle"
}

$required = @("src", "test.sh", "torchrun.sh")
foreach ($item in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $item))) {
        throw "Required project item is missing: $item"
    }
}

$tempRoot = Join-Path ([IO.Path]::GetTempPath()) ("kagglerun-" + [guid]::NewGuid().ToString("N"))
$uploadDir = Join-Path $tempRoot "kernel"
New-Item -ItemType Directory -Path $uploadDir -Force | Out-Null

try {
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "src") -Destination $uploadDir -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "test.sh") -Destination $uploadDir -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "torchrun.sh") -Destination $uploadDir -Force
    # Make torchrun.sh consume the dataset path configured by kaggle.json.
    $uploadedTorchrun = Join-Path $uploadDir "torchrun.sh"
    $torchrunText = Get-Content -LiteralPath $uploadedTorchrun -Raw -Encoding UTF8
    $torchrunText = $torchrunText.Replace('KAGGLE_DIR="/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data"', 'KAGGLE_DIR="${KAGGLE_DATA_DIR:-/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data}"')
    Set-Content -LiteralPath $uploadedTorchrun -Value $torchrunText -Encoding UTF8

    $notebookPath = Join-Path $uploadDir "kaggle_runner.ipynb"
    $pythonCell = @"
import os
import subprocess
from pathlib import Path

DATASET_DIR = Path(r"$datasetMount")
os.environ["KAGGLE_DATA_DIR"] = str(DATASET_DIR)
print(f"Kaggle dataset: {DATASET_DIR} (exists={DATASET_DIR.exists()})")
print(f"GPU available: {subprocess.run(['python', '-c', 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No CUDA device\")'], check=True).returncode == 0}")

# Keep the requested order; stop immediately if either command fails.
subprocess.run(["bash", "test.sh"], check=True)
subprocess.run(["bash", "torchrun.sh"], check=True)
"@
    $notebook = @{
        nbformat = 4
        nbformat_minor = 4
        metadata = @{
            kernelspec = @{ display_name = "Python 3"; language = "python"; name = "python3" }
            language_info = @{ name = "python" }
        }
        cells = @(
            @{
                cell_type = "code"
                execution_count = $null
                metadata = @{}
                outputs = @()
                source = @($pythonCell -split "(?<=`n)")
            }
        )
    }
    $notebook | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $notebookPath -Encoding UTF8

    $metadata = @{
        id = "$username/$KernelSlug"
        title = $KernelTitle
        code_file = "kaggle_runner.ipynb"
        language = "python"
        kernel_type = "notebook"
        is_private = (-not $Public.IsPresent)
        enable_gpu = $true
        enable_internet = $true
        dataset_sources = @($dataset)
        competition_sources = @()
        kernel_sources = @()
    }
    $metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $uploadDir "kernel-metadata.json") -Encoding UTF8

    Write-Host "Uploading $($username)/$KernelSlug with GPU enabled..."
    & $kaggle.Source kernels push -p $uploadDir
    if ($LASTEXITCODE -ne 0) { throw "Kaggle kernel upload failed (exit code $LASTEXITCODE)." }

    Write-Host "Notebook submitted. Waiting for Kaggle execution to finish..."
    $deadline = (Get-Date).AddHours(12)
    do {
        Start-Sleep -Seconds 30
        $statusOutput = & $kaggle.Source kernels status "$username/$KernelSlug" 2>&1
        $statusExit = $LASTEXITCODE
        $statusText = ($statusOutput | Out-String).Trim()
        Write-Host $statusText
        if ($statusExit -ne 0) {
            throw "Could not query Kaggle kernel status: $statusText"
        }
        if ($statusText -match '(?i)complete|finished|success') { break }
        if ($statusText -match '(?i)error|failed') { throw "Kaggle notebook execution failed: $statusText" }
        if ((Get-Date) -gt $deadline) { throw "Timed out waiting for Kaggle after 12 hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }
    } while ($true)

    Write-Host "Kaggle notebook finished: https://www.kaggle.com/code/$username/$KernelSlug"
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}
) {
    # Legacy Kaggle input path form, e.g. /kaggle/input/datasets/owner/dataset/data.
    $dataset = "$($Matches[1])/$($Matches[2])"
    $datasetMount = $remoteData
}
elseif ($remoteData -match '^/kaggle/input/([^/]+)(/.*)?

$username = $env:KAGGLE_USERNAME
if ([string]::IsNullOrWhiteSpace($username)) {
    $username = Read-Host "Kaggle username (needed for the Notebook ID)"
}
if ([string]::IsNullOrWhiteSpace($username) -or $username -match '[/\s]') {
    throw "A valid Kaggle username is required. You can set KAGGLE_USERNAME to avoid this prompt."
}
if ($KernelSlug -notmatch '^[a-zA-Z0-9-]+$') {
    throw "KernelSlug may contain only letters, numbers, and hyphens."
}

# Kaggle CLI's token-based authentication.
$env:KAGGLE_API_TOKEN = [string]$config.key
$env:KAGGLE_USERNAME = $username

$kaggle = Get-Command kaggle -ErrorAction SilentlyContinue
if (-not $kaggle) {
    throw "Kaggle CLI was not found. Install it with: py -m pip install --upgrade kaggle"
}

$required = @("src", "test.sh", "torchrun.sh")
foreach ($item in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $item))) {
        throw "Required project item is missing: $item"
    }
}

$tempRoot = Join-Path ([IO.Path]::GetTempPath()) ("kagglerun-" + [guid]::NewGuid().ToString("N"))
$uploadDir = Join-Path $tempRoot "kernel"
New-Item -ItemType Directory -Path $uploadDir -Force | Out-Null

try {
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "src") -Destination $uploadDir -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "test.sh") -Destination $uploadDir -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "torchrun.sh") -Destination $uploadDir -Force

    # Kaggle mounts remote_data under /kaggle/input/<owner>/<dataset-name>.
    $datasetParts = $dataset.Split("/")
    $datasetMount = "/kaggle/input/$($datasetParts[0])/$($datasetParts[1])"
    $notebookPath = Join-Path $uploadDir "kaggle_runner.ipynb"
    $pythonCell = @"
import os
import subprocess
from pathlib import Path

DATASET_DIR = Path(r"$datasetMount")
os.environ["KAGGLE_DATA_DIR"] = str(DATASET_DIR)
print(f"Kaggle dataset: {DATASET_DIR} (exists={DATASET_DIR.exists()})")
print(f"GPU available: {subprocess.run(['python', '-c', 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No CUDA device\")'], check=True).returncode == 0}")

# Keep the requested order; stop immediately if either command fails.
subprocess.run(["bash", "test.sh"], check=True)
subprocess.run(["bash", "torchrun.sh"], check=True)
"@
    $notebook = @{
        nbformat = 4
        nbformat_minor = 4
        metadata = @{
            kernelspec = @{ display_name = "Python 3"; language = "python"; name = "python3" }
            language_info = @{ name = "python" }
        }
        cells = @(
            @{
                cell_type = "code"
                execution_count = $null
                metadata = @{}
                outputs = @()
                source = @($pythonCell -split "(?<=`n)")
            }
        )
    }
    $notebook | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $notebookPath -Encoding UTF8

    $metadata = @{
        id = "$username/$KernelSlug"
        title = $KernelTitle
        code_file = "kaggle_runner.ipynb"
        language = "python"
        kernel_type = "notebook"
        is_private = (-not $Public.IsPresent)
        enable_gpu = $true
        enable_internet = $true
        dataset_sources = @($dataset)
        competition_sources = @()
        kernel_sources = @()
    }
    $metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $uploadDir "kernel-metadata.json") -Encoding UTF8

    Write-Host "Uploading $($username)/$KernelSlug with GPU enabled..."
    & $kaggle.Source kernels push -p $uploadDir
    if ($LASTEXITCODE -ne 0) { throw "Kaggle kernel upload failed (exit code $LASTEXITCODE)." }

    Write-Host "Notebook submitted. Waiting for Kaggle execution to finish..."
    $deadline = (Get-Date).AddHours(12)
    do {
        Start-Sleep -Seconds 30
        $statusOutput = & $kaggle.Source kernels status "$username/$KernelSlug" 2>&1
        $statusExit = $LASTEXITCODE
        $statusText = ($statusOutput | Out-String).Trim()
        Write-Host $statusText
        if ($statusExit -ne 0) {
            throw "Could not query Kaggle kernel status: $statusText"
        }
        if ($statusText -match '(?i)complete|finished|success') { break }
        if ($statusText -match '(?i)error|failed') { throw "Kaggle notebook execution failed: $statusText" }
        if ((Get-Date) -gt $deadline) { throw "Timed out waiting for Kaggle after 12 hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }
    } while ($true)

    Write-Host "Kaggle notebook finished: https://www.kaggle.com/code/$username/$KernelSlug"
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}
) {
    throw "For an absolute Kaggle input path, use /kaggle/input/datasets/owner/dataset/... so the dataset source can be inferred, or provide owner/dataset-slug."
}
elseif ($remoteData -match '^[^/\s]+/[^/\s]+

$username = $env:KAGGLE_USERNAME
if ([string]::IsNullOrWhiteSpace($username)) {
    $username = Read-Host "Kaggle username (needed for the Notebook ID)"
}
if ([string]::IsNullOrWhiteSpace($username) -or $username -match '[/\s]') {
    throw "A valid Kaggle username is required. You can set KAGGLE_USERNAME to avoid this prompt."
}
if ($KernelSlug -notmatch '^[a-zA-Z0-9-]+$') {
    throw "KernelSlug may contain only letters, numbers, and hyphens."
}

# Kaggle CLI's token-based authentication.
$env:KAGGLE_API_TOKEN = [string]$config.key
$env:KAGGLE_USERNAME = $username

$kaggle = Get-Command kaggle -ErrorAction SilentlyContinue
if (-not $kaggle) {
    throw "Kaggle CLI was not found. Install it with: py -m pip install --upgrade kaggle"
}

$required = @("src", "test.sh", "torchrun.sh")
foreach ($item in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $item))) {
        throw "Required project item is missing: $item"
    }
}

$tempRoot = Join-Path ([IO.Path]::GetTempPath()) ("kagglerun-" + [guid]::NewGuid().ToString("N"))
$uploadDir = Join-Path $tempRoot "kernel"
New-Item -ItemType Directory -Path $uploadDir -Force | Out-Null

try {
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "src") -Destination $uploadDir -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "test.sh") -Destination $uploadDir -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "torchrun.sh") -Destination $uploadDir -Force

    # Kaggle mounts remote_data under /kaggle/input/<owner>/<dataset-name>.
    $datasetParts = $dataset.Split("/")
    $datasetMount = "/kaggle/input/$($datasetParts[0])/$($datasetParts[1])"
    $notebookPath = Join-Path $uploadDir "kaggle_runner.ipynb"
    $pythonCell = @"
import os
import subprocess
from pathlib import Path

DATASET_DIR = Path(r"$datasetMount")
os.environ["KAGGLE_DATA_DIR"] = str(DATASET_DIR)
print(f"Kaggle dataset: {DATASET_DIR} (exists={DATASET_DIR.exists()})")
print(f"GPU available: {subprocess.run(['python', '-c', 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No CUDA device\")'], check=True).returncode == 0}")

# Keep the requested order; stop immediately if either command fails.
subprocess.run(["bash", "test.sh"], check=True)
subprocess.run(["bash", "torchrun.sh"], check=True)
"@
    $notebook = @{
        nbformat = 4
        nbformat_minor = 4
        metadata = @{
            kernelspec = @{ display_name = "Python 3"; language = "python"; name = "python3" }
            language_info = @{ name = "python" }
        }
        cells = @(
            @{
                cell_type = "code"
                execution_count = $null
                metadata = @{}
                outputs = @()
                source = @($pythonCell -split "(?<=`n)")
            }
        )
    }
    $notebook | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $notebookPath -Encoding UTF8

    $metadata = @{
        id = "$username/$KernelSlug"
        title = $KernelTitle
        code_file = "kaggle_runner.ipynb"
        language = "python"
        kernel_type = "notebook"
        is_private = (-not $Public.IsPresent)
        enable_gpu = $true
        enable_internet = $true
        dataset_sources = @($dataset)
        competition_sources = @()
        kernel_sources = @()
    }
    $metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $uploadDir "kernel-metadata.json") -Encoding UTF8

    Write-Host "Uploading $($username)/$KernelSlug with GPU enabled..."
    & $kaggle.Source kernels push -p $uploadDir
    if ($LASTEXITCODE -ne 0) { throw "Kaggle kernel upload failed (exit code $LASTEXITCODE)." }

    Write-Host "Notebook submitted. Waiting for Kaggle execution to finish..."
    $deadline = (Get-Date).AddHours(12)
    do {
        Start-Sleep -Seconds 30
        $statusOutput = & $kaggle.Source kernels status "$username/$KernelSlug" 2>&1
        $statusExit = $LASTEXITCODE
        $statusText = ($statusOutput | Out-String).Trim()
        Write-Host $statusText
        if ($statusExit -ne 0) {
            throw "Could not query Kaggle kernel status: $statusText"
        }
        if ($statusText -match '(?i)complete|finished|success') { break }
        if ($statusText -match '(?i)error|failed') { throw "Kaggle notebook execution failed: $statusText" }
        if ((Get-Date) -gt $deadline) { throw "Timed out waiting for Kaggle after 12 hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }
    } while ($true)

    Write-Host "Kaggle notebook finished: https://www.kaggle.com/code/$username/$KernelSlug"
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}
) {
    $dataset = $remoteData
    # Kaggle mounts a dataset at /kaggle/input/<dataset-slug>.
    $datasetMount = "/kaggle/input/$($dataset.Split('/')[1])"
}
else {
    throw "remote_data must be an owner/dataset-slug or /kaggle/input/datasets/owner/dataset/... path; got '$remoteData'."
}

$username = $env:KAGGLE_USERNAME
if ([string]::IsNullOrWhiteSpace($username)) {
    $username = Read-Host "Kaggle username (needed for the Notebook ID)"
}
if ([string]::IsNullOrWhiteSpace($username) -or $username -match '[/\s]') {
    throw "A valid Kaggle username is required. You can set KAGGLE_USERNAME to avoid this prompt."
}
if ($KernelSlug -notmatch '^[a-zA-Z0-9-]+$') {
    throw "KernelSlug may contain only letters, numbers, and hyphens."
}

# Kaggle CLI's token-based authentication.
$env:KAGGLE_API_TOKEN = [string]$config.key
$env:KAGGLE_USERNAME = $username

$kaggle = Get-Command kaggle -ErrorAction SilentlyContinue
if (-not $kaggle) {
    throw "Kaggle CLI was not found. Install it with: py -m pip install --upgrade kaggle"
}

$required = @("src", "test.sh", "torchrun.sh")
foreach ($item in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $item))) {
        throw "Required project item is missing: $item"
    }
}

$tempRoot = Join-Path ([IO.Path]::GetTempPath()) ("kagglerun-" + [guid]::NewGuid().ToString("N"))
$uploadDir = Join-Path $tempRoot "kernel"
New-Item -ItemType Directory -Path $uploadDir -Force | Out-Null

try {
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "src") -Destination $uploadDir -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "test.sh") -Destination $uploadDir -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "torchrun.sh") -Destination $uploadDir -Force

    # Kaggle mounts remote_data under /kaggle/input/<owner>/<dataset-name>.
    $datasetParts = $dataset.Split("/")
    $datasetMount = "/kaggle/input/$($datasetParts[0])/$($datasetParts[1])"
    $notebookPath = Join-Path $uploadDir "kaggle_runner.ipynb"
    $pythonCell = @"
import os
import subprocess
from pathlib import Path

DATASET_DIR = Path(r"$datasetMount")
os.environ["KAGGLE_DATA_DIR"] = str(DATASET_DIR)
print(f"Kaggle dataset: {DATASET_DIR} (exists={DATASET_DIR.exists()})")
print(f"GPU available: {subprocess.run(['python', '-c', 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No CUDA device\")'], check=True).returncode == 0}")

# Keep the requested order; stop immediately if either command fails.
subprocess.run(["bash", "test.sh"], check=True)
subprocess.run(["bash", "torchrun.sh"], check=True)
"@
    $notebook = @{
        nbformat = 4
        nbformat_minor = 4
        metadata = @{
            kernelspec = @{ display_name = "Python 3"; language = "python"; name = "python3" }
            language_info = @{ name = "python" }
        }
        cells = @(
            @{
                cell_type = "code"
                execution_count = $null
                metadata = @{}
                outputs = @()
                source = @($pythonCell -split "(?<=`n)")
            }
        )
    }
    $notebook | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $notebookPath -Encoding UTF8

    $metadata = @{
        id = "$username/$KernelSlug"
        title = $KernelTitle
        code_file = "kaggle_runner.ipynb"
        language = "python"
        kernel_type = "notebook"
        is_private = (-not $Public.IsPresent)
        enable_gpu = $true
        enable_internet = $true
        dataset_sources = @($dataset)
        competition_sources = @()
        kernel_sources = @()
    }
    $metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $uploadDir "kernel-metadata.json") -Encoding UTF8

    Write-Host "Uploading $($username)/$KernelSlug with GPU enabled..."
    & $kaggle.Source kernels push -p $uploadDir
    if ($LASTEXITCODE -ne 0) { throw "Kaggle kernel upload failed (exit code $LASTEXITCODE)." }

    Write-Host "Notebook submitted. Waiting for Kaggle execution to finish..."
    $deadline = (Get-Date).AddHours(12)
    do {
        Start-Sleep -Seconds 30
        $statusOutput = & $kaggle.Source kernels status "$username/$KernelSlug" 2>&1
        $statusExit = $LASTEXITCODE
        $statusText = ($statusOutput | Out-String).Trim()
        Write-Host $statusText
        if ($statusExit -ne 0) {
            throw "Could not query Kaggle kernel status: $statusText"
        }
        if ($statusText -match '(?i)complete|finished|success') { break }
        if ($statusText -match '(?i)error|failed') { throw "Kaggle notebook execution failed: $statusText" }
        if ((Get-Date) -gt $deadline) { throw "Timed out waiting for Kaggle after 12 hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }
    } while ($true)

    Write-Host "Kaggle notebook finished: https://www.kaggle.com/code/$username/$KernelSlug"
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}
