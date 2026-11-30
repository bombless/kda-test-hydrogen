#requires -Version 5.1
<#
.SYNOPSIS
  Push src/, test.sh and torchrun.sh to a GPU Kaggle Notebook through Kaggle's HTTP API,
  then stream the notebook's cell output to the local console while it runs.
.DESCRIPTION
  Reads kaggle.json in the project root:
    { "key": "<Kaggle API token>", "remote_data": "owner/dataset-slug" }
  Or remote_data may be a mounted path such as:
    /kaggle/input/datasets/owner/dataset-slug/data
  No Kaggle CLI, Python package, or other client is required locally.

  How output reaches this console as early as possible:
    * In the notebook, child processes run with PYTHONUNBUFFERED=1 so their output is not
      held back in ~8 KB pipe buffers, and tqdm refreshes are throttled (-TqdmMinInterval)
      so the run log stays small and quick to download.
    * Locally, the run log is polled every -OutputPollSeconds (backing off while nothing new
      arrives) and the kernel status every -StatusPollSeconds, independently of each other.
    * A [probe] message tells you whether Kaggle really serves the log while the kernel is
      RUNNING. If it only serves it after the run has ended, faster polling cannot help and
      the notebook would have to push its log lines somewhere else.
#>
[CmdletBinding()]
param(
    [string]$KernelSlug = "kda-test-hydrogen-run",
    [string]$KernelTitle = "KDA Test Hydrogen Run",
    [switch]$Public,
    [switch]$Force,
    [ValidateRange(1, 300)][int]$OutputPollSeconds = 3,
    [ValidateRange(5, 600)][int]$StatusPollSeconds = 15,
    [ValidateRange(1, 3600)][int]$TqdmMinInterval = 5,
    [int]$TimeoutHours = 12
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
# Progress rendering makes Invoke-WebRequest / Invoke-RestMethod very slow in Windows PowerShell 5.1.
$ProgressPreference = "SilentlyContinue"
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

$headers = @{
    Authorization = "Bearer $token"
    Accept = "application/json"
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
$script:midLine = $false   # $true when the last thing written to the console did not end with a newline

function Write-Meta {
    # Print a script message on its own line, even if streamed log text stopped mid-line.
    param([string]$Message)
    if ($script:midLine) { Write-Host ""; $script:midLine = $false }
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message)
}

function Get-Prop {
    # Strict-mode-safe property read for PSCustomObject and dictionary results.
    param($Obj, [string]$Name)
    if ($null -eq $Obj) { return $null }
    if ($Obj -is [System.Collections.IDictionary]) {
        if ($Obj.Contains($Name)) { return $Obj[$Name] }
        return $null
    }
    $p = $Obj.PSObject.Properties[$Name]
    if ($null -ne $p) { return $p.Value }
    return $null
}

function Get-ErrorDetail {
    param($ErrorRecord)
    $detail = $null
    if ($null -ne $ErrorRecord.ErrorDetails) { $detail = $ErrorRecord.ErrorDetails.Message }
    if ([string]::IsNullOrWhiteSpace($detail)) { $detail = $ErrorRecord.Exception.Message }
    return $detail
}

function ConvertFrom-JsonLarge {
    param([string]$Text)
    try { return ($Text | ConvertFrom-Json) }
    catch {
        if ($PSVersionTable.PSVersion.Major -ge 6) { throw }
        # Windows PowerShell 5.1: the JSON deserializer can hit its default 2 MB limit on long logs.
        Add-Type -AssemblyName System.Web.Extensions
        $ser = New-Object System.Web.Script.Serialization.JavaScriptSerializer
        $ser.MaxJsonLength = [int]::MaxValue
        return $ser.DeserializeObject($Text)
    }
}

function Invoke-KaggleJson {
    # GET a Kaggle API URL and parse the JSON body. Decodes the raw bytes as UTF-8 explicitly,
    # and avoids Invoke-RestMethod's size limit on large JSON responses in Windows PowerShell 5.1.
    param([string]$Uri)
    $resp = Invoke-WebRequest -UseBasicParsing -Method Get -Uri $Uri -Headers $headers -TimeoutSec 30
    $text = [Text.Encoding]::UTF8.GetString($resp.RawContentStream.ToArray())
    if ([string]::IsNullOrWhiteSpace($text)) { return $null }
    return ConvertFrom-JsonLarge $text
}

# Resolve the authenticated Kaggle username through Kaggle's HTTP API.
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
if ($username -notmatch '^[A-Za-z0-9_-]+$') {
    throw "Kaggle API returned an invalid username."
}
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

# NOTE: this is an expandable here-string. Do not put a dollar sign or a backtick in the Python code
# unless it is meant to be expanded by PowerShell ($filesJson, $datasetMount, $TqdmMinInterval).
$python = @"
import os, json, base64, subprocess, sys
from pathlib import Path

print("[kernel] cell started", flush=True)

payload = json.loads(r'''$filesJson''')
for name, encoded in payload.items():
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(encoded))

os.environ["KAGGLE_DATA_DIR"] = r"$datasetMount"
# Child processes write to a pipe, so Python would block-buffer their stdout (~8 KB) and the
# output would only show up in bursts. Unbuffered mode is inherited by torchrun workers too.
os.environ["PYTHONUNBUFFERED"] = "1"
# Once piped, tqdm emits one log line per refresh. Throttle it so the run log stays small.
os.environ.setdefault("TQDM_MININTERVAL", "$TqdmMinInterval")
print("Dataset directory:", os.environ["KAGGLE_DATA_DIR"], flush=True)
import torch
print("CUDA available:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("Kaggle GPU is not available")
print("GPU:", torch.cuda.get_device_name(0), flush=True)

def run_and_stream(cmd):
    print("[kernel] running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd} failed with code {proc.returncode}")

run_and_stream(["bash", "test.sh"])
run_and_stream(["bash", "torchrun.sh"])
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
$preUri = "https://www.kaggle.com/api/v1/kernels/status?userName=$([uri]::EscapeDataString($username))&kernelSlug=$([uri]::EscapeDataString($KernelSlug))"
$preStatus = ""
try {
    $pre = Invoke-RestMethod -Method Get -Uri $preUri -Headers $headers -TimeoutSec 30
    $preStatus = [string](Get-Prop $pre "status")
}
catch {
    Write-Meta "(pre-submit status check failed: $(Get-ErrorDetail $_); continuing)"
}
if ($preStatus -match '(?i)queued|running' -and -not $Force) {
    throw "Kernel $username/$KernelSlug is already '$preStatus' on Kaggle. Submitting again would queue a second run behind it and may use GPU quota. Stop the existing run at https://www.kaggle.com/code/$username/$KernelSlug first, or re-run with -Force to submit anyway."
}
if ($preStatus -match '(?i)queued|running') { Write-Meta "[warning] Submitting with -Force while the previous run is '$preStatus'." }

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

Write-Host "Kernel submitted. Polling output every ${OutputPollSeconds}s and status every ${StatusPollSeconds}s..."
$deadline = (Get-Date).AddHours($TimeoutHours)
$encodedUser = [uri]::EscapeDataString($username)
$encodedSlug = [uri]::EscapeDataString($KernelSlug)
$statusUri = "https://www.kaggle.com/api/v1/kernels/status?userName=$encodedUser&kernelSlug=$encodedSlug"
$outputUri = "https://www.kaggle.com/api/v1/kernels/output?userName=$encodedUser&kernelSlug=$encodedSlug"

# ---------------------------------------------------------------------------
# Output streaming
# ---------------------------------------------------------------------------
# Kaggle returns the run log as a JSON array of entries: { stream_name, time, data }.
# Print only the entries we have not printed yet. printedEntries is the number already shown.
$script:printedEntries = 0
$script:printedChars = 0
$script:outputErrors = 0
$script:everGotOutput = $false
$script:lastStatusText = ""
$script:runningSince = $null
$script:statusErrors = 0
$script:lastStatusAt = [datetime]::MinValue
$script:lastHeartbeatAt = Get-Date
$script:lastBeatAt = Get-Date
$maxStatusErrors = 8

function Update-KernelStatus {
    # Queries the kernel status. A transient failure is retried on the next call instead of
    # aborting the stream; only repeated consecutive failures are fatal.
    $script:lastStatusAt = Get-Date
    try {
        $status = Invoke-RestMethod -Method Get -Uri $statusUri -Headers $headers -TimeoutSec 30
        $script:statusErrors = 0
        $newText = [string](Get-Prop $status "status")
        if ([string]::IsNullOrWhiteSpace($newText)) {
            $newText = $status | ConvertTo-Json -Depth 10 -Compress
        }
        if ($newText -ne $script:lastStatusText) {
            Write-Meta "[status] $newText"
            $script:lastHeartbeatAt = Get-Date
        }
        $script:lastStatusText = $newText
        if ($null -eq $script:runningSince -and $newText -match '(?i)RUNNING') { $script:runningSince = Get-Date }
    }
    catch {
        $script:statusErrors++
        $detail = Get-ErrorDetail $_
        if ($script:statusErrors -ge $maxStatusErrors) {
            throw "Could not query Kaggle kernel status ($($script:statusErrors) consecutive failures): $detail"
        }
        Write-Meta "(status query failed, attempt $($script:statusErrors) of ${maxStatusErrors}: $detail)"
    }
}

function Write-NewKernelOutput {
    # Prints log text that has not been shown yet. Returns $true if anything new was printed.
    try {
        $out = Invoke-KaggleJson -Uri $outputUri
        $script:outputErrors = 0
    }
    catch {
        $script:outputErrors++
        if ($script:outputErrors -eq 1 -or ($script:outputErrors % 10) -eq 0) {
            Write-Meta "(could not fetch kernel output: $($_.Exception.Message); consecutive failures: $($script:outputErrors))"
        }
        return $false
    }
    $log = Get-Prop $out "log"
    if ($null -eq $log) { return $false }

    $entries = $null
    $isEntryList = $false
    if ($log -is [string]) {
        if ($log.TrimStart().StartsWith("[")) {
            try { $entries = ConvertFrom-JsonLarge $log; $isEntryList = $true } catch { $isEntryList = $false }
        }
    }
    else {
        $entries = $log
        $isEntryList = $true
    }

    $printedAny = $false
    if ($isEntryList) {
        if ($null -eq $entries) { return $false }
        $list = @($entries)
        for ($i = $script:printedEntries; $i -lt $list.Count; $i++) {
            $data = [string](Get-Prop $list[$i] "data")
            if ([string]::IsNullOrEmpty($data)) { continue }
            # Entries are raw stream chunks: write them as they are instead of forcing a newline.
            Write-Host $data -NoNewline
            $script:midLine = -not $data.EndsWith("`n")
            $printedAny = $true
        }
        $script:printedEntries = $list.Count
    }
    else {
        # Fallback: the log is plain text, so print only the characters we have not shown yet.
        $text = [string]$log
        if ($text.Length -gt $script:printedChars) {
            $chunk = $text.Substring($script:printedChars)
            Write-Host $chunk -NoNewline
            $script:midLine = -not $chunk.EndsWith("`n")
            $script:printedChars = $text.Length
            $printedAny = $true
        }
    }

    # Probe: does Kaggle serve the log while the kernel is still running? The main loop refreshes
    # the status right before every fetch until the first output arrives, so this verdict is current.
    if ($printedAny -and -not $script:everGotOutput) {
        $script:everGotOutput = $true
        if ($script:lastStatusText -match '(?i)COMPLETE|ERROR|FAILED|CANCEL') {
            Write-Meta "[probe] The log only became readable after the run ended (status: $($script:lastStatusText)). Kaggle's output endpoint does not seem to serve logs during a run, so polling faster cannot help. Have the notebook push its log lines somewhere you can read instead."
        }
        else {
            Write-Meta "[probe] First log lines arrived before the run finished (status: $($script:lastStatusText)): live streaming works."
        }
    }
    return $printedAny
}

$maxIdleInterval = [Math]::Max($OutputPollSeconds, 10)   # backoff ceiling while no new output arrives
$finalStatus = $null
$startedAt = Get-Date
$lastOutputAt = $startedAt
$warnedNoLog = $false
$interval = [double]$OutputPollSeconds

Start-Sleep -Seconds 2   # give Kaggle a moment to register the new run

while ($true) {
    # Status: slow cadence, but refreshed before every output fetch until the first output arrives
    # (so the [probe] verdict is accurate).
    if (-not $script:everGotOutput -or ((Get-Date) - $script:lastStatusAt).TotalSeconds -ge $StatusPollSeconds) {
        Update-KernelStatus
    }

    # Output: fast cadence. Back off while idle, snap back as soon as something new arrives.
    $t0 = Get-Date
    $gotNew = Write-NewKernelOutput
    $now = Get-Date
    $fetchSeconds = ($now - $t0).TotalSeconds
    if ($gotNew) {
        $interval = [double]$OutputPollSeconds
        $lastOutputAt = $now
        $script:lastHeartbeatAt = $now
    }
    else {
        $interval = [Math]::Min([Math]::Max($interval * 1.5, $OutputPollSeconds), $maxIdleInterval)
    }

    if ($script:lastStatusText -match '(?i)COMPLETE') { $finalStatus = "complete"; break }
    if ($script:lastStatusText -match '(?i)ERROR|FAILED|CANCEL') { $finalStatus = "error"; break }

    if (-not $script:everGotOutput -and -not $warnedNoLog -and $null -ne $script:runningSince -and ($now - $script:runningSince).TotalSeconds -gt 120) {
        $warnedNoLog = $true
        Write-Meta "[probe] The kernel has been RUNNING for over 2 minutes but the output endpoint has returned no log yet. If this lasts until the run ends, Kaggle only serves logs after completion and polling faster cannot help."
    }
    if (($now - $script:lastBeatAt).TotalSeconds -ge 60) {
        $script:lastBeatAt = $now
        $elapsed = ('{0:hh\:mm\:ss}' -f ($now - $startedAt))
        $idle = [int]($now - $lastOutputAt).TotalSeconds
        Write-Meta "[status] $($script:lastStatusText) | elapsed $elapsed | no new output for ${idle}s"
    }
    if ($now -gt $deadline) { throw "Timed out after $TimeoutHours hours. Check https://www.kaggle.com/code/$username/$KernelSlug" }

    # Never poll faster than twice the time a fetch takes, so a growing log cannot pile up requests.
    Start-Sleep -Milliseconds ([int]([Math]::Max($interval, 2 * $fetchSeconds) * 1000))
}

# The last log lines can arrive after the status changes, so keep fetching until two quiet rounds.
$quiet = 0
for ($i = 0; $i -lt 5 -and $quiet -lt 2; $i++) {
    if (Write-NewKernelOutput) { $quiet = 0 } else { $quiet++ }
    Start-Sleep -Seconds 2
}
if ($script:midLine) { Write-Host ""; $script:midLine = $false }

if ($finalStatus -eq "error") {
    throw "Kaggle notebook execution failed (status: $($script:lastStatusText)). Full log above; also see https://www.kaggle.com/code/$username/$KernelSlug"
}

Write-Host "Kaggle notebook completed: https://www.kaggle.com/code/$username/$KernelSlug"
