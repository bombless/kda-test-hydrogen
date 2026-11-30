<#
.SYNOPSIS
  Standalone Kaggle test of the KDA pipeline on the ~100MB corpus (data/pretrain_tokens.pt,
  48.8M int16 tokens), using the official Kaggle CLI. Independent of kagglerun.ps1.

  Auth: uses KAGGLE_API_TOKEN from the environment if set, otherwise the key in kaggle.json.
  Stop behaviour: this script never cancels a run on Kaggle. Delete/stop the kernel on the web
  page if you need to. It refuses to submit while the same kernel is queued or running (-Force overrides).
#>
[CmdletBinding()]
param(
    [string]$Owner = "ganxiyork",
    [string]$Slug = "kda-100m-test",
    [string]$Title = "KDA 100M Test",
    [string]$CorpusSize = "48m",
    [int]$NProc = 2,
    [int]$ChunkSize = 64,
    [int]$BatchSize = 1024,
    [int]$PollSeconds = 30,
    [int]$MaxHours = 6,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$Ref = "$Owner/$Slug"
$OutDir = Join-Path $ProjectRoot "kaggle_out_100m"

function Write-Step([string]$Msg) {
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Msg)
}

# 1. Auth
if ([string]::IsNullOrWhiteSpace($env:KAGGLE_API_TOKEN)) {
    $cfg = Get-Content -Raw -LiteralPath (Join-Path $ProjectRoot "kaggle.json") | ConvertFrom-Json
    $env:KAGGLE_API_TOKEN = [string]$cfg.key
    Write-Step "auth: KAGGLE_API_TOKEN loaded from kaggle.json"
}
else {
    Write-Step "auth: using KAGGLE_API_TOKEN from environment"
}
if (-not (Get-Command kaggle -ErrorAction SilentlyContinue)) { throw "kaggle CLI not found on PATH" }

function Get-KernelState {
    $out = (& kaggle kernels status $Ref 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { return @{ State = "unknown"; Raw = $out } }
    $m = [regex]::Match($out, '(?i)(queued|running|complete|error|failed|cancel\w*)')
    $state = if ($m.Success) { $m.Groups[1].Value.ToLower() } else { "unknown" }
    return @{ State = $state; Raw = $out }
}

# 2. Refuse to double-submit
$cur = Get-KernelState
Write-Step ("current kernel state on Kaggle: {0}" -f $cur.State)
if (($cur.State -eq "queued" -or $cur.State -eq "running") -and -not $Force) {
    throw "$Ref is already '$($cur.State)'. Stop or delete it on Kaggle first, or re-run with -Force."
}

# 3. Package src/ and torchrun.sh, embedded as base64 inside the kernel script
$work = Join-Path $env:TEMP ("kda100m_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null
$zipPath = Join-Path $work "project.zip"
Compress-Archive -Path (Join-Path $ProjectRoot "src"), (Join-Path $ProjectRoot "torchrun.sh") -DestinationPath $zipPath
$payload = [Convert]::ToBase64String([IO.File]::ReadAllBytes($zipPath))
Write-Step ("packaged project: {0:N0} KB (base64)" -f ($payload.Length / 1KB))

$runEnv = '{{"CORPUS_SIZE": "{0}", "NPROC": "{1}", "CHUNK_SIZE": "{2}", "PRETRAIN_BATCH_SIZE": "{3}"}}' -f $CorpusSize, $NProc, $ChunkSize, $BatchSize

$template = @'
import base64, datetime, io, os, subprocess, sys, zipfile

PAYLOAD = "__PAYLOAD__"
RUN_ENV = __RUN_ENV__
WORK = "/kaggle/working"
CORPUS_DIR = "/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data"

def log(msg):
    print("[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg), flush=True)

log("unpacking project")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(WORK)

if not os.path.isdir(CORPUS_DIR):
    log("corpus dir missing: " + CORPUS_DIR)
    sys.exit(2)
log("corpus dir contents: " + ", ".join(sorted(os.listdir(CORPUS_DIR))))
log("run env: " + ", ".join("%s=%s" % kv for kv in sorted(RUN_ENV.items())))

env = dict(os.environ)
env.update(RUN_ENV)
env["PYTHONUNBUFFERED"] = "1"

proc = subprocess.Popen(["bash", "torchrun.sh"], cwd=WORK, env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
log("torchrun.sh exit code %d" % rc)
sys.exit(rc)
'@

$kernel = $template.Replace("__PAYLOAD__", $payload).Replace("__RUN_ENV__", $runEnv)
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText((Join-Path $work "kernel.py"), $kernel, $utf8)

$meta = @"
{
  "id": "$Ref",
  "title": "$Title",
  "code_file": "kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "true",
  "dataset_sources": ["$Owner/corpus"],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
"@
[IO.File]::WriteAllText((Join-Path $work "kernel-metadata.json"), $meta, $utf8)
Write-Step ("kernel package ready: {0} | {1}" -f $work, $runEnv)

# 4. Push
Write-Step "pushing kernel to Kaggle"
$pushOut = (& kaggle kernels push -p $work 2>&1 | Out-String).Trim()
Write-Host $pushOut
if ($LASTEXITCODE -ne 0 -or $pushOut -match '(?i)error') { throw "kaggle kernels push failed" }

# 5. Poll status with timestamps and elapsed time
$start = Get-Date
$final = $null
while ($true) {
    Start-Sleep -Seconds $PollSeconds
    $s = Get-KernelState
    $el = (Get-Date) - $start
    Write-Step ("status: {0} | elapsed {1:hh\:mm\:ss}" -f $s.State, $el)
    if ($s.State -match '^(complete|error|failed|cancel)') { $final = $s.State; break }
    if ($el.TotalHours -ge $MaxHours) { throw "timed out after $MaxHours hours" }
}

# 6. Fetch output and print the log
Write-Step "fetching output to $OutDir"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
& kaggle kernels output $Ref -p $OutDir 2>&1 | Out-Host
$logFile = Get-ChildItem -LiteralPath $OutDir -Filter *.log -File -ErrorAction SilentlyContinue | Select-Object -First 1
if ($logFile) {
    $raw = Get-Content -Raw -LiteralPath $logFile.FullName
    try {
        $entries = $raw | ConvertFrom-Json
        foreach ($e in @($entries)) { Write-Host ([string]$e.data) -NoNewline }
    }
    catch {
        Write-Host $raw
    }
}
else {
    $names = (Get-ChildItem -LiteralPath $OutDir | ForEach-Object { $_.Name }) -join ", "
    Write-Step ("no .log file in output folder; files: " + $names)
}

if ($final -ne "complete") { throw "kernel ended with state: $final" }
Write-Step "kernel completed"
