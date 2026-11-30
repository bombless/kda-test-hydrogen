<#
.SYNOPSIS
  Deploy and run the KDA pipeline inside an already-open Kaggle notebook, driven over the
  Chrome DevTools Protocol (CDP) on 127.0.0.1:<Port>. No Kaggle batch queue involved.

  Preconditions (checked first, script aborts with a message if not met):
    - the browser was started with a CDP port and the Kaggle notebook is open
    - the notebook has ganxiyork/corpus attached (Add data)
    - the notebook has an accelerator with a GPU (Settings > Accelerator)

  The script never saves, stops or deletes the notebook.
#>
[CmdletBinding()]
param(
    [int]$Port = 9222,
    [string]$CorpusSize = "48m",
    [int]$NProc = 2,
    [int]$ChunkSize = 64,
    [int]$BatchSize = 1024,
    [int]$PollSeconds = 15,
    [int]$MaxMinutes = 120
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$LogPath = Join-Path $ProjectRoot "cdp_deploy_run.log"
$DoneMarker = "__DONE__"
$script:cdpId = 0

function Step([string]$Msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Msg
    Write-Host $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
}

# ---------------------------------------------------------------------------
# CDP transport
# ---------------------------------------------------------------------------
function Receive-CdpText($ws) {
    $buf = New-Object byte[] 65536
    $ms = New-Object System.IO.MemoryStream
    do {
        $seg = [ArraySegment[byte]]::new($buf)
        $res = $ws.ReceiveAsync($seg, [Threading.CancellationToken]::None).GetAwaiter().GetResult()
        $ms.Write($buf, 0, $res.Count)
    } while (-not $res.EndOfMessage)
    return [Text.Encoding]::UTF8.GetString($ms.ToArray())
}

function Send-Cdp($ws, [string]$Method, $Params) {
    $script:cdpId++
    $id = $script:cdpId
    $json = @{ id = $id; method = $Method; params = $Params } | ConvertTo-Json -Depth 10 -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($json)
    $seg = [ArraySegment[byte]]::new($bytes)
    $ws.SendAsync($seg, [System.Net.WebSockets.WebSocketMessageType]::Text, $true, [Threading.CancellationToken]::None).GetAwaiter().GetResult()
    while ($true) {
        $msg = Receive-CdpText $ws | ConvertFrom-Json
        if ($msg.id -eq $id) { return $msg }   # skip CDP events without our id
    }
}

function Eval-Js($ws, [string]$Expression) {
    $r = Send-Cdp $ws "Runtime.evaluate" @{ expression = $Expression; returnByValue = $true; awaitPromise = $true }
    if ($r.result.exceptionDetails) {
        $d = $r.result.exceptionDetails
        throw ("JS error in page: " + $d.text + " " + $d.exception.description)
    }
    return $r.result.result.value
}

# ---------------------------------------------------------------------------
# Locate the JupyterLab iframe of the open notebook
# ---------------------------------------------------------------------------
Step "querying CDP target list on 127.0.0.1:$Port"
try {
    $targets = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json" -TimeoutSec 10
}
catch {
    throw "CDP endpoint 127.0.0.1:$Port is not reachable. Start the browser with a remote debugging port and open the notebook. Detail: $($_.Exception.Message)"
}
$nbTarget = $targets | Where-Object { $_.type -eq "iframe" -and $_.url -match "jupyter-proxy\.kaggle\.net" } | Select-Object -First 1
if (-not $nbTarget) { throw "No Kaggle JupyterLab frame found. Open a Kaggle notebook in the CDP browser first." }
Step ("notebook frame: " + $nbTarget.id)

$ws = [System.Net.WebSockets.ClientWebSocket]::new()
$ws.ConnectAsync([Uri]$nbTarget.webSocketDebuggerUrl, [Threading.CancellationToken]::None).GetAwaiter().GetResult()
Step "connected over CDP"

$findNb = "const app = window.jupyterapp; const nb = Array.from(app.shell.widgets('main')).find(w => w.content && w.content.widgets);"

# ---------------------------------------------------------------------------
# Cell helpers
# ---------------------------------------------------------------------------
function Set-CellAndRun($ws, [string]$Code) {
    $codeJs = $Code | ConvertTo-Json -Compress
    $js = "(async () => { $findNb nb.content.activeCellIndex = 0; const cell = nb.content.activeCell; cell.model.sharedModel.setSource($codeJs); app.commands.execute('notebook:run-cell'); return 'started'; })()"
    [void](Eval-Js $ws $js)
}

function Get-CellOutput($ws) {
    $js = "(() => { $findNb const cell = nb.content.activeCell; return JSON.stringify({ exec: cell.model.executionCount, text: cell.outputArea.node.innerText }); })()"
    return (Eval-Js $ws $js) | ConvertFrom-Json
}

function Wait-CellDone($ws, [bool]$Stream) {
    $start = Get-Date
    $printed = 0
    while ($true) {
        Start-Sleep -Seconds $PollSeconds
        $o = Get-CellOutput $ws
        $text = [string]$o.text
        if ($Stream -and $text.Length -gt $printed) {
            $chunk = $text.Substring($printed)
            Write-Host -NoNewline $chunk
            Add-Content -LiteralPath $LogPath -Value $chunk -NoNewline -Encoding UTF8
            $printed = $text.Length
        }
        if ($text.Contains($DoneMarker)) { return $text }
        if ($text.Contains("Traceback")) { return $text }
        if (((Get-Date) - $start).TotalMinutes -gt $MaxMinutes) { throw "timed out after $MaxMinutes minutes" }
    }
}

# ---------------------------------------------------------------------------
# 1. Preflight: corpus attached and GPU visible
# ---------------------------------------------------------------------------
$probe = @'
import glob, os
print("corpus_mounted:", os.path.isfile("/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data/__CORPUS_FILE__"))
print("nvidia_dev:", glob.glob("/dev/nvidia*"))
try:
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.device_count())
except Exception as e:
    print("torch_error:", e)
print("__DONE__")
'@

Step "preflight: checking corpus mount and GPU in the notebook kernel"
$corpusFile = if ($CorpusSize -eq "1gb") { "pretrain_tokens_1gb.pt" } else { "pretrain_tokens.pt" }
$probe = $probe.Replace("__CORPUS_FILE__", $corpusFile)
Set-CellAndRun $ws $probe
$pre = Wait-CellDone $ws $false
$corpusOk = $pre -match "corpus_mounted: True"
$gpuOk = $pre -match "cuda: True"
Step ("preflight result: corpus_mounted=$corpusOk gpu=$gpuOk")
if (-not $corpusOk) {
    throw "Corpus is not attached. In the notebook click 'Add data', attach ganxiyork/corpus, then run this script again."
}
if (-not $gpuOk) {
    throw "No GPU visible to the kernel. In the notebook open Settings > Accelerator, choose a GPU (T4), restart the session, then run this script again."
}

# ---------------------------------------------------------------------------
# 2. Package src/ and torchrun.sh, build the run cell
# ---------------------------------------------------------------------------
$work = Join-Path $env:TEMP ("cdp_deploy_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null
$zipPath = Join-Path $work "project.zip"
Compress-Archive -Path (Join-Path $ProjectRoot "src"), (Join-Path $ProjectRoot "torchrun.sh") -DestinationPath $zipPath
$payload = [Convert]::ToBase64String([IO.File]::ReadAllBytes($zipPath))

$runEnv = '{{"CORPUS_SIZE": "{0}", "NPROC": "{1}", "CHUNK_SIZE": "{2}", "PRETRAIN_BATCH_SIZE": "{3}"}}' -f $CorpusSize, $NProc, $ChunkSize, $BatchSize

$cellTemplate = @'
import base64, datetime, io, os, subprocess, zipfile

PAYLOAD = "__PAYLOAD__"
RUN_ENV = __RUN_ENV__
WORK = "/kaggle/working"
CORPUS_DIR = "/kaggle/input/datasets/ganxiyork/corpus/kda-test-h-corpus/data"

def log(msg):
    print("[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg), flush=True)

log("unpacking project")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(WORK)

if not os.path.isdir(CORPUS_DIR):
    raise RuntimeError("corpus dir missing: " + CORPUS_DIR)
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
print("__DONE__")
'@

$cell = $cellTemplate.Replace("__PAYLOAD__", $payload).Replace("__RUN_ENV__", $runEnv)
Step ("run cell built: {0:N0} KB | {1}" -f ($cell.Length / 1KB), $runEnv)

# ---------------------------------------------------------------------------
# 3. Deploy: put the cell in the notebook and run it, streaming output
# ---------------------------------------------------------------------------
Step "running the pipeline in the notebook kernel (output streams below)"
Set-CellAndRun $ws $cell
$final = Wait-CellDone $ws $true
Write-Host ""

if ($final -match "torchrun\.sh exit code (\d+)") {
    $rc = [int]$Matches[1]
    Step "torchrun.sh exit code $rc"
    if ($rc -ne 0) { throw "pipeline failed with exit code $rc" }
}
else {
    throw "pipeline did not finish cleanly (see output above)"
}

$ws.Dispose()
Step "done"
