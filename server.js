const http = require("http");
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const PORT = Number(process.env.PORT) || 3000;
const HOST = process.env.HOST || "0.0.0.0";
const METRICS_PATH = path.join(__dirname, "results", "metrics.json");
const ABLATION_FILES = [
  path.join(__dirname, "results", "metrics.json"),
  path.join(__dirname, "results", "metrics_2layer.json"),
  path.join(__dirname, "results", "metrics_d128.json"),
];

function runTrainingPipeline() {
  return new Promise((resolve, reject) => {
    console.log("[npm start] Running 1-Layer Kimi Linear (KDA) training & evaluation...\n");
    const py = spawn("python", ["-u", path.join(__dirname, "src", "train_eval.py")], {
      cwd: __dirname,
      stdio: "inherit",
    });

    py.on("error", (err) => reject(err));
    py.on("close", (code) => {
      if (code === 0) {
        resolve();
      } else {
        reject(new Error(`train_eval.py exited with code ${code}`));
      }
    });
  });
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtPct(val) {
  return val === null || val === undefined ? "N/A" : `${(val * 100).toFixed(2)}%`;
}

function renderDashboard(metrics, ablationList = []) {
  const { architecture: arch, dataset, overall, per_punctuation: perPunct } = metrics;

  const ablationHtml =
    ablationList.length > 1
      ? `
    <div class="panel">
      <h2>消融实验对比 (层数加深 vs 潜在空间维度翻倍)</h2>
      <table>
        <thead>
          <tr>
            <th>方案</th>
            <th class="num">层数</th>
            <th class="num">d_model</th>
            <th class="num">参数量</th>
            <th class="num">Accuracy</th>
            <th class="num">Precision</th>
            <th class="num">Recall</th>
            <th class="num">F1 Score</th>
            <th class="num">ROC-AUC</th>
            <th class="num">Test Loss</th>
          </tr>
        </thead>
        <tbody>
          ${ablationList
            .map(
              (m) => `
          <tr>
            <td><strong>${escapeHtml(m.architecture.name)}</strong></td>
            <td class="num">${m.architecture.layers}</td>
            <td class="num">${m.architecture.d_model}</td>
            <td class="num">${m.architecture.params.toLocaleString()}</td>
            <td class="num">${fmtPct(m.overall.accuracy)}</td>
            <td class="num">${fmtPct(m.overall.precision)}</td>
            <td class="num">${fmtPct(m.overall.recall)}</td>
            <td class="num"><strong>${fmtPct(m.overall.f1)}</strong></td>
            <td class="num">${m.overall.roc_auc.toFixed(4)}</td>
            <td class="num">${m.overall.test_loss.toFixed(4)}</td>
          </tr>`
            )
            .join("\n")}
        </tbody>
      </table>
    </div>`
      : "";

  const rowsHtml = perPunct
    .map((p) => {
      const recallPct = p.recall !== null ? (p.recall * 100).toFixed(1) : "0";
      const probPct = p.mean_prob !== null ? (p.mean_prob * 100).toFixed(1) : "0";
      const barColor =
        p.recall === null
          ? "#475569"
          : p.recall >= 0.7
            ? "#22c55e"
            : p.recall >= 0.45
              ? "#eab308"
              : "#ef4444";

      return `
      <tr>
        <td class="sym"><code>${escapeHtml(p.symbol)}</code></td>
        <td>${escapeHtml(p.name)}</td>
        <td class="num">${p.count.toLocaleString()}</td>
        <td class="num">${p.tp.toLocaleString()}</td>
        <td class="num">${p.fn.toLocaleString()}</td>
        <td class="num">
          <div class="bar-wrap">
            <div class="bar-fill" style="width:${recallPct}%;background:${barColor}"></div>
          </div>
          <span>${fmtPct(p.recall)}</span>
        </td>
        <td class="num">${fmtPct(p.mean_prob)}</td>
        <td class="num">${fmtPct(p.median_prob)}</td>
      </tr>`;
    })
    .join("\n");

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kimi Linear (1-Layer KDA) — TinyShakespeare Punctuation Performance</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 28px; line-height: 1.5; }
    .container { max-width: 1080px; margin: 0 auto; }
    h1 { font-size: 1.65rem; font-weight: 700; margin-bottom: 6px; }
    .subtitle { color: var(--muted); font-size: 0.95rem; margin-bottom: 24px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin-bottom: 24px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .card .label { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .card .value { font-size: 1.45rem; font-weight: 700; color: var(--accent); margin-top: 4px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin-bottom: 22px; }
    .panel h2 { font-size: 1.1rem; margin-bottom: 14px; }
    .meta { display: flex; flex-wrap: wrap; gap: 18px; font-size: 0.9rem; color: var(--muted); }
    .meta strong { color: var(--text); }
    table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; font-size: 0.82rem; text-transform: uppercase; }
    td.num, th.num { text-align: right; }
    td.sym code { background: #0f172a; border: 1px solid var(--border); padding: 3px 9px; border-radius: 6px; font-size: 1.05rem; color: #38bdf8; }
    .bar-wrap { display: inline-block; width: 90px; height: 8px; background: #0f172a; border-radius: 4px; overflow: hidden; vertical-align: middle; margin-right: 8px; }
    .bar-fill { height: 100%; border-radius: 4px; }
    .footer { color: var(--muted); font-size: 0.82rem; text-align: right; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Kimi Linear (1-Layer KDA) — 标点符号预测性能</h1>
    <p class="subtitle">TinyShakespeare 下一个词元是否为标点符号的二分类评估 (Vocab = ${arch.vocab_size}, Latent Dim = ${arch.d_model})</p>

    <div class="grid">
      <div class="card"><div class="label">Accuracy</div><div class="value">${fmtPct(overall.accuracy)}</div></div>
      <div class="card"><div class="label">Precision</div><div class="value">${fmtPct(overall.precision)}</div></div>
      <div class="card"><div class="label">Recall</div><div class="value">${fmtPct(overall.recall)}</div></div>
      <div class="card"><div class="label">F1 Score</div><div class="value">${fmtPct(overall.f1)}</div></div>
      <div class="card"><div class="label">ROC-AUC</div><div class="value">${overall.roc_auc.toFixed(4)}</div></div>
      <div class="card"><div class="label">Test BCE Loss</div><div class="value">${overall.test_loss.toFixed(4)}</div></div>
    </div>

    <div class="panel">
      <h2>模型与数据集配置</h2>
      <div class="meta">
        <span>架构: <strong>${escapeHtml(arch.name)}</strong></span>
        <span>词表大小: <strong>${arch.vocab_size}</strong></span>
        <span>潜在空间维度 (d_model): <strong>${arch.d_model}</strong></span>
        <span>注意力头: <strong>${arch.num_heads} × ${arch.head_dim}</strong></span>
        <span>参数量: <strong>${arch.params.toLocaleString()}</strong></span>
        <span>测试集样本: <strong>${dataset.test_samples.toLocaleString()}</strong></span>
        <span>标点占比: <strong>${fmtPct(dataset.test_punct_rate)}</strong></span>
      </div>
    </div>

    ${ablationHtml}
    <div class="panel">
      <h2>各个标点符号的预测性能</h2>
      <table>
        <thead>
          <tr>
            <th>符号</th>
            <th>名称</th>
            <th class="num">测试集数量</th>
            <th class="num">命中 (TP)</th>
            <th class="num">漏报 (FN)</th>
            <th class="num">召回率 / 预测准确率</th>
            <th class="num">平均预测概率</th>
            <th class="num">中位预测概率</th>
          </tr>
        </thead>
        <tbody>
          ${rowsHtml}
        </tbody>
      </table>
    </div>
    <div class="footer">JSON API: <a href="/api/metrics" style="color:#38bdf8">/api/metrics</a> | Train Time: ${overall.train_time_sec}s</div>
  </div>
</body>
</html>`;
}

async function start() {
  await runTrainingPipeline();
  const metrics = JSON.parse(fs.readFileSync(METRICS_PATH, "utf-8"));
  const ablationList = ABLATION_FILES.filter((f) => fs.existsSync(f)).map((f) =>
    JSON.parse(fs.readFileSync(f, "utf-8"))
  );

  const server = http.createServer((req, res) => {
    if (req.url === "/api/metrics") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ baseline: metrics, ablation: ablationList }, null, 2));
      return;
    }

    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(renderDashboard(metrics, ablationList));
  });

  server.listen(PORT, HOST, () => {
    console.log(`[TCP Server] Listening on ${HOST}:${PORT}`);
    console.log(`[Dashboard]  Open http://localhost:${PORT} (JSON at http://localhost:${PORT}/api/metrics)`);
  });
}

start().catch((err) => {
  console.error("[Error]", err);
  process.exit(1);
});
