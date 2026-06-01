const form = document.querySelector("#estimator-controls");
const chart = document.querySelector("#chart");
const results = document.querySelector("#results");
const runButton = document.querySelector("#run-button");
const status = document.querySelector("#status");
let runCount = 0;
const benchmarkForm = document.querySelector("#benchmark-controls");
const benchmarkButton = document.querySelector("#benchmark-button");
const benchmarkResults = document.querySelector("#benchmark-results");
const benchmarkStatus = document.querySelector("#benchmark-status");
let benchmarkCount = 0;

function formatBytes(bytes) {
  const units = ["B", "KiB", "MiB", "GiB"];
  let value = bytes;
  let unit = units[0];
  for (const candidate of units) {
    unit = candidate;
    if (value < 1024 || candidate === units.at(-1)) break;
    value /= 1024;
  }
  return `${value.toFixed(value >= 10 ? 1 : 2)} ${unit}`;
}

function render(result) {
  document.querySelector("#total").textContent = formatBytes(result.total_bytes);
  document.querySelector("#per-token").textContent = formatBytes(result.bytes_per_token);
  document.querySelector("#formula").textContent = result.formula;
  document.querySelector("#summary").textContent = result.summary;
  chart.replaceChildren();
  const max = result.total_bytes;
  for (const point of result.points) {
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.title = `${point.tokens} tokens: ${formatBytes(point.bytes)}`;
    bar.style.height = `${Math.max(1, (point.bytes / max) * 100)}%`;
    chart.appendChild(bar);
  }
}

async function simulate(event) {
  event?.preventDefault();
  runButton.disabled = true;
  runButton.textContent = "Estimating...";
  status.className = "status";
  status.textContent = "Calculating production-size KV-cache memory...";
  const data = Object.fromEntries(new FormData(form));
  for (const [key, value] of Object.entries(data)) {
    if (key !== "precision") data[key] = Number(value);
  }
  try {
    const response = await fetch("/api/labs/kv-cache/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (!response.ok) throw new Error(`Simulation failed with status ${response.status}`);
    render(await response.json());
    runCount += 1;
    status.textContent = `Estimate complete · run ${runCount} · change a control and run again to compare.`;
    results.classList.remove("updated");
    void results.offsetWidth;
    results.classList.add("updated");
  } catch (error) {
    status.className = "status error";
    status.textContent = `Could not estimate cache size: ${error.message}`;
  } finally {
    runButton.disabled = false;
    runButton.textContent = "Estimate cache size";
  }
}

async function showSystem() {
  const data = await fetch("/api/system").then((response) => response.json());
  const memory = data.memory_bytes ? ` · ${formatBytes(data.memory_bytes)} memory` : "";
  document.querySelector("#system").textContent = `${data.machine} · ${data.processor}${memory}`;
}

async function benchmark(event) {
  event.preventDefault();
  benchmarkButton.disabled = true;
  benchmarkButton.textContent = "Running real attention...";
  benchmarkStatus.className = "status";
  benchmarkStatus.textContent = "Comparing cached and uncached decode paths...";
  const data = Object.fromEntries(new FormData(benchmarkForm));
  data.max_new_tokens = Number(data.max_new_tokens);
  try {
    const response = await fetch("/api/labs/kv-cache/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (!response.ok) throw new Error(`Benchmark failed with status ${response.status}`);
    const result = await response.json();
    document.querySelector("#cached-ms").textContent = `${result.cached_ms.toFixed(2)} ms`;
    document.querySelector("#uncached-ms").textContent = `${result.uncached_ms.toFixed(2)} ms`;
    document.querySelector("#work-saved").textContent =
      `${(result.attention_work_reduction * 100).toFixed(1)}%`;
    document.querySelector("#generated-text").textContent = result.generated_text;
    document.querySelector("#benchmark-summary").textContent =
      `${result.cache_tokens} cached tokens occupy ${formatBytes(result.cache_bytes)}. ` +
      `Both paths emitted identical tokens: ${result.outputs_match}. ` +
      `Cached decode evaluated ${result.cached_attention_scores.toLocaleString()} attention scores; ` +
      `uncached decode evaluated ${result.uncached_attention_scores.toLocaleString()}.`;
    benchmarkCount += 1;
    benchmarkStatus.textContent = `Real inference complete · comparison ${benchmarkCount}.`;
    benchmarkResults.classList.remove("updated");
    void benchmarkResults.offsetWidth;
    benchmarkResults.classList.add("updated");
  } catch (error) {
    benchmarkStatus.className = "status error";
    benchmarkStatus.textContent = `Could not run benchmark: ${error.message}`;
  } finally {
    benchmarkButton.disabled = false;
    benchmarkButton.textContent = "Compare real inference";
  }
}

form.addEventListener("submit", simulate);
benchmarkForm.addEventListener("submit", benchmark);
showSystem();
simulate();
