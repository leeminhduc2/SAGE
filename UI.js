// Front-end for running ppi_accuracy.py through the local backend (server.py).
// - Lets you choose unlabeled & labeled TSVs, enter model/data configs, and POST to /run-ppi.
// - Parses stdout to surface PPI estimate + CI.

(function () {
  const palette = {
    bg: "#f5f0e8",
    paperOverlay: "rgba(255,255,255,0.6)",
    card: "#fdfaf5",
    accent: "#c44d34",
    accentSoft: "rgba(196, 77, 52, 0.12)",
    text: "#2d2016",
    muted: "#6c5a4a",
    border: "#d5c7b8",
    danger: "#b02b2b",
  };

  const MODEL_PATH_CR = "leeminhduc2/deberta-v3-large-finetuned-context_relevance_judge";
  const MODEL_PATH_AR = "leeminhduc2/deberta-v3-large-finetuned-answer_relevance_judge";
  const CONTEXT_LABEL = "Context_Relevance_Label";
  const ANSWER_LABEL = "Answer_Relevance_Label";

  const style = document.createElement("style");
  style.textContent = `
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700&display=swap');
    #rag-ui { font-family: "gg sans", "Inter", "Whitney", "Segoe UI", "Helvetica Neue", Arial, sans-serif; min-height: 100vh; padding: 32px;
      background: ${palette.bg};
      background-image:
        linear-gradient(90deg, rgba(0,0,0,0.02) 1px, transparent 1px),
        linear-gradient(180deg, rgba(0,0,0,0.02) 1px, transparent 1px),
        radial-gradient(circle at 20% 20%, rgba(0,0,0,0.06), transparent 30%),
        radial-gradient(circle at 80% 0%, rgba(196,77,52,0.08), transparent 28%),
        radial-gradient(circle at 10% 70%, rgba(0,0,0,0.04), transparent 25%);
      background-size: 12px 12px, 12px 12px, 100% 100%, 100% 100%, 100% 100%;
      color: ${palette.text}; box-sizing: border-box; }
    #rag-ui .panel { max-width: 1080px; margin: 0 auto; background: ${palette.card};
      border: 1px solid ${palette.border}; border-radius: 16px; padding: 28px; box-shadow: 0 16px 40px rgba(0,0,0,0.08);
      background-image: linear-gradient(135deg, ${palette.paperOverlay}, transparent 55%); }
    #rag-ui h1 { margin: 0 0 10px; font-size: 30px; letter-spacing: 0.3px; font-family: "gg sans", "Inter", "Whitney", "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
    #rag-ui .subtitle { margin: 0 0 18px; color: ${palette.muted}; font-size: 15px; }
    #rag-ui .controls { display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-start; margin-bottom: 12px; }
    #rag-ui .mode-toggle { display: inline-flex; background: ${palette.card}; border: 1px solid ${palette.border}; border-radius: 14px; padding: 4px; gap: 4px; }
    #rag-ui .pill { border: none; background: transparent; color: ${palette.muted}; padding: 8px 14px; border-radius: 12px; cursor: pointer;
      transition: all 160ms ease; font-weight: 600; letter-spacing: 0.2px; }
    #rag-ui .pill.active { color: ${palette.text}; background: ${palette.accentSoft}; box-shadow: inset 0 0 0 1px ${palette.accent}; }
    #rag-ui .file-chooser { display: inline-flex; align-items: center; gap: 10px; padding: 10px 14px; border: 1px dashed ${palette.border};
      border-radius: 10px; background: rgba(255,255,255,0.6); cursor: pointer; color: ${palette.muted}; }
    #rag-ui .inputs-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; width: 100%; }
    #rag-ui label.field { display: flex; flex-direction: column; gap: 4px; color: ${palette.muted}; font-size: 13px; }
    #rag-ui label.field input { padding: 8px 10px; border-radius: 8px; border: 1px solid ${palette.border}; background: rgba(255,255,255,0.9); color: ${palette.text}; }
    #rag-ui .toggles { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 6px; }
    #rag-ui .actions { display: inline-flex; gap: 10px; flex-wrap: wrap; margin-top: 8px; }
    #rag-ui button.action { border: none; border-radius: 10px; padding: 10px 14px; font-weight: 700; cursor: pointer; background: ${palette.accent};
      color: #fff; box-shadow: 0 10px 24px rgba(196,77,52,0.24); transition: transform 120ms ease, box-shadow 120ms ease; }
    #rag-ui button.action:disabled { opacity: 0.5; cursor: not-allowed; box-shadow: none; }
    #rag-ui button.action.secondary { background: transparent; color: ${palette.muted}; box-shadow: none; border: 1px solid ${palette.border}; }
    #rag-ui button.action:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 12px 30px rgba(196,77,52,0.3); }
    #rag-ui .summary { display: flex; flex-direction: column; gap: 16px; margin-top: 14px; }
    #rag-ui .result-section { display: flex; flex-direction: column; gap: 10px; }
    #rag-ui .result-section .section-title { font-weight: 700; font-size: 16px; color: ${palette.text}; letter-spacing: 0.2px; }
    #rag-ui .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
    #rag-ui .metric { background: rgba(255,255,255,0.85); border: 1px solid ${palette.border}; border-radius: 12px; padding: 12px;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.8); }
    #rag-ui .metric .label { color: ${palette.muted}; font-size: 12px; letter-spacing: 0.3px; text-transform: uppercase; }
    #rag-ui .metric .value { font-size: 22px; font-weight: 800; color: ${palette.text}; margin-top: 4px; font-family: "gg sans", "Inter", "Whitney", "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
    #rag-ui .log { margin-top: 14px; border-radius: 12px; border: 1px solid ${palette.border}; background: rgba(255,255,255,0.92); padding: 14px;
      color: ${palette.text}; font-family: "SFMono-Regular","Menlo",monospace; white-space: pre-wrap; max-height: 260px; overflow: auto;
      box-shadow: inset 0 0 0 1px rgba(0,0,0,0.02); }
    #rag-ui .status { margin-top: 8px; color: ${palette.muted}; font-size: 14px; }
    #rag-ui .hint { margin-top: 8px; font-size: 12px; color: ${palette.muted}; }
    #rag-ui .badge { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border-radius: 999px; background: ${palette.accentSoft};
      color: ${palette.text}; border: 1px solid ${palette.border}; font-weight: 700; letter-spacing: 0.3px; font-size: 13px; }
    #rag-ui .badge.warn { background: rgba(176,43,43,0.12); border-color: rgba(176,43,43,0.3); color: ${palette.danger}; margin-top: 8px; display: inline-flex; }
    #rag-ui .file-note { margin-top: 8px; font-size: 13px; color: ${palette.muted}; }
  `;
  document.head.appendChild(style);

  const container = document.createElement("div");
  container.id = "rag-ui";
  const panel = document.createElement("div");
  panel.className = "panel";
  container.appendChild(panel);

  const title = document.createElement("h1");
  title.textContent = "SAGE – Statistically-Adjusted Generation Evaluation Console";
  panel.appendChild(title);

  const subtitle = document.createElement("p");
  subtitle.className = "subtitle";
  subtitle.textContent =
    "Upload labeled & unlabeled TSVs, set sample caps, and the console will score both Context and Answer relevance.";
  panel.appendChild(subtitle);

  const controls = document.createElement("div");
  controls.className = "controls";
  panel.appendChild(controls);

  const state = {
    rawText: "",
    parsedContext: null,
    parsedAnswer: null,
    unlabeledFile: null,
    labeledFile: null,
    maxLabeledSamples: "",
    maxUnlabeledEvalSamples: "",
    fileName: "",
  };

  // Simplified form: only required numeric params and files; both modes run automatically.

  const inputsWrapper = document.createElement("div");
  inputsWrapper.className = "inputs-grid";
  controls.appendChild(inputsWrapper);

  function makeField(labelText, placeholder, type, onChange, minWidth = "200px") {
    const wrap = document.createElement("label");
    wrap.className = "field";
    wrap.style.minWidth = minWidth;
    wrap.textContent = labelText;
    const input = document.createElement("input");
    input.type = type;
    input.placeholder = placeholder;
    input.addEventListener("input", (e) => onChange(e.target.value));
    wrap.appendChild(input);
    return { wrap, input };
  }

  const maxLabeledInput = makeField(
    "Max labeled samples",
    "e.g., 100",
    "number",
    (val) => {
      state.maxLabeledSamples = val.trim();
      syncButtons();
    }
  );
  inputsWrapper.appendChild(maxLabeledInput.wrap);

  const maxUnlabeledInput = makeField(
    "Max unlabeled eval samples",
    "e.g., 200",
    "number",
    (val) => {
      state.maxUnlabeledEvalSamples = val.trim();
      syncButtons();
    }
  );
  inputsWrapper.appendChild(maxUnlabeledInput.wrap);

  // Toggle row removed: labeled/unlabeled flags always true; answer mode handled automatically.

  const fileRow = document.createElement("div");
  fileRow.className = "controls";
  const fileLabelU = document.createElement("label");
  fileLabelU.className = "file-chooser";
  fileLabelU.textContent = "Choose the evaluation file";
  const fileInputU = document.createElement("input");
  fileInputU.type = "file";
  fileInputU.accept = ".tsv";
  fileInputU.style.display = "none";
  fileLabelU.appendChild(fileInputU);
  fileRow.appendChild(fileLabelU);

  const fileLabelL = document.createElement("label");
  fileLabelL.className = "file-chooser";
  fileLabelL.textContent = "Choose the human annotation file";
  const fileInputL = document.createElement("input");
  fileInputL.type = "file";
  fileInputL.accept = ".tsv";
  fileInputL.style.display = "none";
  fileLabelL.appendChild(fileInputL);
  fileRow.appendChild(fileLabelL);
  panel.appendChild(fileRow);

  const fileNote = document.createElement("div");
  fileNote.className = "file-note";
  fileNote.textContent =
    "Evaluation file and human annotation file must have the same label distribution for accurate PPI calculation";
  panel.appendChild(fileNote);

  const fileStatus = document.createElement("div");
  fileStatus.className = "status";
  const fileStatusU = document.createElement("div");
  const fileStatusL = document.createElement("div");
  fileStatus.appendChild(fileStatusU);
  fileStatus.appendChild(fileStatusL);
  panel.appendChild(fileStatus);

  const actions = document.createElement("div");
  actions.className = "actions";
  const parseButton = document.createElement("button");
  parseButton.className = "action";
  parseButton.type = "button";
  parseButton.textContent = "Run PPI";
  parseButton.disabled = true;
  actions.appendChild(parseButton);
  const clearButton = document.createElement("button");
  clearButton.className = "action secondary";
  clearButton.type = "button";
  clearButton.textContent = "Clear";
  actions.appendChild(clearButton);
  panel.appendChild(actions);

  const status = document.createElement("div");
  status.className = "status";
  panel.appendChild(status);

  const summary = document.createElement("div");
  summary.className = "summary";
  panel.appendChild(summary);

  const logBox = document.createElement("div");
  logBox.className = "log";
  logBox.textContent = "No run yet.";
  panel.appendChild(logBox);

  const hint = document.createElement("div");
  hint.className = "hint";
  hint.textContent = "Backend: start with `python server.py` then open index.html via http://localhost:5000 if proxied, or a static server hitting same origin.";
  panel.appendChild(hint);

  function parsePpiOutput(text) {
    const number = (pattern, idx = 1) => {
      const m = text.match(pattern);
      if (!m || m.length <= idx) return null;
      const val = parseFloat(m[idx]);
      return Number.isFinite(val) ? val : null;
    };
    return {
      positiveRate: number(/PPI positive rate estimate:\s*([+-]?[\d.]+)/i),
      ciLow: number(/95% CI:\s*\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]/i, 1),
      ciHigh: number(/95% CI:\s*\[\s*[+-]?[\d.]+\s*,\s*([+-]?[\d.]+)\s*\]/i, 1),
      nU: number(/\(n_U\s*=\s*(\d+)\s*,\s*n_L\s*=\s*(\d+)\s*\)/i, 1),
      nL: number(/\(n_U\s*=\s*\d+\s*,\s*n_L\s*=\s*(\d+)\s*\)/i, 1),
      gtPosRate: number(/Ground Truth Positive Rate.*:\s*([+-]?[\d.]+)/i),
      modelPosRate: number(/Model Predicted Positive Rate.*:\s*([+-]?[\d.]+)/i),
      accuracy: number(/Accuracy.*:\s*([+-]?[\d.]+)/i),
    };
  }

  function formatVal(val, opts = {}) {
    if (val === null || val === undefined || Number.isNaN(val)) return "--";
    if (opts.percent) return (val * 100).toFixed(opts.digits ?? 2) + "%";
    return val.toFixed(opts.digits ?? 4);
  }

  function render() {
    status.innerHTML = "";
    const fileMsg = document.createElement("span");
    fileMsg.textContent = state.unlabeledFile ? `Unlabeled: ${state.unlabeledFile.name}` : "No unlabeled file";
    status.appendChild(fileMsg);

    summary.innerHTML = "";

    function addSection(titleText, parsed) {
      const section = document.createElement("div");
      section.className = "result-section";

      const sectionTitle = document.createElement("div");
      sectionTitle.className = "section-title";
      sectionTitle.textContent = titleText;
      section.appendChild(sectionTitle);

      const items = [
        { label: "PPI Positive Rate", value: formatVal(parsed?.positiveRate) },
        {
          label: "95% CI",
          value:
            parsed?.ciLow != null && parsed?.ciHigh != null
              ? `[${formatVal(parsed.ciLow)}, ${formatVal(parsed.ciHigh)}]`
              : "--",
        },
        { label: "Ground Truth pos rate", value: formatVal(parsed?.gtPosRate) },
        { label: "Model pos rate", value: formatVal(parsed?.modelPosRate) },
        { label: "Accuracy", value: formatVal(parsed?.accuracy, { percent: true }) },
      ];

      const grid = document.createElement("div");
      grid.className = "metric-grid";
      items.forEach((item) => {
        const card = document.createElement("div");
        card.className = "metric";
        const label = document.createElement("div");
        label.className = "label";
        label.textContent = item.label;
        const value = document.createElement("div");
        value.className = "value";
        value.textContent = item.value;
        card.appendChild(label);
        card.appendChild(value);
        grid.appendChild(card);
      });

      section.appendChild(grid);
      summary.appendChild(section);
    }

    addSection("Context Relevance", state.parsedContext);
    addSection("Answer Relevance", state.parsedAnswer);

    logBox.textContent = state.rawText ? state.rawText.slice(0, 5000) : "No run yet.";

    fileStatusU.textContent = state.unlabeledFile
      ? `Unlabeled file: ${state.unlabeledFile.name}`
      : "Unlabeled file: (none)";
    fileStatusL.textContent = state.labeledFile
      ? `Labeled file: ${state.labeledFile.name}`
      : "Labeled file: (none)";

    const existingWarn = panel.querySelector(".badge.warn");
    if (existingWarn) existingWarn.remove();
  }

  function syncButtons() {
    const hasFiles = !!state.unlabeledFile && !!state.labeledFile;
    parseButton.disabled = !hasFiles;
  }

  function handleFile(file, kind) {
    if (!file) return;
    if (!/\.tsv$/i.test(file.name)) {
      logBox.textContent = "Only .tsv files are accepted.";
      return;
    }
    if (kind === "unlabeled") state.unlabeledFile = file;
    else state.labeledFile = file;
    syncButtons();
    render();
  }

  fileInputU.addEventListener("change", (e) => handleFile(e.target.files?.[0], "unlabeled"));
  fileInputL.addEventListener("change", (e) => handleFile(e.target.files?.[0], "labeled"));

  parseButton.addEventListener("click", () => runBackend());

  clearButton.addEventListener("click", () => {
    state.rawText = "";
    state.parsedContext = null;
    state.parsedAnswer = null;
    state.fileName = "";
    state.unlabeledFile = null;
    state.labeledFile = null;
    state.maxLabeledSamples = "";
    state.maxUnlabeledEvalSamples = "";
    maxLabeledInput.input.value = "";
    maxUnlabeledInput.input.value = "";
    fileInputU.value = "";
    fileInputL.value = "";
    render();
    syncButtons();
  });

  // No mode toggles; both modes run automatically.

  async function runBackend() {
    logBox.textContent = "Running both Context and Answer relevance...";
    state.rawText = "";
    state.parsedContext = null;
    state.parsedAnswer = null;
    render();

    try {
      await runDualModes();
    } catch (err) {
      state.rawText = `Request failed: ${err}`;
      state.parsedContext = null;
      state.parsedAnswer = null;
      render();
    }
  }

  document.body.appendChild(container);
  render();

  function parseSseBlock(block) {
    const lines = block.split("\n");
    let event = "message";
    const dataLines = [];
    lines.forEach((l) => {
      if (l.startsWith("event:")) event = l.slice(6).trim();
      if (l.startsWith("data:")) dataLines.push(l.slice(5).trim());
    });
    return { event, data: dataLines.join("\n") };
  }

  function appendLog(message) {
    if (!message) return;
    state.rawText = state.rawText ? `${state.rawText}\n${message}` : message;
    logBox.textContent = state.rawText.slice(0, 5000);
  }

  async function streamBackendLogs(fd, label) {
    const res = await fetch("/run-ppi-stream", { method: "POST", body: fd });
    let runBuffer = "";
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      appendLog(`[${label}] Error: ${data.error || res.statusText || "unknown error"}`);
      render();
      return null;
    }
    if (!res.body) {
      return await runFallback(cloneFormData(fd), label);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const processBuffer = () => {
      let idx;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        const chunk = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const evt = parseSseBlock(chunk);
        if (evt.event === "log") {
          appendLog(`[${label}] ${evt.data}`);
          runBuffer += `${evt.data}\n`;
          render();
        } else if (evt.event === "done") {
          try {
            const meta = JSON.parse(evt.data || "{}");
            appendLog(`\n[${label}] process finished (returncode=${meta.returncode})`);
          } catch (_) {
            appendLog(`\n[${label}] process finished`);
          }
          const parsed = parsePpiOutput(runBuffer);
          if (label === "Context") state.parsedContext = parsed;
          else state.parsedAnswer = parsed;
          render();
          return parsed;
        } else if (evt.event === "error") {
          appendLog(`[${label}] ${evt.data || "Unknown error"}`);
          render();
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      processBuffer();
    }
  }

  async function runFallback(fd, label) {
    const res = await fetch("/run-ppi", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      state.rawText = `[${label}] Error: ${data.error || "unknown error"}\n${data.stderr || ""}`;
      if (label === "Context") state.parsedContext = null;
      else state.parsedAnswer = null;
      render();
      return null;
    }
    const stdout = data.stdout || "";
    const stderr = data.stderr || "";
    appendLog(`[${label}] ${stdout}${stderr ? `\n[stderr]\n${stderr}` : ""}`);
    const parsed = parsePpiOutput(stdout);
    if (label === "Context") state.parsedContext = parsed;
    else state.parsedAnswer = parsed;
    state.fileName = state.unlabeledFile?.name || "";
    render();
    return parsed;
  }

  function cloneFormData(fd) {
    const copy = new FormData();
    fd.forEach((value, key) => {
      copy.append(key, value);
    });
    return copy;
  }

  function buildFormData(mode) {
    const fd = new FormData();
    fd.append("unlabeled_file", state.unlabeledFile);
    fd.append("labeled_file", state.labeledFile);
    if (state.maxLabeledSamples) fd.append("max_labeled_samples", state.maxLabeledSamples);
    if (state.maxUnlabeledEvalSamples) fd.append("max_unlabeled_eval_samples", state.maxUnlabeledEvalSamples);
    fd.append("sep", "\t");
    fd.append("answer_column", "Answer");
    fd.append("labeled_has_label", "true");
    fd.append("unlabeled_has_label", "true");
    if (mode === "Context") {
      fd.append("labeled_label_column", CONTEXT_LABEL);
      fd.append("unlabeled_label_column", CONTEXT_LABEL);
      fd.append("use_answer", "false");
    } else {
      fd.append("labeled_label_column", ANSWER_LABEL);
      fd.append("unlabeled_label_column", ANSWER_LABEL);
      fd.append("use_answer", "true");
      fd.append("model_path", MODEL_PATH_AR);
    }
    return fd;
  }

  async function runDualModes() {
    appendLog("[Context] starting...");
    const parsedC = await streamBackendLogs(buildFormData("Context"), "Context");

    appendLog("[Answer] starting...");
    const parsedA = await streamBackendLogs(buildFormData("Answer"), "Answer");
    state.fileName = state.unlabeledFile?.name || "";
    state.parsedContext = state.parsedContext || parsedC;
    state.parsedAnswer = state.parsedAnswer || parsedA;
    render();
  }
})();
