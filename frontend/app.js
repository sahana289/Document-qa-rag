"use strict";

const IS_FILE = window.location.protocol === "file:";
const API_BASE = IS_FILE ? "http://127.0.0.1:8502" : "";

const el = (id) => document.getElementById(id);
const fileNotice = el("file-notice");

const dropzone = el("dropzone");
const pdfInput = el("pdf-input");
const uploadFeedback = el("upload-feedback");
const documentList = el("document-list");
const statusBadge = el("status-badge");
const clearBtn = el("clear-btn");
const apiKeyInput = el("api-key");
const modelInput = el("model");
const topKInput = el("top-k");
const topKValue = el("top-k-value");
const minScoreInput = el("min-score");
const minScoreValue = el("min-score-value");
const askForm = el("ask-form");
const questionInput = el("question");
const askBtn = el("ask-btn");
const errorBanner = el("error-banner");
const answerSection = el("answer-section");
const answerCard = el("answer-card");
const sourcesSection = el("sources-section");
const sourcesCount = el("sources-count");
const sourcesList = el("sources-list");
const welcome = el("welcome");

function setFeedback(message, kind = "") {
  uploadFeedback.textContent = message;
  uploadFeedback.className = "feedback" + (kind ? " " + kind : "");
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = !message;
}

function renderStatus(status) {
  const docs = Object.entries(status.documents || {});
  statusBadge.textContent = `${status.chunk_count} chunk${status.chunk_count === 1 ? "" : "s"} indexed`;

  documentList.replaceChildren();
  if (!docs.length) {
    const empty = document.createElement("li");
    empty.className = "empty-hint";
    empty.textContent = "No documents uploaded yet.";
    documentList.append(empty);
    return;
  }
  for (const [name, count] of docs) {
    const row = document.createElement("li");
    const nameSpan = document.createElement("span");
    nameSpan.textContent = name;
    const countSpan = document.createElement("span");
    countSpan.className = "chunk-tag";
    countSpan.textContent = `${count} chunks`;
    row.append(nameSpan, countSpan);
    documentList.append(row);
  }
}

async function uploadFiles(files) {
  const pdfs = Array.from(files).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
  if (!pdfs.length) {
    setFeedback("Please select PDF files only.", "err");
    return;
  }
  askBtn.disabled = true;
  for (const file of pdfs) {
    setFeedback(`Indexing ${file.name}...`);
    try {
      const response = await fetch(
        API_BASE + "/api/upload?filename=" + encodeURIComponent(file.name),
        {
          method: "POST",
          headers: { "Content-Type": "application/pdf" },
          body: file,
        }
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Upload failed.");
      setFeedback(
        data.warning || `Indexed ${file.name}: ${data.chunks} chunks.`,
        data.warning ? "warn" : "ok"
      );
      renderStatus(data);
    } catch (err) {
      if (IS_FILE && err instanceof TypeError) fileNotice.hidden = false;
      setFeedback(`Failed to index ${file.name}: ${err.message}`, "err");
    }
  }
  askBtn.disabled = false;
  pdfInput.value = "";
}

function renderAnswer(data) {
  showError("");
  welcome.hidden = true;
  answerSection.hidden = false;

  answerCard.textContent = data.answer;
  answerCard.className = "answer-card" + (data.not_found ? " not-found" : "");

  sourcesList.replaceChildren();
  const sources = data.sources || [];
  sourcesSection.hidden = sources.length === 0;
  sourcesCount.textContent = `${sources.length} passage${sources.length === 1 ? "" : "s"}`;

  sources.forEach((hit, index) => {
    const card = document.createElement("article");
    card.className = "source-card";

    const header = document.createElement("div");
    header.className = "source-header";

    const num = document.createElement("span");
    num.className = "source-index";
    num.textContent = `[${index + 1}]`;

    const name = document.createElement("span");
    name.className = "source-name";
    name.textContent = hit.source;

    const page = document.createElement("span");
    page.className = "badge";
    page.textContent = `Page ${hit.page}`;

    const score = document.createElement("span");
    score.className = "badge score";
    score.textContent = `similarity ${Number(hit.score).toFixed(3)}`;

    header.append(num, name, page, score);

    const body = document.createElement("p");
    body.className = "source-text";
    body.textContent = hit.text;

    card.append(header, body);
    sourcesList.append(card);
  });
}

async function askQuestion(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    showError("Please enter a question.");
    questionInput.focus();
    return;
  }
  if (statusBadge.textContent.startsWith("0 ")) {
    showError("Please upload at least one PDF document first.");
    return;
  }
  showError("");
  askBtn.disabled = true;
  askBtn.textContent = "Generating...";
  try {
    const response = await fetch(API_BASE + "/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        api_key: apiKeyInput.value.trim(),
        model: modelInput.value.trim(),
        top_k: Number(topKInput.value),
        min_score: Number(minScoreInput.value),
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed.");
    renderAnswer(data);
  } catch (err) {
    if (IS_FILE && err instanceof TypeError) fileNotice.hidden = false;
    showError(err.message);
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = "Generate Answer";
  }
}

pdfInput.addEventListener("change", () => uploadFiles(pdfInput.files));

["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("drag-over");
  })
);
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag-over");
  })
);
dropzone.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));

topKInput.addEventListener("input", () => (topKValue.textContent = topKInput.value));
minScoreInput.addEventListener(
  "input",
  () => (minScoreValue.textContent = Number(minScoreInput.value).toFixed(2))
);

questionInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    askForm.requestSubmit();
  }
});
askForm.addEventListener("submit", askQuestion);

clearBtn.addEventListener("click", async () => {
  if (!confirm("Remove all indexed documents?")) return;
  try {
    const response = await fetch(API_BASE + "/api/clear", { method: "POST" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not clear documents.");
    renderStatus(data);
    setFeedback("All documents cleared.", "ok");
    answerSection.hidden = true;
    sourcesSection.hidden = true;
    welcome.hidden = false;
    showError("");
  } catch (err) {
    showError(err.message);
  }
});

function connectionFailed(err) {
  if (IS_FILE) {
    fileNotice.hidden = false;
  }
  setFeedback("Could not connect to the local server.", "err");
  return err;
}

fetch(API_BASE + "/api/status")
  .then((r) => {
    if (!r.ok) throw new Error("Server error.");
    fileNotice.hidden = true;
    return r.json();
  })
  .then(renderStatus)
  .catch(connectionFailed);
