const API_URL = window.FND.api + "/predict";

const CLASS_NAMES = {
  0: "True",
  1: "Satire/Parody",
  2: "Misleading Content",
  3: "Imposter Content",
  4: "False Connection",
  5: "Manipulated Content",
};

// Accent colors per predicted class: [main, soft background]
const CLASS_THEME = {
  0: ["#3caa6e", "#e7f6ed"], // True - green
  1: ["#a56be0", "#f1eafb"], // Satire/Parody - purple
  2: ["#e8923a", "#fff3e0"], // Misleading - orange
  3: ["#e0703f", "#fdece5"], // Imposter - red/orange
  4: ["#5b8def", "#eaf0ff"], // False Connection - blue
  5: ["#e0584a", "#fdeded"], // Manipulated - red
};

const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/webp"];

// Elements
const newsText = document.getElementById("newsText");
const charCount = document.getElementById("charCount");
const dropzone = document.getElementById("dropzone");
const imageInput = document.getElementById("imageInput");
const chooseBtn = document.getElementById("chooseBtn");
const preview = document.getElementById("preview");
const previewImg = document.getElementById("previewImg");
const fileName = document.getElementById("fileName");
const removeBtn = document.getElementById("removeBtn");
const errorBox = document.getElementById("errorBox");
const analyzeBtn = document.getElementById("analyzeBtn");
const analyzeLabel = document.getElementById("analyzeLabel");
const resultSection = document.getElementById("result");
const predictionValue = document.getElementById("predictionValue");
const predictionNote = document.getElementById("predictionNote");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceMeter = document.getElementById("confidenceMeter");
const probList = document.getElementById("probList");

let selectedFile = null;
let isLoading = false;

/* ---------- Helpers ---------- */
function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function setLoading(state) {
  isLoading = state;
  newsText.readOnly = state;
  removeBtn.disabled = state;
  imageInput.disabled = state;
  chooseBtn.disabled = state;
  analyzeBtn.disabled = state;
  analyzeBtn.classList.toggle("loading", state);
  analyzeLabel.textContent = state ? "Analyzing..." : "Analyze News";
}

function formatPercent(value) {
  return (value * 100).toFixed(2) + "%";
}

/* ---------- Text counter ---------- */
newsText.addEventListener("input", () => {
  resultSection.hidden = true;
  clearError();
  const n = newsText.value.length;
  charCount.textContent = n.toLocaleString() + " / 2,000 characters";
});

/* ---------- Image handling ---------- */
function handleFile(file) {
  if (!file || isLoading) return;
  resultSection.hidden = true;
  if (file.size === 0 || file.size > 10 * 1024 * 1024) {
    removeImage();
    return showError("Choose a nonempty image up to 10 MB.");
  }
  if (!ALLOWED_TYPES.includes(file.type) || !/\.(jpe?g|png|webp)$/i.test(file.name)) {
    removeImage();
    showError("Please select a valid PNG, JPG, JPEG, or WebP image.");
    return;
  }
  clearError();
  selectedFile = file;

  if (previewImg.src.startsWith("blob:")) URL.revokeObjectURL(previewImg.src);
  previewImg.src = URL.createObjectURL(file);
  fileName.textContent = file.name;
  fileName.title = file.name;

  dropzone.hidden = true;
  preview.hidden = false;
}

function removeImage() {
  if (isLoading) return;
  resultSection.hidden = true;
  clearError();
  selectedFile = null;
  imageInput.value = "";
  if (previewImg.src.startsWith("blob:")) URL.revokeObjectURL(previewImg.src);
  previewImg.removeAttribute("src");
  preview.hidden = true;
  dropzone.hidden = false;
}

function openPicker() {
  if (isLoading) return;
  try {
    if (typeof imageInput.showPicker === "function") {
      imageInput.showPicker();
      return;
    }
  } catch (_) {
    /* fall back to click() */
  }
  imageInput.click();
}

chooseBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  openPicker();
});
dropzone.addEventListener("click", openPicker);
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    openPicker();
  }
});
imageInput.addEventListener("change", () => handleFile(imageInput.files[0]));
removeBtn.addEventListener("click", removeImage);

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag");
  })
);
dropzone.addEventListener("drop", (e) => {
  handleFile(e.dataTransfer.files[0]);
});

/* ---------- Analyze ---------- */
analyzeBtn.addEventListener("click", async () => {
  if (isLoading) return;
  clearError();

  const text = newsText.value.trim();
  if (!text) {
    showError("Please enter the news text.");
    return;
  }
  if (!selectedFile) {
    showError("Please upload a related image.");
    return;
  }
  if (!ALLOWED_TYPES.includes(selectedFile.type)) {
    showError("Please select a valid PNG, JPG, JPEG, or WebP image.");
    return;
  }

  const formData = new FormData();
  formData.append("text", text);
  formData.append("explain_result", "true");
  formData.append("image", selectedFile);

  setLoading(true);
  resultSection.hidden = true;

  try {
    let response;
    try {
      const token = window.FND && window.FND.token();
      response = await fetch(API_URL, {
        method: "POST",
        headers: token ? { Authorization: "Bearer " + token } : {},
        body: formData,
      });
    } catch (networkErr) {
      throw new Error("Unable to connect to the detection server. Please make sure the backend is running.");
    }

    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      /* non-JSON response */
    }

    if (response.status === 401) {
      if (window.FND) window.FND.logout(); // session expired or missing: back to login
      throw new Error("Your session has expired. Please log in again.");
    }

    if (!response.ok) {
      let detail = data && (data.detail || data.error || data.message);
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
      if (detail && typeof detail === "object") detail = JSON.stringify(detail);
      throw new Error(detail || "The server returned an error (" + response.status + ").");
    }

    // The backend returns the result directly; also accept { prediction: {...} }.
    const pred = data && (data.prediction || data);
    if (!pred || pred.predicted_class === undefined) {
      const msg = data && (data.detail || data.error || data.message);
      throw new Error(msg ? String(msg) : "The server returned an unexpected response.");
    }

    if (pred.history_saved) window.FND.historyChanged();
    renderResult(pred, text);
  } catch (err) {
    showError(err.message || "Something went wrong while analyzing the news.");
  } finally {
    setLoading(false);
  }
});

/* ---------- Render result ---------- */
document.getElementById("printReport").addEventListener("click", () => window.print());

function renderResult(pred, submittedText) {
  sourceLink.value = "";
  resetReviews(submittedText);
  document.getElementById("reportText").textContent = submittedText;
  document.getElementById("reportImage").src = previewImg.src;
  document.getElementById("reportDate").textContent =
    "Analyzed " + new Date().toLocaleString() + " · Fakeddit";
  const classId = Number(pred.predicted_class);
  const [accent, soft] = CLASS_THEME[classId] || CLASS_THEME[4];
  const name = pred.class_name || CLASS_NAMES[classId] || "Unknown";
  const confidence = Number(pred.confidence) || 0;

  resultSection.style.setProperty("--accent", accent);
  resultSection.style.setProperty("--accent-soft", soft);

  const notice = document.getElementById("resultNotice");
  const warnings = [];
  if (pred.low_confidence) warnings.push(
    `Low confidence (${formatPercent(confidence)}). The model scored below ${formatPercent(pred.warning_threshold)}. Check the original source, date and image before relying on this prediction.`
  );
  if (pred.ignored_prefix) warnings.push(`The model skipped the opening label “${pred.ignored_prefix}” when scoring and explaining this headline.`);
  if (classId === 0) warnings.push("“True” is a model prediction. Check the original source and whether the photo belongs to this story.");
  if (pred.text_truncated) warnings.push("At least one text encoder truncated your input. Try a shorter caption.");
  if (pred.history_saved === false) warnings.push("This prediction could not be saved to History.");
  notice.textContent = warnings.join(" ");
  notice.hidden = !warnings.length;
  predictionValue.textContent = name;
  predictionNote.textContent = ["clip_ensemble", "phase2"].includes(pred.variant) ? "CLIP cross-attention · Verify the source" : pred.variant === "expanded" ? "Expanded model - verify the source" : pred.variant === "pilot" ? "Fine-tuned pilot · Verify the source" : "Original model · Verify the source";
  confidenceValue.textContent = formatPercent(confidence);

  // Probabilities may be keyed by class number ("0") or class name ("True").
  const probs = pred.class_probabilities || {};
  const rows = Object.keys(CLASS_NAMES)
    .map((id) => ({
      id: Number(id),
      name: CLASS_NAMES[id],
      value: Number(probs[id] ?? probs[CLASS_NAMES[id]] ?? Object.values(probs)[id] ?? 0),
    }))
    .sort((a, b) => b.value - a.value);

  probList.innerHTML = "";
  const bars = [];
  rows.forEach((row, i) => {
    const el = document.createElement("div");
    el.className = "prob-row" + (row.id === classId ? " top" : "");

    const label = document.createElement("div");
    label.className = "prob-name";
    const dot = document.createElement("span");
    dot.className = "prob-dot";
    dot.style.background = (CLASS_THEME[row.id] || CLASS_THEME[4])[0];
    label.append(dot, document.createTextNode(row.name));

    const track = document.createElement("div");
    track.className = "prob-track";
    const bar = document.createElement("div");
    bar.className = "prob-bar";
    bar.style.background = (CLASS_THEME[row.id] || CLASS_THEME[4])[0];
    track.appendChild(bar);

    const pct = document.createElement("div");
    pct.className = "prob-pct";
    pct.textContent = formatPercent(row.value);

    el.append(label, track, pct);
    probList.appendChild(el);
    bars.push([bar, row.value]);
  });

  const explanation = pred.explanation;
  document.getElementById("xai").hidden = !explanation;
  if (explanation) {
    const words = document.getElementById("wordScores");
    words.replaceChildren();
    for (const token of explanation.tokens) {
      const chip = document.createElement("span");
      chip.className = token.delta_pp > 0 ? "supports" : token.delta_pp < 0 ? "opposes" : "";
      chip.textContent = token.word + " " + (token.delta_pp > 0 ? "+" : "") + token.delta_pp.toFixed(2);
      words.append(chip);
    }
    document.getElementById("focusMap").src = explanation.overlay;
    document.getElementById("focusCaption").textContent = explanation.has_heat
      ? "Orange highlights regions with stronger positive contributions to the predicted class on the center crop."
      : "No positive image regions were found for this prediction.";
  }
  resultSection.hidden = false;
  confidenceMeter.style.width = "0%";

  // Animate bars after layout
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      confidenceMeter.style.width = Math.max(confidence * 100, 1) + "%";
      bars.forEach(([bar, value]) => {
        bar.style.width = value * 100 + "%";
      });
    });
  });

  resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}
const reviewQuery = document.getElementById("reviewQuery");
const reviewButton = document.getElementById("reviewButton");
const reviewList = document.getElementById("reviewList");
const reviewStatus = document.getElementById("reviewStatus");
let reviewRun = 0;

function resetReviews(text) {
  reviewRun++;
  reviewQuery.value = text.slice(0, 180);
  reviewList.replaceChildren();
  reviewStatus.textContent = "No online check yet. The model score is unchanged by search.";
  reviewButton.disabled = false;
}

const reviewSource = document.getElementById("reviewSource");
const publisherNames = new Map([
  ["www.sochfactcheck.com", "Soch Fact Check"],
  ["images.nasa.gov", "NASA Images"],
  ["www.nasa.gov", "NASA"],
  ["science.nasa.gov", "NASA Science"],
  ["www.thebeaverton.com", "The Beaverton"],
  ["factly.in", "Factly"],
  ["www.factcheck.org", "FactCheck.org"],
  ["science.feedback.org", "Science Feedback"]
]);
reviewSource.addEventListener("change", () => resetReviews(reviewQuery.value));
reviewQuery.addEventListener("input", () => resetReviews(reviewQuery.value));
reviewQuery.addEventListener("keydown", event => {
  if (event.key === "Enter") {
    event.preventDefault();
    reviewButton.click();
  }
});

const sourceLink = document.getElementById("sourceLink");
const citationLinks = new WeakMap();

function normalizedLink(value) {
  try {
    const url = new URL(value);
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) return null;
    url.hash = "";
    return url.href;
  } catch { return null; }
}

function checkSourceLinks() {
  const raw = sourceLink.value.trim();
  const url = normalizedLink(raw);
  for (const article of reviewList.children) {
    const line = article.querySelector(".source-status");
    if (!citationLinks.has(article)) continue;
    line.textContent = !raw ? "" : !url ? "Enter a valid HTTP or HTTPS link."
      : citationLinks.get(article).includes(url)
        ? "This review links to the supplied URL. Read the context before trusting it."
        : "No exact match among the links extracted from this review.";
  }
}
sourceLink.addEventListener("input", checkSourceLinks);

function showReview(item) {
  const url = new URL(item.url);
  const publisher = publisherNames.get(url.hostname);
  if (!publisher || url.origin !== "https://" + item.publisher || url.username || url.password) return;
  const article = document.createElement("article");
  const link = document.createElement("a");
  link.href = url.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = item.title;
  const meta = document.createElement("small");
  meta.textContent = publisher + " · " + url.hostname + " · " + (item.kind || item.published);
  const claim = document.createElement("p");
  claim.textContent = item.kind ? "Indexed URL · Title inferred from the link. Open the original for context. Citations unavailable."
    : item.claim ? "Claim reviewed by " + publisher + " — " + item.claim
    : "Article summary — " + (item.summary || "Open the article for details.");
  article.append(meta, link, claim);
  if (item.rating) {
    const verdict = document.createElement("strong");
    verdict.textContent = publisher + "’s rating for that claim — " + item.rating;
    article.append(verdict);
  }
  const status = document.createElement("p");
  status.className = "source-status";
  article.append(status);
  if (!item.kind && item.publisher !== "images.nasa.gov") citationLinks.set(article, (item.citations || []).map(normalizedLink));
  reviewList.append(article);
  checkSourceLinks();
}

reviewButton.addEventListener("click", async () => {
  const query = reviewQuery.value.trim();
  const run = ++reviewRun;
  reviewList.replaceChildren();
  if (query.length < 3) {
    reviewStatus.textContent = "Enter at least two specific keywords.";
    return;
  }
  reviewButton.disabled = true;
  reviewStatus.textContent = "Searching published sources…";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch(window.FND.api + "/fact-check", {
      method: "POST", signal: controller.signal,
      headers: {"Content-Type": "application/json", Authorization: "Bearer " + window.FND.token()},
      body: JSON.stringify({query, source: reviewSource.value})
    });
    if (run !== reviewRun) return;
    if (response.status === 401) return window.FND.logout();
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (run !== reviewRun) return;
    if (data.status === "unavailable") throw new Error();
    for (const item of data.reviews) showReview(item);
    reviewStatus.textContent = reviewList.childElementCount
      ? "Compare the people, date, place and photo. A related source does not verify your claim."
      : data.status === "need_terms" ? "Enter at least two specific keywords."
      : "No matching source found. Try different keywords. The claim remains unverified.";
    if (data.keywords?.length) reviewStatus.textContent += (data.live ? " Live keywords — " : " Key terms — ") + data.keywords.join(", ") + ".";
    if (data.unavailable?.length) reviewStatus.textContent += " Unavailable publishers — " + data.unavailable.join(", ");
  } catch {
    if (run === reviewRun) {
      reviewList.replaceChildren();
      reviewStatus.textContent = "Online search unavailable. Local analysis still works. Try again later.";
    }
  } finally {
    clearTimeout(timer);
    if (run === reviewRun) reviewButton.disabled = false;
  }
});
