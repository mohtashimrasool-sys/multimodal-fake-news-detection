const HISTORY_API = window.FND.api;
const historyState = document.getElementById("historyState");
const historyList = document.getElementById("historyList");
const historyImageUrls = new Set();
const clearHistory = document.getElementById("clearHistory");
const historyToken = window.FND.token();
window.FND.onHistoryChange(() => location.reload());
clearHistory.addEventListener("click", () => deleteHistory());

function setBusy(busy) {
  more.disabled = busy;
  document.querySelectorAll(".history-delete").forEach(button => button.disabled = busy);
}

async function deleteHistory(id, card) {
  if (more.disabled) return;
  const message = card
    ? "Permanently delete this prediction, its text and uploaded image?"
    : "Permanently delete all your predictions and uploaded images, including older entries? This cannot be undone.";
  if (!window.confirm(message)) return;
  if (!historyToken || window.FND.token() !== historyToken) return location.reload();
  setBusy(true);
  try {
    const response = await fetch(HISTORY_API + (card ? "/history/" + id : "/history"), {
      method: "DELETE", headers: { Authorization: "Bearer " + historyToken }
    });
    if (response.status === 401) return window.FND.logout();
    if (response.status === 404) return location.reload();
    if (!response.ok) throw new Error();
    const data = await response.json();
    window.FND.historyChanged();
    for (const element of card ? [card] : Array.from(historyList.children)) {
      const url = element.querySelector("img").src;
      if (historyImageUrls.delete(url)) URL.revokeObjectURL(url);
      element.remove();
    }
    if (!card) cursor = null;
    if (!historyList.childElementCount) {
      clearHistory.hidden = historyList.hidden = more.hidden = true;
      if (cursor !== null) await loadHistory();
      else setHistoryMessage("You have no saved predictions.");
    } else {
      historyState.hidden = true;
    }
    if (data.image_cleanup_failures) {
      setHistoryMessage("History updated. Some image files could not be removed from storage.", true);
    }
  } catch {
    setHistoryMessage("Could not confirm deletion. Refresh your history and try again.", true);
  } finally {
    setBusy(false);
  }
}

function setHistoryMessage(message, isError = false) {
  historyState.textContent = message;
  historyState.classList.toggle("error", isError);
  historyState.hidden = false;
}

function makeProbabilityList(probabilities) {
  const details = document.createElement("details");
  details.className = "history-probabilities";
  const summary = document.createElement("summary");
  summary.textContent = "View all class probabilities";
  details.appendChild(summary);

  const list = document.createElement("ul");
  Object.entries(probabilities || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .forEach(([name, value]) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = name;
      const percent = document.createElement("strong");
      percent.textContent = (Number(value) * 100).toFixed(2) + "%";
      item.append(label, percent);
      list.appendChild(item);
    });
  details.appendChild(list);
  return details;
}

function makeHistoryCard(entry) {
  const card = document.createElement("article");
  card.className = "card history-card";

  const imageFrame = document.createElement("div");
  imageFrame.className = "history-image-frame";
  const image = document.createElement("img");
  image.className = "history-image";
  image.alt = "Image uploaded with this prediction";
  image.loading = "lazy";
  image.hidden = true;
  const imageFallback = document.createElement("span");
  imageFallback.className = "history-image-fallback";
  imageFallback.textContent = "Image unavailable";
  imageFrame.append(image, imageFallback);

  const content = document.createElement("div");
  content.className = "history-content";
  const top = document.createElement("div");
  top.className = "history-card-top";
  const result = document.createElement("h2");
  result.className = "history-class";
  result.textContent = entry.class_name || "Unknown category";
  const confidence = document.createElement("span");
  confidence.className = "history-confidence";
  confidence.textContent = (Number(entry.confidence) * 100).toFixed(2) + "% confidence";
  top.append(result, confidence);

  const date = document.createElement("time");
  date.className = "history-date";
  date.textContent = entry.date ? new Date(entry.date.replace(" ", "T") + "Z").toLocaleString() : "Date unavailable";
  const textDetails = document.createElement("details");
  textDetails.className = "history-text";
  const textSummary = document.createElement("summary");
  textSummary.textContent = entry.text_truncated ? "Submitted text (truncated during analysis)" : "Submitted text";
  const textBody = document.createElement("p");
  textBody.textContent = entry.text || "No text saved.";
  textDetails.append(textSummary, textBody);
  if (entry.ignored_prefix) {
    const note = document.createElement("small");
    note.textContent = `Opening label skipped during analysis: “${entry.ignored_prefix}”`;
    textDetails.append(note);
  }

  const variant = document.createElement("small");
  variant.textContent = ["clip_ensemble", "phase2"].includes(entry.variant) ? "CLIP cross-attention" : entry.variant === "expanded" ? "Expanded model" : entry.variant === "pilot" ? "Fine-tuned pilot" : entry.variant === "original" ? "Original model" : "Earlier record";
  content.append(top, date, variant, textDetails, makeProbabilityList(entry.class_probabilities));
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "history-delete";
  remove.textContent = "Delete prediction";
  remove.setAttribute("aria-label", "Delete prediction from " + date.textContent);
  remove.addEventListener("click", () => deleteHistory(entry.news_id, card));
  content.append(remove);
  card.append(imageFrame, content);
  return { card, image, imageFallback, newsId: entry.news_id };
}

async function loadHistoryImage(item, token) {
  try {
    const response = await fetch(`${HISTORY_API}/history/${encodeURIComponent(item.newsId)}/image`, {
      headers: { Authorization: "Bearer " + token },
    });
    if (!response.ok) return;
    const blob = await response.blob();
    if (!item.card.isConnected) return;
    const objectUrl = URL.createObjectURL(blob);
    historyImageUrls.add(objectUrl);
    item.image.src = objectUrl;
    item.image.hidden = false;
    item.imageFallback.hidden = true;
  } catch (_) {
    // Keep the fallback label when an old upload is missing or unavailable.
  }
}

const more = document.getElementById("loadMore");
let cursor = null;
more.addEventListener("click", loadHistory);
async function loadHistory() {
  const token = window.FND && window.FND.token();
  if (!token) return window.FND.logout();
  if (token !== historyToken) return location.reload();
  setBusy(true);
  const query = new URLSearchParams({ limit: "10" });
  if (cursor !== null) query.set("before", cursor);

  try {
    const response = await fetch(`${HISTORY_API}/history?${query}`, {
      headers: { Authorization: "Bearer " + token },
    });
    if (response.status === 401) {
      window.FND.logout();
      return;
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Unable to load history (${response.status}).`);

    const entries = Array.isArray(data.items) ? data.items : [];
    historyState.classList.remove("error");
    if (entries.length === 0) {
      cursor = null;
      more.hidden = true;
      if (historyList.childElementCount) return;
      setHistoryMessage("You don’t have any saved predictions yet. Analyze a news item and it will appear here.");
      return;
    }

    const cards = entries.map(makeHistoryCard);
    cursor = data.next_before ?? null;
    more.hidden = cursor === null;
    historyList.append(...cards.map((item) => item.card));
    clearHistory.hidden = false;
    historyList.hidden = false;
    historyState.hidden = true;
    cards.forEach(item => loadHistoryImage(item, token));
  } catch (error) {
    setHistoryMessage(error.message || "Something went wrong while loading your history.", true);
  } finally {
    setBusy(false);
  }
}

window.addEventListener("beforeunload", () => historyImageUrls.forEach(URL.revokeObjectURL));
document.addEventListener("DOMContentLoaded", loadHistory);
