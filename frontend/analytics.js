const el = id => document.getElementById(id);
const categories = ["True", "Satire/Parody", "Misleading Content", "Imposter Content", "False Connection", "Manipulated Content"];
function row(label, count, max, share) {
  const item = document.createElement("div");
  item.className = "stat-row";
  const name = document.createElement("span");
  name.textContent = label;
  const bar = document.createElement("progress");
  bar.max = max || 1;
  bar.value = count;
  bar.setAttribute("aria-label", label);
  const value = document.createElement("strong");
  value.textContent = share ? count + " (" + (100*count/max).toFixed(1) + "%)" : count;
  item.append(name, bar, value);
  return item;
}
let revision = 0;
async function refresh() {
  const requestId = ++revision;
  const period = el("period");
  period.disabled = true;
  el("dashboard").hidden = true;
  el("dashStatus").textContent = "Loading saved predictions...";
  try {
    const response = await fetch(window.FND.api + "/analytics?days=" + period.value,
      {headers:{Authorization:"Bearer " + window.FND.token()}, cache:"no-store"});
    if (requestId !== revision) return;
    if (response.status === 401) return window.FND.logout();
    if (!response.ok) throw Error();
    const data = await response.json();
    if (requestId !== revision) return;
    if (!data.total) {
      el("dashStatus").textContent = "No saved predictions for this period.";
      return;
    }
    el("total").textContent = data.total;
    el("average").textContent = (data.average*100).toFixed(1)+"%";
    el("activeDays").textContent = Object.keys(data.daily).length;
    el("distribution").replaceChildren(...categories.map((c,i)=>row(c,data.counts[i],data.total,true)));
    const dates = Array.from({length:7}, (_,i)=>new Date(Date.now()-(6-i)*86400000).toISOString().slice(0,10));
    const values = dates.map(d=>data.daily[d] || 0);
    el("activity").replaceChildren(...dates.map((d,i)=>row(d,values[i],Math.max(...values),false)));
    el("dashboard").hidden = false;
    el("dashStatus").textContent = "";
  } catch {
    if (requestId !== revision) return;
    el("dashStatus").textContent = "Unable to load analytics. Refresh the page to retry.";
  } finally {
    if (requestId === revision) period.disabled = false;
  }
}
window.FND.onHistoryChange(refresh);
el("period").addEventListener("change",refresh);
refresh();
