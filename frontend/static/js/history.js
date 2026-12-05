/* Filter and page through SQLite events. Never render database strings as HTML. */
let page = 1;
let request = 0;
let timer;
const size = 15;
async function refresh() {
  const current = ++request;
  const params = new URLSearchParams({page, size, search:byId("search").value, sort:byId("sort").value});
  if (byId("filter").value) params.set("digit", byId("filter").value);
  try {
    const data = await api("/api/history?"+params);
    if (request !== current) return;
    const pages = Math.max(1, Math.ceil(data.total / size));
    if (page > pages) { page = pages; return refresh(); }
    byId("records").replaceChildren();
    for (const entry of data.items) {
      const row = byId("records").insertRow();
      for (const val of [entry.id, entry.predicted_digit, (entry.confidence*100).toFixed(2)+"%", entry.input_source,
                          entry.inference_time_ms.toFixed(2)+" ms", new Date(entry.created_at).toLocaleString()]) {
        row.insertCell().textContent = val;
      }
      const btn = document.createElement("button");
      btn.textContent = "Delete";
      btn.setAttribute("aria-label", "Delete prediction "+entry.id);
      btn.onclick = () => remove("/api/history/"+entry.id);
      row.insertCell().append(btn);
    }
    byId("usage").replaceChildren();
    metric(byId("usage"), "Saved predictions", data.summary.count);
    metric(byId("usage"), "Average confidence", data.summary.average_confidence === null ? "—" : (data.summary.average_confidence*100).toFixed(2)+"%");
    const counts = data.summary.digit_counts;
    metric(byId("usage"), "Most frequent digit", data.summary.count ? counts.indexOf(Math.max(...counts)) : "—");
    byId("historyStatus").textContent = data.total ? data.total+" results · Page "+page+" of "+pages : "No matching predictions.";
    byId("prev").disabled = page <= 1;
    byId("next").disabled = page >= pages;
    byId("deleteAll").disabled = !data.summary.count;
  } catch (err) { byId("historyStatus").textContent = err.message; }
}
async function remove(url) {
  try { await api(url,{method:"DELETE"}); await refresh(); }
  catch (err) { byId("historyStatus").textContent = err.message; }
}
byId("deleteAll").onclick = () => { if (confirm("Permanently delete every prediction in local history?")) remove("/api/history?confirm=true"); };
byId("next").onclick = () => { page++; refresh(); };
byId("prev").onclick = () => { page--; refresh(); };
byId("filter").onchange = byId("sort").onchange = () => { page=1; refresh(); };
byId("search").oninput = () => { page=1; clearTimeout(timer); timer=setTimeout(refresh,150); };
refresh();
