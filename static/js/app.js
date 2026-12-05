/* Shared API, theme and live readiness. */
const byId = id => document.getElementById(id);
async function api(path, options) {
  if (window.digitVisionPages) return window.digitVisionPages(path, options);
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The request could not be completed.");
  return data;
}
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  byId("theme").setAttribute("aria-pressed", String(dark));
}
setTheme((localStorage.getItem("digitvision-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark");
byId("theme").onclick = () => {
  setTheme(document.documentElement.dataset.theme !== "dark");
  localStorage.setItem("digitvision-theme", document.documentElement.dataset.theme);
};
api("/api/health").then(data => {
  byId("health").textContent = data.status;
  byId("health").classList.toggle("ready", data.model_ready);
}).catch(() => { byId("health").textContent = "Service unavailable"; });
function metric(container, label, value) {
  const box = document.createElement("div");
  box.className = "metric";
  for (const [tag, text] of [["span", label], ["strong", value]]) {
    const el = document.createElement(tag);
    el.textContent = text;
    box.append(el);
  }
  container.append(box);
}
