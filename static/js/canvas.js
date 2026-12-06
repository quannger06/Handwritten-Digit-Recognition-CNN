/* Pointer strokes live in normalized coordinates so rotation and resizing preserve shape. */
const pad = byId("pad");
const ctx = pad.getContext("2d");
const strokes = [];
let pointer = null;
let mode = "canvas";
let upload = null;
let imageURL = "";
let revision = 0;
let busy = false;

function message(text = "", error = false) {
  byId("notice").textContent = text;
  byId("notice").classList.toggle("error", error);
}
function resetResult() {
  revision++;
  message();
  byId("predictionAnnouncement").textContent = "";
  byId("waitingResult").hidden = false;
  byId("predictionContent").hidden = true;
  byId("preprocessing").hidden = true;
  for (const key of ["digit", "confidence", "latency"]) byId(key).textContent = "—";
  for (const row of document.querySelectorAll(".bar")) {
    row.classList.remove("winner");
    row.querySelector("i").style.width = "0%";
    row.querySelector("output").textContent = "";
  }
  for (const img of document.querySelectorAll(".stages img")) {
    img.hidden = true;
    img.removeAttribute("src");
  }
}
function redraw() {
  const size = Math.min(pad.width, pad.height);
  ctx.clearRect(0, 0, pad.width, pad.height);
  ctx.strokeStyle = ctx.fillStyle = "white";
  ctx.lineJoin = ctx.lineCap = "round";
  for (const stroke of strokes) {
    ctx.lineWidth = stroke.width * size / 420;
    const coords = stroke.points.map(([x,y]) => [x*size + pad.width/2, y*size + pad.height/2]);
    ctx.beginPath();
    ctx.arc(...coords[0], ctx.lineWidth/2, 0, Math.PI*2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(...coords[0]);
    coords.slice(1).forEach(p => ctx.lineTo(...p));
    ctx.stroke();
  }
  byId("hint").hidden = strokes.length > 0;
  byId("undo").disabled = byId("clear").disabled = !strokes.length;
}
new ResizeObserver(() => {
  const box = pad.getBoundingClientRect();
  if (!box.width || !box.height) return;
  const ratio = Math.min(2, devicePixelRatio);
  pad.width = Math.round(box.width * ratio);
  pad.height = Math.round(box.height * ratio);
  redraw();
}).observe(pad);
function point(e) {
  const rect = pad.getBoundingClientRect();
  const size = Math.min(rect.width, rect.height);
  return [(e.clientX-rect.left-rect.width/2)/size, (e.clientY-rect.top-rect.height/2)/size];
}
pad.onpointerdown = e => {
  if (pointer !== null || e.button !== 0) return;
  pointer = e.pointerId;
  pad.setPointerCapture(pointer);
  strokes.push({width:Number(byId("width").value), points:[point(e)]});
  resetResult();
  redraw();
};
pad.onpointermove = e => {
  if (e.pointerId !== pointer) return;
  strokes.at(-1).points.push(point(e));
  redraw();
};
pad.onpointerup = pad.onpointercancel = pad.onlostpointercapture = e => {
  if (e.pointerId === pointer) pointer = null;
};
byId("width").oninput = e => { byId("widthVal").value = e.target.value; };
byId("undo").onclick = () => { strokes.pop(); resetResult(); redraw(); };
byId("clear").onclick = () => { strokes.length = 0; resetResult(); redraw(); };
function setMode(next) {
  if (mode !== next) resetResult();
  mode = next;
  byId("drawPanel").hidden = mode !== "canvas";
  byId("uploadPanel").hidden = mode !== "upload";
  byId("drawMode").setAttribute("aria-pressed", String(mode === "canvas"));
  byId("uploadMode").setAttribute("aria-pressed", String(mode === "upload"));
}
byId("drawMode").onclick = () => setMode("canvas");
byId("uploadMode").onclick = () => setMode("upload");
function choose(file) {
  resetResult();
  upload = null;
  if (imageURL) URL.revokeObjectURL(imageURL);
  imageURL = "";
  byId("uploadPreview").removeAttribute("src");
  byId("fileName").textContent = "";
  byId("drop").hidden = false;
  byId("selectedUpload").hidden = true;
  if (!file) return;
  if (file.type && !["image/png","image/jpeg"].includes(file.type)) {
    byId("file").value = "";
    message("Choose a PNG or JPEG image.", true);
    return;
  }
  upload = file;
  imageURL = URL.createObjectURL(file);
  byId("uploadPreview").src = imageURL;
  byId("fileName").textContent = file.name;
  const pickerHadFocus = document.activeElement === byId("file");
  byId("drop").hidden = true;
  byId("selectedUpload").hidden = false;
  if (pickerHadFocus) byId("removeUpload").focus();
}
byId("file").onchange = e => choose(e.target.files[0]);
byId("removeUpload").onclick = () => {
  byId("file").value = "";
  choose(null);
  message("Image removed.");
  byId("file").focus();
};
const drop = byId("drop");
const uploadPanel = byId("uploadPanel");
uploadPanel.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
uploadPanel.ondragleave = () => drop.classList.remove("over");
uploadPanel.ondrop = e => {
  e.preventDefault(); drop.classList.remove("over"); byId("file").value = "";
  choose(e.dataTransfer.files[0]);
};

byId("recognize").onclick = async () => {
  if (busy) return;
  if (mode === "canvas" && !strokes.length) return message("Draw a digit first.", true);
  if (mode === "upload" && !upload) return message("Choose an image first.", true);
  const submitted = revision;
  const source = mode;
  busy = true;
  byId("recognize").disabled = true;
  message("Recognizing digit…");
  try {
    const file = mode === "upload" ? upload : await new Promise(resolve => pad.toBlob(resolve, "image/png"));
    const form = new FormData();
    form.append("file", file, file.name || "drawing.png");
    form.append("source", source);
    const result = await api("/api/predict", {method:"POST", body:form});
    if (revision !== submitted) return;
    byId("digit").textContent = result.prediction;
    byId("confidence").textContent = (result.confidence*100).toFixed(2) + "%";
    byId("latency").textContent = result.inference_time_ms.toFixed(2) + " ms";
    result.probabilities.forEach((p, i) => {
      const row = byId("bar"+i);
      row.classList.toggle("winner", i === result.prediction);
      row.querySelector("i").style.width = (100*p) + "%";
      row.querySelector("output").textContent = (100*p).toFixed(2) + "%";
    });
    for (const [key,url] of Object.entries(result.previews)) {
      const img = byId("stage-"+key);
      img.src = url;
      img.hidden = false;
    }
    byId("waitingResult").hidden = true;
    byId("predictionContent").hidden = false;
    byId("preprocessing").hidden = false;
    byId("predictionAnnouncement").textContent = "Predicted digit " + result.prediction + ", confidence " + byId("confidence").textContent;
    const heading = byId("resultTitle");
    if (matchMedia("(max-width: 760px)").matches && heading.getBoundingClientRect().top >= innerHeight) {
      heading.scrollIntoView({block: "start"});
    }
    message(result.low_confidence ? "Low confidence. Try a clearer digit." : "");
  } catch (err) {
    if (revision === submitted) message(err.message, true);
  } finally {
    busy = false;
    byId("recognize").disabled = false;
  }
};
redraw();
