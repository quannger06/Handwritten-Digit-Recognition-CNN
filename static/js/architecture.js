/* Request real convolutional activations from the active checkpoint. */
let selection = 0;
byId("removeMapFile").onclick = () => {
  byId("mapFile").value = "";
  byId("mapFile").dispatchEvent(new Event("change"));
  byId("mapFile").focus();
};
byId("mapFile").onchange = async event => {
  const current = ++selection;
  byId("mapImages").replaceChildren();
  const file = event.target.files[0];
  byId("removeMapFile").hidden = !file;
  if (!file) { byId("mapStatus").textContent = ""; return; }
  byId("mapStatus").textContent = "Computing activations…";
  const body = new FormData();
  body.append("file", file);
  try {
    const {blocks} = await api("/api/feature-maps", {method:"POST",body});
    if (current !== selection) return;
    for (const [i,block] of blocks.entries()) {
      const fig = document.createElement("figure");
      const title = document.createElement("figcaption");
      title.textContent = "Block "+(i+1)+" · "+block.channels+" channels · "+block.width+" × "+block.height;
      const img = document.createElement("img");
      img.alt = title.textContent;
      img.src = block.image;
      img.style.imageRendering = "pixelated";
      fig.append(title,img);
      byId("mapImages").append(fig);
    }
    byId("mapStatus").textContent = "";
  } catch (error) { if (current === selection) byId("mapStatus").textContent = error.message; }
};
