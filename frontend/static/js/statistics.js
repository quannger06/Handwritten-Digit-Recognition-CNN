/* Display only figures and values produced by the current evaluated run. */
async function showStats() {
  const [metrics, info] = await Promise.all([api("/api/metrics"), api("/api/model-info")]);
  const root = byId("metrics");
  metric(root,"Trainable parameters",info.parameters.toLocaleString());
  if (Object.keys(metrics.dataset).length) {
    metric(root,"Dataset images",Object.values(metrics.dataset).reduce((n,s)=>n+s.samples,0).toLocaleString());
  }
  if (!metrics.evaluated) { byId("statsStatus").textContent = "Not evaluated yet"; return; }
  const e = metrics.evaluation;
  const percent = x => (100*x).toFixed(2)+"%";
  byId("statsStatus").textContent = e.correct.toLocaleString()+" correct out of "+e.samples.toLocaleString()+" test digits · "+info.experiment+" checkpoint, epoch "+info.best_epoch;
  for (const [label,x] of [["Test accuracy",e.accuracy],["Macro precision",e.macro.precision],["Macro recall",e.macro.recall],["Macro F1",e.macro["f1-score"]]]) metric(root,label,percent(x));
  metric(root,"Model weights",(info.weight_bytes/1024).toFixed(1)+" KiB");
  metric(root,"Training time",info.training_seconds.toFixed(1)+" s");
  metric(root,"CPU inference / digit",e.cpu_inference_ms.toFixed(3)+" ms");
  for (const [name,title] of [["training_accuracy","Training and validation accuracy"],["training_loss","Training and validation loss"],
      ["confusion_matrix","Test confusion matrix"],["class_distribution","Digit distribution by split"],
      ["precision_recall_f1","Per-digit precision, recall and F1"],["misclassified_samples","Misclassified test examples"]]) {
    const fig = document.createElement("figure");
    fig.className = "card";
    const cap = document.createElement("figcaption");
    cap.textContent = title;
    const img = document.createElement("img");
    img.alt = title;
    img.loading = "lazy";
    const figureRoot = window.digitVisionPages ? "figures/" : "/figures/";
    img.src = figureRoot+name+".png?run="+encodeURIComponent(e.run_id);
    fig.append(cap,img);
    byId("charts").append(fig);
  }
}
showStats().catch(err => { byId("statsStatus").textContent = err.message; });
