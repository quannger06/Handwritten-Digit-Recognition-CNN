/* Connect the shared UI to browser inference, local history and measured metrics. */
"use strict";
window.digitVisionPages = (() => {
  async function resource(path) {
    const response=await fetch(path);
    if (!response.ok) throw Error("Could not load "+path+". Refresh the page and try again.");
    return response;
  }
  let loading, experiment;
  function network() {
    if (!loading) loading=(async()=>{
      const [manifest,buffer]=await Promise.all([resource("model/manifest.json").then(r=>r.json()),
        resource("model/weights.f32").then(r=>r.arrayBuffer())]);
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",buffer)),b=>b.toString(16).padStart(2,"0")).join("");
      if (hash!==manifest.sha256) throw Error("Model weights failed integrity verification. Refresh to retry.");
      return DigitVisionCNN.create(manifest,buffer);
    })().catch(e=>{loading=null;throw e;});
    return loading;
  }
  async function predict(body, maps) {
    const forward=await network(), start=performance.now();
    const {pixels,stages}=await DigitVisionImage.prepare(body.get("file"));
    const prepared=performance.now(), {probabilities,features}=forward(pixels), elapsed=performance.now()-prepared;
    if (maps) return {blocks:[DigitVisionImage.tile(features[0],28,16),DigitVisionImage.tile(features[1],14,32)]};
    const confidence=Math.max(...probabilities), prediction=probabilities.indexOf(confidence);
    const id=await DigitVisionHistory.add({predicted_digit:prediction,confidence,probabilities,
      input_source:body.get("source")||"upload",inference_time_ms:elapsed,created_at:new Date().toISOString()});
    return {id,prediction,confidence,probabilities,inference_time_ms:elapsed,preprocessing_time_ms:prepared-start,
      low_confidence:confidence<.75,previews:Object.fromEntries(Object.entries(stages).map(([k,el])=>[k,DigitVisionImage.preview(el)]))};
  }
  return async (path,options={})=>{
    const {pathname,searchParams}=new URL(path,location.origin);
    switch(pathname){
      case "/api/health":
        try { await network();return {status:"Model Ready",model_ready:true}; }
        catch { return {status:"Model Not Available",model_ready:false}; }
      case "/api/model-info":
      case "/api/metrics":
        if (!experiment) experiment=resource("experiment.json").then(r=>r.json());
        return (await experiment)[pathname.endsWith("metrics")?"metrics":"model"];
      case "/api/predict": return predict(options.body,false);
      case "/api/feature-maps": return predict(options.body,true);
      case "/api/history":
        if (options.method!=="DELETE") return DigitVisionHistory.listing(searchParams);
        if (searchParams.get("confirm")!=="true") throw Error("Confirmation required.");
        return DigitVisionHistory.clear();
      default:
        if(options.method==="DELETE" && /^\/api\/history\/\d+$/.test(pathname))
          return DigitVisionHistory.delete(Number(pathname.split("/").pop()));
        throw Error("This operation is available in the local FastAPI application.");
    }
  };
})();
