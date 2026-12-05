/* IndexedDB keeps prediction metadata on this device and isolates it by project path. */
"use strict";
const DigitVisionHistory = (() => {
  let opening;
  function open() {
    if (!opening) opening=new Promise((resolve,reject)=>{
      const request=indexedDB.open("DigitVision:"+new URL(".",location.href).pathname,1);
      request.onupgradeneeded=()=>request.result.createObjectStore("events",{keyPath:"id",autoIncrement:true});
      request.onsuccess=()=>resolve(request.result);
      request.onerror=()=>reject(Error("Local history storage is unavailable."));
    });
    return opening;
  }
  async function operation(mode,fn) {
    const db=await open();
    return new Promise((resolve,reject)=>{
      const tx=db.transaction("events",mode), request=fn(tx.objectStore("events"));
      tx.oncomplete=()=>resolve(request.result);
      tx.onabort=()=>reject(Error("Could not update local history."));
      tx.onerror=()=>reject(Error("Could not access local history."));
    });
  }
  async function listing(params) {
    const rows=await operation("readonly",store=>store.getAll());
    const digit=params.get("digit"), search=(params.get("search")||"").toLowerCase();
    const counts=Array(10).fill(0);
    let confidence=0;
    for(const row of rows){ counts[row.predicted_digit]++;confidence+=row.confidence; }
    const filtered=rows.filter(row=>(digit===null || row.predicted_digit===Number(digit)) &&
      (!search || row.input_source.includes(search) || row.created_at.toLowerCase().includes(search) || String(row.id)===search));
    const sorts={newest:(a,b)=>b.id-a.id,oldest:(a,b)=>a.id-b.id,digit:(a,b)=>a.predicted_digit-b.predicted_digit||b.id-a.id,
      confidence:(a,b)=>b.confidence-a.confidence||b.id-a.id,fastest:(a,b)=>a.inference_time_ms-b.inference_time_ms||b.id-a.id};
    filtered.sort(sorts[params.get("sort")]||sorts.newest);
    const page=Math.max(1,Number(params.get("page"))||1),size=Math.max(1,Math.min(100,Number(params.get("size"))||20));
    return {items:filtered.slice((page-1)*size,page*size),total:filtered.length,page,size,
      summary:{count:rows.length,average_confidence:rows.length?confidence/rows.length:null,digit_counts:counts}};
  }
  return {listing,add:row=>operation("readwrite",s=>s.add(row)),
    delete:id=>operation("readwrite",s=>s.delete(id)),clear:()=>operation("readwrite",s=>s.clear())};
})();
