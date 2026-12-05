/* CPU inference for the exact NCHW PyTorch DigitCNN-v1 weights. No third-party runtime. */
"use strict";
const DigitVisionCNN = (() => {
  function convolution(input, size, inCount, outCount, weights, bias) {
    const area = size * size;
    const output = new Float32Array(outCount * area);
    for (let out = 0; out < outCount; out++) {
      const plane = out * area;
      output.fill(bias[out], plane, plane + area);
      for (let ch = 0; ch < inCount; ch++) {
        for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
          const weight = weights[((out*inCount + ch)*3 + ky)*3 + kx];
          const dy = ky-1, dx = kx-1;
          for (let y = Math.max(0,-dy); y < Math.min(size,size-dy); y++) {
            const read = ch*area + (y+dy)*size + dx;
            const write = plane + y*size;
            for (let x = Math.max(0,-dx); x < Math.min(size,size-dx); x++) {
              output[write+x] += input[read+x]*weight;
            }
          }
        }
      }
      for (let i = plane; i < plane+area; i++) output[i] = Math.max(0,output[i]);
    }
    return output;
  }
  function pool(tensor, size) {
    const half = size/2, area = size*size;
    const output = new Float32Array(tensor.length/4);
    for (let i = 0; i < output.length; i++) {
      const pos = i % (area/4);
      const j = Math.floor(i/(area/4))*area + Math.floor(pos/half)*2*size + (pos%half)*2;
      output[i] = Math.max(tensor[j],tensor[j+1],tensor[j+size],tensor[j+size+1]);
    }
    return output;
  }
  function dense(input,weights,bias,relu) {
    return Float32Array.from(bias,(base,row)=>{
      let sum = base;
      for (let i = 0; i < input.length; i++) sum += input[i]*weights[row*input.length+i];
      return relu ? Math.max(0,sum) : sum;
    });
  }
  function create(manifest,bytes) {
    if (manifest.architecture !== "DigitCNN-v1" || bytes.byteLength !== 105866*4) {
      throw Error("The downloaded checkpoint is incompatible.");
    }
    const values = new Float32Array(bytes), tensors = {};
    for (const [key,{offset,size}] of Object.entries(manifest.tensors)) tensors[key] = values.subarray(offset,offset+size);
    function pair(layer) {
      return [tensors["layers."+layer+".weight"],tensors["layers."+layer+".bias"]];
    }
    return function forward(pixels) {
      const x = Float32Array.from(pixels,p=>(p/255-manifest.mean)/manifest.std);
      const first = convolution(x,28,1,16,...pair(0));
      const second = convolution(pool(first,28),14,16,32,...pair(3));
      const hidden = dense(pool(second,14),...pair(7),true);
      const logits = dense(hidden,...pair(10),false);
      const peak = Math.max(...logits);
      const exp = Array.from(logits,z=>Math.exp(z-peak));
      const total = exp.reduce((a,b)=>a+b,0);
      return {probabilities:exp.map(v=>v/total),features:[first,second]};
    };
  }
  return {create};
})();
if (typeof module !== "undefined") module.exports = DigitVisionCNN;
