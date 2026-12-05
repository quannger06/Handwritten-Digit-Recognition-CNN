/* Browser equivalents of grayscale conversion, foreground crop and MNIST centering. */
"use strict";
const DigitVisionImage = (() => {
  function canvas(w,h) {
    const el = document.createElement("canvas");
    el.width=w; el.height=h;
    return el;
  }
  function grayCanvas(bytes,w,h) {
    const el = canvas(w,h), ctx = el.getContext("2d"), img = ctx.createImageData(w,h);
    for (let i=0; i<bytes.length; i++) {
      img.data.fill(bytes[i],4*i,4*i+3);
      img.data[4*i+3]=255;
    }
    ctx.putImageData(img,0,0);
    return el;
  }
  function median(histogram,n) {
    let sum=0;
    for (let i=0; i<256; i++) {
      sum+=histogram[i];
      if (sum>n/2) return i;
    }
    return 0;
  }
  async function prepare(file) {
    if (!file || file.size>5*1024*1024) throw Error("Choose a PNG or JPEG of 5 MiB or less.");
    const header = new Uint8Array(await file.slice(0,8).arrayBuffer());
    const png = [137,80,78,71,13,10,26,10].every((b,i)=>header[i]===b);
    if (!png && !(header[0]===255 && header[1]===216 && header[2]===255)) throw Error("Choose a PNG or JPEG image.");
    let bitmap;
    try { bitmap = await createImageBitmap(file); } catch { throw Error("The selected image could not be decoded."); }
    if (bitmap.width*bitmap.height>12000000) { bitmap.close(); throw Error("Image exceeds 12 megapixels."); }
    const ratio = Math.min(1,1024/Math.max(bitmap.width,bitmap.height));
    const w=Math.max(1,Math.round(bitmap.width*ratio)), h=Math.max(1,Math.round(bitmap.height*ratio));
    const original=canvas(w,h), ctx=original.getContext("2d",{willReadFrequently:true});
    ctx.drawImage(bitmap,0,0,w,h); bitmap.close();
    const rgba=ctx.getImageData(0,0,w,h);
    const gray=new Uint8Array(w*h), opaque=new Uint32Array(256), edge=new Uint32Array(256);
    let count=0, transparent=false, edgeCount=0;
    const luma = (r,g,b)=>Math.round(.299*r+.587*g+.114*b);
    for (let i=0;i<gray.length;i++) {
      const k=4*i, a=rgba.data[k+3];
      if (a<128) transparent=true;
      if (a>128) { opaque[luma(rgba.data[k],rgba.data[k+1],rgba.data[k+2])]++; count++; }
    }
    const bg=transparent && count && median(opaque,count)>127 ? 0 : 255;
    for (let i=0;i<gray.length;i++) {
      const k=4*i, alpha=rgba.data[k+3]/255;
      for (let ch=0;ch<3;ch++) rgba.data[k+ch]=Math.round(rgba.data[k+ch]*alpha+bg*(1-alpha));
      rgba.data[k+3]=255;
      gray[i]=luma(rgba.data[k],rgba.data[k+1],rgba.data[k+2]);
      const x=i%w, y=Math.floor(i/w);
      if (x===0 || x===w-1 || y===0 || y===h-1) { edge[gray[i]]++; edgeCount++; }
    }
    ctx.putImageData(rgba,0,0);
    const border=median(edge,edgeCount), ink=new Uint8Array(gray.length);
    let peak=0,minX=w,minY=h,maxX=-1,maxY=-1;
    for (let i=0;i<gray.length;i++) {
      ink[i]=Math.max(0, border>127 ? border-gray[i] : gray[i]-border);
      peak=Math.max(peak,ink[i]);
    }
    if (peak<16) throw Error("No digit found. Draw one digit with stronger contrast.");
    const cutoff=Math.max(10,peak*.16);
    for (let i=0;i<ink.length;i++) {
      if (ink[i]<cutoff) { ink[i]=0; continue; }
      ink[i]=Math.min(255,Math.floor(ink[i]*255/peak));
      const x=i%w, y=Math.floor(i/w);
      minX=Math.min(minX,x); maxX=Math.max(maxX,x); minY=Math.min(minY,y); maxY=Math.max(maxY,y);
    }
    const cw=maxX-minX+1, ch=maxY-minY+1, crop=canvas(cw,ch);
    crop.getContext("2d").drawImage(grayCanvas(ink,w,h),minX,minY,cw,ch,0,0,cw,ch);
    const s=20/Math.max(cw,ch), sw=Math.max(1,Math.round(cw*s)), sh=Math.max(1,Math.round(ch*s));
    const small=canvas(sw,sh), sc=small.getContext("2d",{willReadFrequently:true});
    sc.imageSmoothingQuality="high"; sc.drawImage(crop,0,0,sw,sh);
    const slim=sc.getImageData(0,0,sw,sh).data;
    let mass=0,mx=0,my=0;
    for(let i=0;i<sw*sh;i++) { const v=slim[4*i]; mass+=v; mx+=(i%sw)*v; my+=Math.floor(i/sw)*v; }
    if (!mass) throw Error("The digit is too faint to recognize.");
    const ox=Math.max(0,Math.min(28-sw,Math.round(13.5-mx/mass)));
    const oy=Math.max(0,Math.min(28-sh,Math.round(13.5-my/mass)));
    const pixels=new Uint8Array(784);
    for(let y=0;y<sh;y++) for(let x=0;x<sw;x++) pixels[(oy+y)*28+ox+x]=slim[4*(y*sw+x)];
    return {pixels, stages:{original,grayscale:grayCanvas(gray,w,h),cropped:crop,final:grayCanvas(pixels,28,28)}};
  }
  function preview(el) {
    const s=Math.min(1,240/Math.max(el.width,el.height));
    if(s===1) return el.toDataURL();
    const thumb=canvas(Math.max(1,Math.round(el.width*s)),Math.max(1,Math.round(el.height*s)));
    thumb.getContext("2d").drawImage(el,0,0,thumb.width,thumb.height);
    return thumb.toDataURL();
  }
  function tile(features,size,channels) {
    const cols=channels/4, w=cols*(size+1)-1,h=4*(size+1)-1;
    const bytes=new Uint8Array(w*h).fill(96);
    for (let i=0;i<channels;i++) {
      const plane=features.subarray(i*size*size,(i+1)*size*size);
      const peak=Math.max(1e-8,...plane), ox=(i%cols)*(size+1),oy=Math.floor(i/cols)*(size+1);
      for(let j=0;j<plane.length;j++) bytes[(oy+Math.floor(j/size))*w+ox+j%size]=255*plane[j]/peak;
    }
    return {width:size,height:size,channels,image:preview(grayCanvas(bytes,w,h))};
  }
  return {prepare,preview,tile};
})();
