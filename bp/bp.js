/* Çalbakalım – Basic Pitch runner (lazy loaded).
   Spotify Basic Pitch (Apache-2.0, https://github.com/spotify/basic-pitch-ts) note-transcription model,
   run with TensorFlow.js (Apache-2.0) on the WASM backend. All files are local (bp/), nothing is fetched from a CDN:
   the model weights and the .wasm binary are stored base64 in model.js / wasm-*.js so that this also works when the
   app is opened as a local file (file://), where fetch() of neighbouring files is blocked.
   API:  await BP.init()  ->  true
         await BP.run(Float32Array mono @ 22050 Hz, maxLen)  ->  {n, frames:Float32Array(n*88), onsets:Float32Array(n*88)}
   frames[k*88+p] = probability that MIDI note p+21 sounds in frame k; frame k starts at sample k*256 (86.13 frames/s). */
(function(){
 const SR=22050,HOP=256,WIN=43844,OVL=30*HOP,KEEP=172-30,STEP=KEEP*HOP; /* 142 output frames per model call */
 const b64=s=>{const bin=atob(s),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;};
 let model=null,initP=null;
 function init(){
  if(initP)return initP;
  initP=(async()=>{
   const tf=window.tf,W=window.BPW||{},bytes=b64(W.simd||W.plain);
   const url=URL.createObjectURL(new Blob([bytes],{type:'application/wasm'}));
   tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT',false);tf.env().set('WASM_HAS_SIMD_SUPPORT',!!W.simd);
   tf.wasm.setWasmPaths({'tfjs-backend-wasm.wasm':url,'tfjs-backend-wasm-simd.wasm':url,'tfjs-backend-wasm-threaded-simd.wasm':url});
   if(!await tf.setBackend('wasm'))throw new Error('wasm backend');await tf.ready();
   const M=window.BPM,w=b64(M.w);
   model=await tf.loadGraphModel(tf.io.fromMemory({modelTopology:M.modelTopology,weightSpecs:M.weightSpecs,weightData:w.buffer,format:M.format,generatedBy:M.generatedBy,convertedBy:M.convertedBy,signature:M.signature}));
   M.w=null;W.simd=W.plain=null;
   /* warm-up: the first call compiles the kernels */
   const z=tf.zeros([1,WIN,1]),r=model.execute(z,['Identity_1','Identity_2']);await r[0].data();tf.dispose([z,...r]);
   return true;})();
  return initP;}
 /* x: audio at 22050 Hz. Returns the frame and onset posteriorgrams (88 notes, MIDI 21..108). */
 async function run(x){
  const tf=window.tf,n=Math.floor(x.length/HOP),nw=Math.max(1,Math.ceil(n/KEEP)),frames=new Float32Array(n*88),onsets=new Float32Array(n*88);
  const inp=new Float32Array(nw*WIN);
  for(let w=0;w<nw;w++){const s0=w*STEP-OVL/2;for(let i=0;i<WIN;i++){const j=s0+i;if(j>=0&&j<x.length)inp[w*WIN+i]=x[j];}}
  const B=4;
  for(let w0=0;w0<nw;w0+=B){const nb=Math.min(B,nw-w0),t=tf.tensor3d(inp.subarray(w0*WIN,(w0+nb)*WIN),[nb,WIN,1]);
   const [fr,on]=model.execute(t,['Identity_1','Identity_2']);const F=await fr.data(),O=await on.data();tf.dispose([t,fr,on]);
   for(let b=0;b<nb;b++)for(let k=0;k<KEEP;k++){const o=(w0+b)*KEEP+k;if(o>=n)break;const src=(b*172+15+k)*88;frames.set(F.subarray(src,src+88),o*88);onsets.set(O.subarray(src,src+88),o*88);}
   await new Promise(r=>setTimeout(r,0));}
  return{n,frames,onsets,fps:SR/HOP};}
 /* xs: windows of exactly WIN samples (22050 Hz) taken from the recording starting 15 frames (0.174 s) before the
    part of interest; returns, per window, KEEP frames of 88 notes, frame k starting at (window start + 3840 + k*256). */
 async function runWins(xs){const tf=window.tf,out=[],B=4;
  for(let w0=0;w0<xs.length;w0+=B){const nb=Math.min(B,xs.length-w0),inp=new Float32Array(nb*WIN);for(let b=0;b<nb;b++)inp.set(xs[w0+b].subarray(0,WIN),b*WIN);
   const t=tf.tensor3d(inp,[nb,WIN,1]),fr=model.execute(t,'Identity_1');const F=await fr.data();tf.dispose([t,fr]);
   for(let b=0;b<nb;b++)out.push(F.slice((b*172+15)*88,(b*172+15+KEEP)*88));await new Promise(r=>setTimeout(r,0));}
  return out;}
 window.BP={init,run,runWins,SR,HOP,KEEP,WIN,PRE:OVL/2};
})();
