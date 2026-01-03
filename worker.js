// FINAL WebGPU Benchmark Worker
let device, context, pipeline, bindGroup, stressBuffer;
let stressValue = 10;
let memoryBuffers = [];
let latencyHistory = [];
let report = {
  frames:0, maxLatency:0, avgLatency:0,
  memoryMB:0, throttlingDetected:false,
  throttleConfidence:0, deviceLost:false
};

self.onmessage = async e => {
  if (e.data.type==='INIT') init(e.data.canvas);
  if (e.data.type==='SET_STRESS') {
    stressValue = parseInt(e.data.value);
    rebuildMemory();
  }
  if (e.data.type==='EXPORT_REPORT') exportReport();
};

async function init(canvas) {
  const adapter = await navigator.gpu.requestAdapter();
  device = await adapter.requestDevice();
  context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({device, format});

  device.lost.then(()=>report.deviceLost=true);
  await initPipeline(format);
  rebuildMemory();
  frame();
}

async function initPipeline(format) {
  stressBuffer = device.createBuffer({
    size:4, usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST
  });

  const shader = device.createShaderModule({
    code:`
    struct S { value:f32 }
    @group(0) @binding(0) var<uniform> s:S;

    @vertex fn vs(@builtin(vertex_index) i:u32)
      -> @builtin(position) vec4<f32> {
      let x=f32((i<<1)&2)-1.0;
      let y=f32(i&2)-1.0;
      return vec4<f32>(x,y,0,1);
    }

    @fragment fn fs()->@location(0) vec4<f32>{
      var a=0.0;
      for(var i=0.0;i<s.value;i++){a+=sin(i);}
      return vec4<f32>(abs(a),0.3,0.8,1);
    }`
  });

  pipeline = device.createRenderPipeline({
    layout:'auto',
    vertex:{module:shader,entryPoint:'vs'},
    fragment:{module:shader,entryPoint:'fs',targets:[{format}]},
    primitive:{topology:'triangle-list'}
  });

  bindGroup = device.createBindGroup({
    layout:pipeline.getBindGroupLayout(0),
    entries:[{binding:0,resource:{buffer:stressBuffer}}]
  });
}

function rebuildMemory(){
  memoryBuffers=[];
  const count=Math.min(stressValue,64);
  for(let i=0;i<count;i++){
    memoryBuffers.push(device.createBuffer({
      size:4*1024*1024, usage:GPUBufferUsage.STORAGE
    }));
  }
  report.memoryMB = count*4;
}

function frame(){
  const t0=performance.now();
  device.queue.writeBuffer(stressBuffer,0,new Float32Array([stressValue]));
  const enc=device.createCommandEncoder();
  const pass=enc.beginRenderPass({
    colorAttachments:[{
      view:context.getCurrentTexture().createView(),
      loadOp:'clear',storeOp:'store',
      clearValue:{r:0,g:0,b:0,a:1}
    }]
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0,bindGroup);
  pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  const dt=performance.now()-t0;

  report.frames++;
  report.avgLatency+=dt;
  report.maxLatency=Math.max(report.maxLatency,dt);

  latencyHistory.push(dt);
  if(latencyHistory.length>200) latencyHistory.shift();

  self.postMessage({type:'UPDATE',ms:dt,vram:report.memoryMB});
  requestAnimationFrame(frame);
}

function exportReport(){
  const avg=report.avgLatency/report.frames;
  const score=Math.max(0,Math.round(1000-avg*20+report.memoryMB));
  self.postMessage({
    type:'REPORT',
    report:{
      ...report,
      avgLatency:avg.toFixed(2),
      benchmarkScore:score,
      performanceClass:score>900?'HIGH-END':score>600?'MID':'LOW',
      timestamp:new Date().toISOString()
    }
  });
}
