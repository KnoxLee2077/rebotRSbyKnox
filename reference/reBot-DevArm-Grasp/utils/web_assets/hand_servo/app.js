'use strict';
const TOKEN='__HAND_SERVO_TOKEN__';
function vnorm(v){const l=Math.hypot(...v)||1;return v.map(x=>x/l)}
function cross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
function persp(fov,asp,n,f){const x=1/Math.tan(fov/2),nf=1/(n-f);return new Float32Array([x/asp,0,0,0,0,x,0,0,0,0,(f+n)*nf,-1,0,0,2*f*n*nf,0])}
function lookAt(e,t,u){const z=vnorm([e[0]-t[0],e[1]-t[1],e[2]-t[2]]);let x=vnorm(cross(u,z));if(Math.hypot(...x)<1e-5)x=[0,1,0];const y=cross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1])}
function mul(a,b){return window.RebotUrdfRobot.mul4(a,b)}
const canvas=document.getElementById('glCanvas'),gl=canvas.getContext('webgl2',{antialias:true,alpha:false});
const cam={yaw:-2.45,pitch:.68,dist:.95,tgt:[.36,0,.08],drag:0,lx:0,ly:0};
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('mousedown',e=>{cam.drag=e.button===2||e.shiftKey?2:1;cam.lx=e.clientX;cam.ly=e.clientY});
addEventListener('mouseup',()=>cam.drag=0);
addEventListener('mousemove',e=>{if(!cam.drag)return;const dx=e.clientX-cam.lx,dy=e.clientY-cam.ly;cam.lx=e.clientX;cam.ly=e.clientY;if(cam.drag===1){cam.yaw-=dx*.007;cam.pitch=Math.max(-1.45,Math.min(1.48,cam.pitch+dy*.007))}else{const s=cam.dist*.0018;cam.tgt[0]+=Math.sin(cam.yaw)*dx*s+Math.cos(cam.yaw)*dy*s;cam.tgt[1]-=Math.cos(cam.yaw)*dx*s-Math.sin(cam.yaw)*dy*s;cam.tgt[2]+=dy*s*.6}});
canvas.addEventListener('wheel',e=>{e.preventDefault();cam.dist=Math.max(.18,Math.min(2.4,cam.dist*(1+e.deltaY*.001)))},{passive:false});
function setView(k){if(k==='top'){cam.yaw=Math.PI-.001;cam.pitch=1.48;cam.dist=1.05;cam.tgt=[.34,0,0]}else if(k==='side'){cam.yaw=-Math.PI/2;cam.pitch=.12;cam.dist=.95;cam.tgt=[.35,0,.08]}else{cam.yaw=-2.45;cam.pitch=.68;cam.dist=.95;cam.tgt=[.36,0,.08]}}
function shader(t,s){const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(x));return x}
function prog(vs,fs){const p=gl.createProgram();gl.attachShader(p,shader(gl.VERTEX_SHADER,vs));gl.attachShader(p,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));return p}
const lineP=prog('#version 300 es\nlayout(location=0)in vec3 p;uniform mat4 m;void main(){gl_Position=m*vec4(p,1);}','#version 300 es\nprecision mediump float;uniform vec4 c;out vec4 o;void main(){o=c;}');
const fillP=prog('#version 300 es\nlayout(location=0)in vec3 p;layout(location=1)in vec3 c;uniform mat4 m;out vec3 vc;void main(){gl_Position=m*vec4(p,1);vc=c;}','#version 300 es\nprecision mediump float;in vec3 vc;out vec4 o;void main(){o=vec4(vc,1);}');
function buf(arr){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(arr),gl.STATIC_DRAW);return b}
function vaoLine(arr){const v=gl.createVertexArray();gl.bindVertexArray(v);buf(arr);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,12,0);gl.bindVertexArray(null);return{v,n:arr.length/3}}
function vaoFill(arr){const v=gl.createVertexArray();gl.bindVertexArray(v);buf(arr);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.FLOAT,false,24,12);gl.bindVertexArray(null);return{v,n:arr.length/6}}
function circle(r,col,z=.002,n=96){const a=[];for(let i=0;i<n;i++){const t=i/n*2*Math.PI;a.push(r*Math.cos(t),r*Math.sin(t),z)}return{vao:vaoLine(a),col,mode:gl.LINE_LOOP,n:n}}
function checker(){const arr=[],N=12,x0=-.1,y0=-.55,cs=.1;for(let i=0;i<N;i++)for(let j=0;j<N;j++){const x=x0+i*cs,y=y0+j*cs,c=(i+j)%2?[.105,.135,.165]:[.155,.195,.225];const q=[[x,y,-.002],[x+cs,y,-.002],[x+cs,y+cs,-.002],[x,y,-.002],[x+cs,y+cs,-.002],[x,y+cs,-.002]];for(const p of q)arr.push(...p,...c)}return vaoFill(arr)}
const floorVao=checker(),rings=[circle(.18,[1,.35,.2,1]),circle(.56,[.25,.65,1,1])];
const axesX=vaoLine([0,0,0,.22,0,0]),axesY=vaoLine([0,0,0,0,.18,0]),axesZ=vaoLine([0,0,0,0,0,.25]);
// Pre-allocated dynamic line buffer (zero per-frame GPU buffer allocation / leak)
const dynBuf=gl.createBuffer(),dynVao=gl.createVertexArray();
gl.bindVertexArray(dynVao);gl.bindBuffer(gl.ARRAY_BUFFER,dynBuf);gl.bufferData(gl.ARRAY_BUFFER,4096,gl.DYNAMIC_DRAW);
gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,12,0);gl.bindVertexArray(null);
function drawDynLines(pts,col,type){if(!pts||pts.length<6)return;gl.useProgram(lineP);gl.uniform4fv(lineP.c,col);gl.bindVertexArray(dynVao);gl.bindBuffer(gl.ARRAY_BUFFER,dynBuf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(pts),gl.DYNAMIC_DRAW);gl.drawArrays(type,0,pts.length/3)}
lineP.c=gl.getUniformLocation(lineP,'c');lineP.m=gl.getUniformLocation(lineP,'m');fillP.m=gl.getUniformLocation(fillP,'m');
let urdf=null,manifest=null,state=null,ready=false;
async function boot(){manifest=await(await fetch('/api/urdf_manifest')).json();urdf=new window.RebotUrdfRobot.Renderer(gl);await urdf.load(manifest,async id=>await(await fetch('/api/stl/'+encodeURIComponent(id))).arrayBuffer());document.getElementById('urdfVal').textContent=`${manifest.link_count} / ${manifest.visual_count}`;document.getElementById('triVal').textContent=String(Math.round(urdf.triangles/1000))+'k';ready=true}
function resize(){const r=canvas.parentElement.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1),w=Math.max(2,Math.floor(r.width*d)),h=Math.max(2,Math.floor(r.height*d));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}}
const EDGES=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function render(){
  resize();gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.025,.04,.06,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
  const asp=canvas.width/canvas.height;
  const eye=[cam.tgt[0]+cam.dist*Math.cos(cam.pitch)*Math.cos(cam.yaw),cam.tgt[1]+cam.dist*Math.cos(cam.pitch)*Math.sin(cam.yaw),cam.tgt[2]+cam.dist*Math.sin(cam.pitch)];
  const mvp=mul(persp(Math.PI/4,asp,.01,8),lookAt(eye,cam.tgt,[0,0,1]));
  gl.useProgram(fillP);gl.uniformMatrix4fv(fillP.m,false,mvp);gl.bindVertexArray(floorVao.v);gl.drawArrays(gl.TRIANGLES,0,floorVao.n);
  gl.useProgram(lineP);gl.uniformMatrix4fv(lineP.m,false,mvp);
  for(const r of rings){gl.uniform4fv(lineP.c,r.col);gl.bindVertexArray(r.vao.v);gl.drawArrays(r.mode,0,r.n)}
  gl.uniform4fv(lineP.c,[1,.2,.2,1]);gl.bindVertexArray(axesX.v);gl.drawArrays(gl.LINES,0,axesX.n);
  gl.uniform4fv(lineP.c,[.2,1,.3,1]);gl.bindVertexArray(axesY.v);gl.drawArrays(gl.LINES,0,axesY.n);
  gl.uniform4fv(lineP.c,[.3,.5,1,1]);gl.bindVertexArray(axesZ.v);gl.drawArrays(gl.LINES,0,axesZ.n);
  if(ready&&state){
    urdf.render(mvp,state.link_poses||{});
    gl.useProgram(lineP);gl.uniformMatrix4fv(lineP.m,false,mvp);
    const lm=state.hand_landmarks_base;
    if(lm&&lm.length===21){
      const segs=[];
      for(const e of EDGES){const a=lm[e[0]],b=lm[e[1]];segs.push(a[0],a[1],a[2],b[0],b[1],b[2])}
      drawDynLines(segs,[1,.78,.12,1],gl.LINES);
    }
    const hp=state.hand_palm_base,cp=state.cam_origin_base;
    if(hp&&cp){
      drawDynLines([cp[0],cp[1],cp[2],hp[0],hp[1],hp[2]],[0,.9,1,1],gl.LINES);
      drawDynLines([hp[0]-.018,hp[1],hp[2],hp[0]+.018,hp[1],hp[2],hp[0],hp[1]-.018,hp[2],hp[0],hp[1]+.018,hp[2],hp[0],hp[1],hp[2]-.018,hp[0],hp[1],hp[2]+.018],[1,.85,.05,1],gl.LINES);
    }
  }
  gl.bindVertexArray(null);requestAnimationFrame(render);
}
function fmtP(p){return p?p.map(x=>(x*1000).toFixed(0)).join(', ')+' mm':'--'}
async function poll(){
  try{
    const r=await fetch('/api/state');state=await r.json();
    const mb=document.getElementById('modeBadge');
    mb.textContent=state.sim_only?'SIM 预演':'LIVE 真机';
    mb.className='pill '+(state.sim_only?'':'ok');
    const pill=document.getElementById('statePill');pill.textContent=state.state||'--';
    pill.className='pill '+({TRACKING:'ok',LOST:'warn',CLAMPED:'warn',ESTOP:'bad'}[state.state]||'');
    document.getElementById('fpsPill').textContent=(state.loop_hz||0).toFixed(1)+' Hz';
    document.getElementById('detVal').textContent=state.detected?'21 点检出':'未检出';
    document.getElementById('handVal').textContent=fmtP(state.hand_palm_base);
    document.getElementById('inferVal').textContent=(state.infer_ms==null?'--':state.infer_ms.toFixed(1)+' ms');
    const op=state.hand_open_ratio;
    document.getElementById('gripVal').textContent=((state.gripper_open_m||0)*1000).toFixed(1)+' mm'+(op==null?'':' ('+Math.round(op*100)+'%)');
    document.getElementById('reasonVal').textContent=state.ik_reason||state.reason||'--';
    document.getElementById('boundaryVal').textContent=state.boundary||'--';
    document.getElementById('gstateVal').textContent=(state.gripper&&state.gripper.state)||'sim';
    document.getElementById('modeVal').textContent=(state.gripper_mode||'--')+(state.sim_only?' / sim':' / live');
    document.getElementById('tcpVal').textContent=fmtP(state.tcp_goal_pos);
    document.getElementById('ikVal').textContent=(state.ik_ms==null?'--':state.ik_ms.toFixed(2)+' ms');
    if(state.cam_keep_distance_m!=null){
      const rng=document.getElementById('distRng');
      if(document.activeElement!==rng){rng.value=String(state.cam_keep_distance_m);document.getElementById('distLab').textContent=Number(state.cam_keep_distance_m).toFixed(2)+' m'}
    }
    if(state.enable_roll_follow!=null)document.getElementById('rollChk').checked=Boolean(state.enable_roll_follow);
    const bn=document.getElementById('banner');if(state.warning){bn.textContent=state.warning;bn.style.display='block'}else bn.style.display='none';
    drawCamOverlay();
  }catch(e){}
  setTimeout(poll,80);
}
function drawCamOverlay(){
  const box=document.getElementById('camBox'),cv=document.getElementById('camOverlay'),ctx=cv.getContext('2d'),w=box.clientWidth,h=box.clientHeight;
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
  ctx.clearRect(0,0,w,h);const lm=state&&state.hand_landmarks_norm;if(!lm||lm.length!==21)return;
  ctx.strokeStyle='#fde047';ctx.lineWidth=1.6;
  for(const e of EDGES){ctx.beginPath();ctx.moveTo(lm[e[0]][0]*w,lm[e[0]][1]*h);ctx.lineTo(lm[e[1]][0]*w,lm[e[1]][1]*h);ctx.stroke()}
  ctx.fillStyle='#22d3ee';for(const p of lm){ctx.beginPath();ctx.arc(p[0]*w,p[1]*h,2,0,7);ctx.fill()}
}
setInterval(()=>{const img=document.getElementById('camImg');img.src='/api/cam.jpg?t='+Date.now()},120);
async function ctl(action,extra){
  try{
    const r=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json','X-Token':TOKEN},body:JSON.stringify(Object.assign({action},extra||{}))});
    const obj=await r.json();if(!r.ok)alert(obj.error||('HTTP '+r.status));
  }catch(e){alert(e)}
}
boot().catch(e=>{document.getElementById('banner').textContent='URDF/STL 加载失败: '+e;document.getElementById('banner').style.display='block'});
poll();requestAnimationFrame(render);
