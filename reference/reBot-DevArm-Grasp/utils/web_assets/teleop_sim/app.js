'use strict';
const TOKEN='__TELEOP_SIM_TOKEN__';
function vnorm(v){const l=Math.hypot(...v)||1;return v.map(x=>x/l)}
function cross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
function persp(fov,asp,n,f){const x=1/Math.tan(fov/2),nf=1/(n-f);return new Float32Array([x/asp,0,0,0,0,x,0,0,0,0,(f+n)*nf,-1,0,0,2*f*n*nf,0])}
function lookAt(e,t,u){const z=vnorm([e[0]-t[0],e[1]-t[1],e[2]-t[2]]);let x=vnorm(cross(u,z));if(Math.hypot(...x)<1e-5)x=[0,1,0];const y=cross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1])}
function mul(a,b){return window.RebotUrdfRobot.mul4(a,b)}

const canvas=document.getElementById('glCanvas');
const gl=canvas.getContext('webgl2',{antialias:true,alpha:false});
const cam={yaw:-0.25,pitch:.52,dist:1.18,tgt:[.12,.18,.16],drag:0,lx:0,ly:0};
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('mousedown',e=>{cam.drag=e.button===2||e.shiftKey?2:1;cam.lx=e.clientX;cam.ly=e.clientY});
addEventListener('mouseup',()=>cam.drag=0);
addEventListener('mousemove',e=>{
  if(!cam.drag)return;
  const dx=e.clientX-cam.lx,dy=e.clientY-cam.ly;cam.lx=e.clientX;cam.ly=e.clientY;
  if(cam.drag===1){cam.yaw-=dx*.007;cam.pitch=Math.max(-1.45,Math.min(1.48,cam.pitch+dy*.007))}
  else{const s=cam.dist*.0018;cam.tgt[0]+=Math.sin(cam.yaw)*dx*s+Math.cos(cam.yaw)*dy*s;cam.tgt[1]-=Math.cos(cam.yaw)*dx*s-Math.sin(cam.yaw)*dy*s;cam.tgt[2]+=dy*s*.6}
});
canvas.addEventListener('wheel',e=>{e.preventDefault();cam.dist=Math.max(.18,Math.min(2.6,cam.dist*(1+e.deltaY*.001)))},{passive:false});

function setView(k){
  if(k==='top'){cam.yaw=Math.PI-.001;cam.pitch=1.48;cam.dist=1.25;cam.tgt=[.12,.18,.04]}
  else if(k==='side'){cam.yaw=-Math.PI/2;cam.pitch=.14;cam.dist=1.18;cam.tgt=[.14,.18,.16]}
  else{cam.yaw=-0.25;cam.pitch=.52;cam.dist=1.18;cam.tgt=[.12,.18,.16]}
}

function shader(t,s){const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(x));return x}
function prog(vs,fs){const p=gl.createProgram();gl.attachShader(p,shader(gl.VERTEX_SHADER,vs));gl.attachShader(p,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));return p}
const lineP=prog('#version 300 es\nlayout(location=0)in vec3 p;uniform mat4 m;void main(){gl_Position=m*vec4(p,1);}','#version 300 es\nprecision mediump float;uniform vec4 c;out vec4 o;void main(){o=c;}');
const fillP=prog('#version 300 es\nlayout(location=0)in vec3 p;layout(location=1)in vec3 c;uniform mat4 m;out vec3 vc;void main(){gl_Position=m*vec4(p,1);vc=c;}','#version 300 es\nprecision mediump float;in vec3 vc;out vec4 o;void main(){o=vec4(vc,1);}');
function buf(arr){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(arr),gl.STATIC_DRAW);return b}
function vaoLine(arr){const v=gl.createVertexArray();gl.bindVertexArray(v);buf(arr);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,12,0);gl.bindVertexArray(null);return{v,n:arr.length/3}}
function vaoFill(arr){const v=gl.createVertexArray();gl.bindVertexArray(v);buf(arr);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.FLOAT,false,24,12);gl.bindVertexArray(null);return{v,n:arr.length/6}}
function circlePts(r,z,n=72,cx=0,cy=0){const a=[];for(let i=0;i<n;i++){const t1=i/n*2*Math.PI,t2=(i+1)/n*2*Math.PI;a.push(cx+r*Math.cos(t1),cy+r*Math.sin(t1),z,cx+r*Math.cos(t2),cy+r*Math.sin(t2),z)}return a}
function circle(r,col,z=.002,n=96){const a=[];for(let i=0;i<n;i++){const t=i/n*2*Math.PI;a.push(r*Math.cos(t),r*Math.sin(t),z)}return{vao:vaoLine(a),col,mode:gl.LINE_LOOP,n}}
function checker(){const arr=[],Nx=13,Ny=14,x0=-.40,y0=-.55,cs=.1;for(let i=0;i<Nx;i++)for(let j=0;j<Ny;j++){const x=x0+i*cs,y=y0+j*cs,c=(i+j)%2?[.105,.135,.165]:[.155,.195,.225];const q=[[x,y,-.002],[x+cs,y,-.002],[x+cs,y+cs,-.002],[x,y,-.002],[x+cs,y+cs,-.002],[x,y+cs,-.002]];for(const p of q)arr.push(...p,...c)}return vaoFill(arr)}
const floorVao=checker(),rings=[circle(.18,[1,.35,.2,1]),circle(.56,[.25,.65,1,1])];
const axesX=vaoLine([0,0,0,.22,0,0]),axesY=vaoLine([0,0,0,0,.18,0]),axesZ=vaoLine([0,0,0,0,0,.25]);
const dynBuf=gl.createBuffer(),dynVao=gl.createVertexArray();
gl.bindVertexArray(dynVao);gl.bindBuffer(gl.ARRAY_BUFFER,dynBuf);gl.bufferData(gl.ARRAY_BUFFER,16384,gl.DYNAMIC_DRAW);
gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,12,0);gl.bindVertexArray(null);
function drawDynLines(pts,col,type){if(!pts||pts.length<6)return;gl.useProgram(lineP);gl.uniform4fv(lineP.c,col);gl.bindVertexArray(dynVao);gl.bindBuffer(gl.ARRAY_BUFFER,dynBuf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(pts),gl.DYNAMIC_DRAW);gl.drawArrays(type,0,pts.length/3)}
function crossPts(p,s=.016){return[p[0]-s,p[1],p[2],p[0]+s,p[1],p[2],p[0],p[1]-s,p[2],p[0],p[1]+s,p[2],p[0],p[1],p[2]-s,p[0],p[1],p[2]+s]}
lineP.c=gl.getUniformLocation(lineP,'c');lineP.m=gl.getUniformLocation(lineP,'m');fillP.m=gl.getUniformLocation(fillP,'m');

let urdf=null,manifest=null,leaderUrdf=null,leaderManifest=null,state=null,ready=false;
let leaderLocal=[3.6,-0.1,-0.2,1.4,-1.7,1.8,0.1];
let sliderTimer=null;

async function boot(){
  manifest=await(await fetch('/api/urdf_manifest')).json();
  urdf=new window.RebotUrdfRobot.Renderer(gl);
  const pFollower=urdf.load(manifest,async id=>await(await fetch('/api/stl/'+encodeURIComponent(id))).arrayBuffer());
  let pLeader=Promise.resolve();
  try{
    const lr=await fetch('/api/leader_urdf_manifest');
    if(lr.ok){
      leaderManifest=await lr.json();
      leaderUrdf=new window.RebotUrdfRobot.Renderer(gl);
      pLeader=leaderUrdf.load(leaderManifest,async id=>await(await fetch('/api/leader_stl/'+encodeURIComponent(id))).arrayBuffer());
    }
  }catch(_e){}
  await Promise.all([pFollower,pLeader]);
  const triTotal=(urdf.triangles||0)+(leaderUrdf?leaderUrdf.triangles||0:0);
  document.getElementById('urdfVal').textContent=leaderManifest
    ?`从臂 ${manifest.link_count}/${manifest.visual_count} · 主臂 ${leaderManifest.link_count}/${leaderManifest.visual_count}`
    :`${manifest.link_count} / ${manifest.visual_count}`;
  document.getElementById('triVal').textContent=String(Math.round(triTotal/1000))+'k';
  ready=true;
}
function resize(){const r=canvas.parentElement.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1),w=Math.max(2,Math.floor(r.width*d)),h=Math.max(2,Math.floor(r.height*d));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}}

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
    if(leaderUrdf&&state.leader_link_poses){
      leaderUrdf.render(mvp,state.leader_link_poses);
    }
    gl.useProgram(lineP);gl.uniformMatrix4fv(lineP.m,false,mvp);
    if(state.leader_base_pos){
      const lb=state.leader_base_pos;
      drawDynLines(circlePts(.09,.002,64,lb[0],lb[1]),[.3,.85,1,.85],gl.LINES);
    }
    if(state.z_floor_m!=null&&state.tcp_meas_pos){
      const rRing=Math.max(.12,Math.hypot(state.tcp_meas_pos[0],state.tcp_meas_pos[1]));
      drawDynLines(circlePts(Math.min(.62,rRing),state.z_floor_m,64),[1,.55,.12,.9],gl.LINES);
    }
    if(state.tcp_target_pos){
      drawDynLines(crossPts(state.tcp_target_pos,.018),[0,.9,1,1],gl.LINES);
    }
    if(state.tip_target_pos&&state.tcp_target_pos){
      const p=state.tcp_target_pos,q=state.tip_target_pos;
      drawDynLines([p[0],p[1],p[2],q[0],q[1],q[2]],[0,.85,1,1],gl.LINES);
      drawDynLines(crossPts(q,.010),[0,.95,1,1],gl.LINES);
    }
    if(state.tcp_meas_pos){
      drawDynLines(crossPts(state.tcp_meas_pos,.016),[.2,1,.4,1],gl.LINES);
    }
  }
  gl.bindVertexArray(null);requestAnimationFrame(render);
}

function onSliderInput(idx,val){
  leaderLocal[idx]=parseFloat(val);
  if(sliderTimer)clearTimeout(sliderTimer);
  sliderTimer=setTimeout(()=>{ctl('set_leader',{leader_deg:leaderLocal.slice()});},15);
}

async function poll(){
  try{
    const r=await fetch('/api/state');
    state=await r.json();
    const mb=document.getElementById('modeBadge');
    mb.textContent=state.live_leader?'LIVE USB + C++':'SIM C++ 500Hz';
    mb.className='pill '+(state.live_leader?'warn':'ok');
    const pill=document.getElementById('statePill');
    pill.textContent=state.state||'--';
    pill.className='pill '+({ACTIVE:'ok',ALIGNING:'warn',FAULT_HOLD:'bad',ESTOP_HOLD:'bad',DISARMED:''}[state.state]||'');
    document.getElementById('fpsPill').textContent=(state.loop_hz||0).toFixed(1)+' Hz';
    const ov=Number(state.overruns||0),gil=Number(state.gil_acquires||0);
    const rtP=document.getElementById('rtPill');
    rtP.textContent=`overruns:${ov} GIL:${gil}`;
    rtP.className='pill '+(ov===0&&gil===0?'ok':'warn');

    if(Array.isArray(state.leader_deg)&&state.leader_deg.length===7){
      const anyActive=document.activeElement&&document.activeElement.id&&document.activeElement.id.startsWith('jslider_');
      if(!anyActive){
        leaderLocal=state.leader_deg.slice();
        for(let i=0;i<7;i++){
          const sl=document.getElementById('jslider_'+i);
          if(sl)sl.value=String(Number(state.leader_deg[i]).toFixed(1));
        }
      }
      for(let i=0;i<6;i++){
        const el=document.getElementById('jval_'+i);
        if(!el)continue;
        const ld=Number(state.leader_deg[i]).toFixed(1);
        const mp=state.q_map_deg?Number(state.q_map_deg[i]).toFixed(1):'--';
        const ms=state.q_meas_deg?Number(state.q_meas_deg[i]).toFixed(1):'--';
        el.textContent=`主:${ld}° → 目:${mp}° | 实:${ms}°`;
      }
      const gEl=document.getElementById('jval_6');
      if(gEl){
        const gd=Number(state.leader_deg[6]).toFixed(1);
        const gr=Number(state.grip_target_rad||0).toFixed(2);
        const gm=Number(state.grip_pos_rad||0).toFixed(2);
        gEl.textContent=`扳机:${gd}° → 目:${gr} | 实:${gm} rad`;
      }
    }

    if(state.vel_scale!=null){
      const vr=document.getElementById('velRng');
      if(document.activeElement!==vr){vr.value=String(state.vel_scale);document.getElementById('velLab').textContent=Number(state.vel_scale).toFixed(2);}
    }
    if(state.min_chunk_duration_s!=null){
      const dr=document.getElementById('durRng');
      if(document.activeElement!==dr){dr.value=String(state.min_chunk_duration_s);document.getElementById('durLab').textContent=Number(state.min_chunk_duration_s).toFixed(2)+' s';}
    }
    if(state.j1_zero_mode){
      const sel=document.getElementById('j1ZeroSel');
      if(document.activeElement!==sel)sel.value=state.j1_zero_mode;
    }

    document.getElementById('rtStatsVal').textContent=`${state.rt_ticks||0} / ${ov} / ${gil}`;
    const sw=state.swaps||[0,0];
    document.getElementById('swapsVal').textContent=`${sw[0]} / ${sw[1]}`;
    document.getElementById('planMsVal').textContent=`${Number(state.plan_ms||0).toFixed(2)} / ${Number(state.validate_ms||0).toFixed(2)} ms`;
    document.getElementById('errVal').textContent=`${Number(state.align_err_deg||0).toFixed(2)}°`;
    if(state.tcp_meas_pos){
      const p=state.tcp_meas_pos.map(x=>(x*1000).toFixed(0)).join(', ');
      document.getElementById('tcpVal').textContent=`${p} mm | ${Number(state.tilt_deg||0).toFixed(1)}°`;
    }
    if(Array.isArray(state.gravity_nm)){
      document.getElementById('tauVal').textContent=state.gravity_nm.map(x=>Number(x).toFixed(2)).join(', ');
    }
    document.getElementById('gripVal').textContent=`${Number(state.grip_pos_rad||0).toFixed(2)} rad (${Number(state.gripper_open_mm||0).toFixed(1)} mm) · ${Number(state.gripper_move_tau_nm||1.0).toFixed(1)}/${Number(state.gripper_hold_tau_nm||0.7).toFixed(1)} N·m`;
    const viol=(state.violations&&state.violations.length)?' ['+state.violations.join(',')+']':'';
    document.getElementById('reasonVal').textContent=(state.reason||'--')+viol;

    const bn=document.getElementById('banner');
    if(state.warning){bn.textContent=state.warning;bn.style.display='block'}else bn.style.display='none';
  }catch(e){}
  setTimeout(poll,65);
}

async function ctl(action,extra){
  try{
    const r=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json','X-Token':TOKEN},body:JSON.stringify(Object.assign({action},extra||{}))});
    const obj=await r.json();
    if(!r.ok){
      const bn=document.getElementById('banner');
      bn.textContent=obj.error||('HTTP '+r.status);bn.style.display='block';
    }
  }catch(e){
    const bn=document.getElementById('banner');
    bn.textContent=String(e);bn.style.display='block';
  }
}

boot().catch(e=>{
  const bn=document.getElementById('banner');
  bn.textContent='URDF/STL 加载失败: '+e;bn.style.display='block';
});
poll();
requestAnimationFrame(render);
