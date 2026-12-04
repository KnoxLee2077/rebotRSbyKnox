// Shared binary-STL URDF robot renderer for scene_3d/hand_servo (20261202-03).
// Global namespace: window.RebotUrdfRobot.
(function(){
'use strict';
function mul4(a,b){const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o}
function poseMat(xyzq){const[x,y,z,qx,qy,qz,qw]=xyzq;const n=Math.hypot(qx,qy,qz,qw)||1,X=qx/n,Y=qy/n,Z=qz/n,W=qw/n;const xx=X*X,yy=Y*Y,zz=Z*Z,xy=X*Y,xz=X*Z,yz=Y*Z,wx=W*X,wy=W*Y,wz=W*Z;return new Float32Array([
1-2*(yy+zz),2*(xy+wz),2*(xz-wy),0, 2*(xy-wz),1-2*(xx+zz),2*(yz+wx),0, 2*(xz+wy),2*(yz-wx),1-2*(xx+yy),0, x,y,z,1])}
function originMat(rows){const m=rows&&rows.length===4?rows:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];return new Float32Array([m[0][0],m[1][0],m[2][0],0,m[0][1],m[1][1],m[2][1],0,m[0][2],m[1][2],m[2][2],0,m[0][3],m[1][3],m[2][3],1])}
function normalMat3(m){// adequate for rigid transforms: upper 3x3 in column-major vec3 rows
 return new Float32Array([m[0],m[1],m[2],m[4],m[5],m[6],m[8],m[9],m[10]])}
function parseBinaryStl(buf){const dv=new DataView(buf);if(buf.byteLength<84)return null;const n=dv.getUint32(80,true);if(84+n*50!==buf.byteLength)return null;const out=new Float32Array(n*9*2);let o=0;for(let i=0;i<n;i++){let b=84+i*50;const nx=dv.getFloat32(b,true),ny=dv.getFloat32(b+4,true),nz=dv.getFloat32(b+8,true);b+=12;for(let v=0;v<3;v++){out[o++]=dv.getFloat32(b,true);out[o++]=dv.getFloat32(b+4,true);out[o++]=dv.getFloat32(b+8,true);out[o++]=nx;out[o++]=ny;out[o++]=nz;b+=12}}return out}
function compile(gl,type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s}
function program(gl){const vs=`#version 300 es
layout(location=0)in vec3 a_pos;layout(location=1)in vec3 a_nrm;uniform mat4 u_mvp;uniform mat4 u_model;uniform mat3 u_nmat;out vec3 v_pos;out vec3 v_nrm;void main(){vec4 w=u_model*vec4(a_pos,1.0);v_pos=w.xyz;v_nrm=normalize(u_nmat*a_nrm);gl_Position=u_mvp*w;}`;
const fs=`#version 300 es
precision mediump float;in vec3 v_pos;in vec3 v_nrm;uniform vec4 u_color;out vec4 o;void main(){vec3 n=normalize(v_nrm);if(!gl_FrontFacing)n=-n;vec3 L=normalize(vec3(-0.38,-0.48,0.79));vec3 V=normalize(vec3(0.45,-0.55,0.70));vec3 H=normalize(L+V);float dif=max(dot(n,L),0.0);float spec=pow(max(dot(n,H),0.0),38.0);float hemi=0.40+0.28*max(n.z,0.0);vec3 c=u_color.rgb*(hemi+0.58*dif)+vec3(0.20)*spec;o=vec4(c,u_color.a);}`;
const p=gl.createProgram();gl.attachShader(p,compile(gl,gl.VERTEX_SHADER,vs));gl.attachShader(p,compile(gl,gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));return p}
class Renderer{
 constructor(gl){this.gl=gl;this.prog=program(gl);this.u={mvp:gl.getUniformLocation(this.prog,'u_mvp'),model:gl.getUniformLocation(this.prog,'u_model'),nmat:gl.getUniformLocation(this.prog,'u_nmat'),color:gl.getUniformLocation(this.prog,'u_color')};this.meshes=new Map();this.manifest=null;this.triangles=0}
 async load(manifest,fetchBytes){this.manifest=manifest;const ids=[];for(const l of manifest.links)for(const v of l.visuals)if(!ids.includes(v.mesh_id))ids.push(v.mesh_id);await Promise.all(ids.map(async id=>{const buf=await fetchBytes(id);const arr=parseBinaryStl(buf);if(!arr)throw new Error('bad binary STL '+id);const gl=this.gl,vao=gl.createVertexArray(),vbo=gl.createBuffer();gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,vbo);gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.FLOAT,false,24,12);gl.bindVertexArray(null);this.meshes.set(id,{vao,vbo,count:arr.length/6});this.triangles+=arr.length/18}))}
 render(mvp,linkPoses){if(!this.manifest)return;const gl=this.gl;gl.useProgram(this.prog);gl.uniformMatrix4fv(this.u.mvp,false,mvp);gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.disable(gl.CULL_FACE);for(const link of this.manifest.links){const pose=linkPoses&&linkPoses[link.name];if(!pose)continue;const pm=poseMat(pose);for(const vis of link.visuals){const mm=this.meshes.get(vis.mesh_id);if(!mm)continue;const model=mul4(pm,originMat(vis.origin_mat4));gl.uniformMatrix4fv(this.u.model,false,model);gl.uniformMatrix3fv(this.u.nmat,false,normalMat3(model));const c=vis.rgba||[0.7,0.7,0.7,1];gl.uniform4f(this.u.color,c[0],c[1],c[2],c.length>3?c[3]:1);gl.bindVertexArray(mm.vao);gl.drawArrays(gl.TRIANGLES,0,mm.count)}}gl.bindVertexArray(null)}
}
window.RebotUrdfRobot={Renderer,parseBinaryStl,poseMat,originMat,mul4};
})();
