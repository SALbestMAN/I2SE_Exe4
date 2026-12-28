// The car: body, wheels and the camera box on the roof. The wheels come from assets/wheels.glb (see CREDITS.md).
import * as THREE from 'three';import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
const pchip=K=>{const n=K.length,d=[],m=[];for(let i=0;i<n-1;i++)d.push((K[i+1][1]-K[i][1])/(K[i+1][0]-K[i][0]));m[0]=d[0];m[n-1]=d[n-2];for(let i=1;i<n-1;i++)m[i]=d[i-1]*d[i]<=0?0:2/(1/d[i-1]+1/d[i]);return x=>{if(x<=K[0][0])return K[0][1];if(x>=K[n-1][0])return K[n-1][1];let i=0;while(x>K[i+1][0])i++;const h=K[i+1][0]-K[i][0],t=(x-K[i][0])/h,a=t*t,b=a*t;return(2*b-3*a+1)*K[i][1]+(b-2*a+t)*h*m[i]+(3*a-2*b)*K[i+1][1]+(b-a)*h*m[i+1]}};
const Zf=2.2,Zr=-2.2,wz=1.36,WR=.40,AR=.485,WY=.40;
const W=pchip([[Zr,.90],[-1.7,.965],[-.5,.98],[.8,.98],[1.6,.955],[Zf,.86]]),HB=pchip([[Zr,1.08],[-1,1.1],[.4,1.05],[1.1,1.03],[1.7,.97],[Zf,.84]]),HR=pchip([[Zr,1.12],[-2.08,1.26],[-1.72,1.60],[-1.2,1.70],[-.4,1.745],[.15,1.70],[.45,1.56],[1.05,1.10],[1.3,1.06],[1.75,1.0],[Zf,.86]]),HS=pchip([[Zr,.40],[-1.8,.30],[0,.27],[1.8,.29],[Zf,.36]]);
function shell(){const NZ=230,NC=22,NP=70,pos=[],hh=[],ix=[];const rings=[];const rad=.26;const prof=z=>{const w=W(z),b=HB(z),r=Math.max(HR(z),b),s=HS(z),g=r-b,G=Math.min(1,g/.55);const P=[[.86,s],[.95,s+.07],[.995,s+.26],[1,.66],[.975,b-.12],[.93,b-.01],[.90-.035*G,b+.05*G+.012],[.84-.045*G,b+.50*g+.02],[.74-.055*G,b+.86*g+.035],[.56-.02*G,b+.97*g+.045],[.3,r+.058],[0,r+.064]].map(p=>new THREE.Vector3(p[0]*w,p[1],0));const a=new THREE.CatmullRomCurve3(P,false,'centripetal').getPoints(NP-1);a.unshift(new THREE.Vector3(0,s,0));return a};
 const add=(z,k,zz)=>{const p=prof(z),c=.62,a=[];p.forEach((q,i)=>{let x=q.x,y=q.y;for(const w of[wz,-wz]){const d=Math.hypot(zz-w,y-WY);x+=.045*Math.exp(-(((d-AR-.02)/.1)**2))*(y<1?1:0)*(i<2?0:1)}a.push([x*k,c+(y-c)*k,zz,HB(z),HR(z)])});rings.push(a)};
 for(let i=6;i>=1;i--)add(Zr+rad,(1-rad/.95)*(1-(i/6)**1)+0.0001,Zr-.035*(i/6));
 for(let i=0;i<=NC;i++){const t=i/NC*Math.PI/2;add(Zr+rad*Math.min(1,(1-Math.cos(t))),1-rad/.95*(1-Math.sin(t)),Zr+rad*(1-Math.cos(t)))}
 for(let i=1;i<NZ;i++){const z=Zr+rad+(Zf-Zr-2*rad)*i/NZ;add(z,1,z)}
 for(let i=NC;i>=0;i--){const t=i/NC*Math.PI/2;add(Zf-rad*(1-Math.cos(t)),1-rad/.95*(1-Math.sin(t)),Zf-rad*(1-Math.cos(t)))}
 for(let i=1;i<=6;i++)add(Zf,(1-rad/.95)*(1-i/6)+.0001,Zf+.035*(i/6));
 const n=NP*2+1;for(const a of rings){for(let i=0;i<=NP;i++)pos.push(a[i][0],a[i][1],a[i][2]),hh.push(a[i][3],a[i][4]);for(let i=NP-1;i>=0;i--)pos.push(-a[i][0],a[i][1],a[i][2]),hh.push(a[i][3],a[i][4])}
 for(let j=0;j<rings.length-1;j++)for(let i=0;i<n-1;i++){const a=j*n+i,b=a+n;ix.push(a,a+1,b,a+1,b+1,b)}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('hh',new THREE.Float32BufferAttribute(hh,2));g.setIndex(ix);g.computeVertexNormals();return g}
export function suv(wheels,o){const car=new THREE.Group();const std=q=>new THREE.MeshStandardMaterial(q);const add=(g,m,x,y,z,p=car)=>{const q=new THREE.Mesh(g,m);q.position.set(x,y,z);q.castShadow=q.receiveShadow=true;p.add(q);return q};
 const paint=new THREE.MeshPhysicalMaterial({color:o.paint||'#ffc107',metalness:.08,roughness:.34,clearcoat:1,clearcoatRoughness:.03,side:2});
 paint.onBeforeCompile=s=>{s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nattribute vec2 hh;varying vec2 vH;varying vec3 vO,vON;').replace('#include <begin_vertex>','#include <begin_vertex>\nvH=hh;vO=position;vON=normal;');
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec2 vH;varying vec3 vO,vON;float mR=-1.,mM=-1.;vec3 mE=vec3(0.);float gCoat=1.;
float rb(vec2 p,vec2 b,float r){vec2 d=abs(p)-b+r;return length(max(d,0.))+min(max(d.x,d.y),0.)-r;}
float aa(float d){float w=fwidth(d);return 1.-smoothstep(-w,w,d);}
float ln(float d,float w){return 1.-smoothstep(w,w+max(fwidth(d),.002),abs(d));}`)
  .replace('#include <map_fragment>',`vec3 p=vO;vec3 n=normalize(vON);float ax=abs(p.x);float hb=vH.x,hr=vH.y;
for(int i=0;i<2;i++){float z0=i==0?${wz}:-${wz};if(length(vec2(p.z-z0,p.y-${WY}))<${AR}&&ax>.45)discard;if(abs(p.z-z0)<${AR}&&p.y<${WY}&&ax>.45)discard;}
float glass=0.,blk=0.;float side=smoothstep(.55,.62,abs(n.x));
float sw=max(max(hb+.055-p.y,p.y-(hr-.105)),max(p.z-.86,-1.78-p.z));float sideW=aa(sw)*side;
float cp=1.-aa(abs(p.z+1.19+.12*(p.y-1.3))-.05);glass=sideW*cp;blk=max(blk,sideW*ln(p.z+.29,.045));
float gasket=aa(sw-.018)*side*(1.-sideW);blk=max(blk,gasket);
float fw=max(max(ax-(.80-.16*smoothstep(1.1,1.7,p.y)),p.y-(hr+.2)),max(p.z-.98,.24-p.z));float front=step(.2,n.z)*step(1.09,p.y);float wsh=aa(fw)*front*(1.-side);glass=max(glass,wsh);
float rw=max(ax-.66,max(1.21-p.y,p.y-1.60));float rear=step(n.z,-.2);glass=max(glass,aa(rw)*rear*step(p.z,-1.5)*(1.-side));
float body=1.-max(glass,blk);
float sd=smoothstep(.5,.6,abs(n.x));float seam=0.;float inD=step(.42,p.y)*step(p.y,hb+.03);
float dF=length(vec2(p.z-${wz},p.y-${WY}))-.60;float dR=length(vec2(p.z+${wz},p.y-${WY}))-.60;
seam=max(seam,ln(p.z-.72,.005)*inD*step(0.,dF));seam=max(seam,ln(p.z+.29,.005)*inD);seam=max(seam,ln(p.z+1.16,.005)*inD*step(0.,dR));seam=max(seam,ln(dR,.005)*inD*step(-1.16,p.z)*step(.42,p.y));seam=max(seam,ln(p.y-.42,.005)*step(-.88,p.z)*step(p.z,.72));seam*=sd;
float hood=(1.-sd)*step(1.,p.z);seam=max(seam,ln(ax-(.76-.1*smoothstep(1.2,2.1,p.z)),.005)*hood*step(p.z,1.93)*step(.86,p.y));seam=max(seam,ln(p.z-1.93,.005)*step(ax,.67)*step(.8,p.y));
float tg=step(p.z,-1.7);seam=max(seam,ln(ax-.70,.005)*tg*step(.62,p.y)*(1.-side));seam=max(seam,ln(p.y-.62,.005)*step(p.z,-2.)*step(ax,.7));
float clad=aa(p.y-(.40+.0*p.z));clad=max(clad,aa(min(length(vec2(p.z-${wz},p.y-${WY})),length(vec2(p.z+${wz},p.y-${WY})))-.525)*step(.7,ax));clad=max(clad,aa(p.y-.47)*step(1.95,abs(p.z)));
float hl=rb(vec2(ax-.62+.0*p.z,p.y-.80-.10*(ax-.62)),vec2(.17,.062),.05);float hlm=aa(hl)*step(1.6,p.z);
float gr=rb(vec2(p.x,p.y-.665),vec2(.40,.048),.04);float grm=aa(gr)*step(1.9,p.z);float lo=rb(vec2(p.x,p.y-.50),vec2(.60,.045),.04);grm=max(grm,aa(lo)*step(1.9,p.z));
float tl=rb(vec2(ax-.70,p.y-.98),vec2(.17,.055),.05);float tlm=aa(tl)*step(p.z,-1.75);float tb=aa(rb(vec2(p.x,p.y-.98),vec2(.62,.012),.01))*step(p.z,-1.9);
diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.004,.005,.008),max(glass,blk));mR=mix(.34,.04,glass);mR=mix(mR,.4,blk);
diffuseColor.rgb*=1.-.93*seam*body;
diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.018),clad);mR=mix(mR,.62,clad);gCoat=1.-clad*.92;
float bars=.5+.5*sin(p.y*210.);diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.01+.05*bars),grm);mR=mix(mR,.3,grm);
diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.03),hlm);mR=mix(mR,.05,hlm);
float led=max(aa(length(vec2(ax-.55,p.y-.795))-.036),aa(length(vec2(ax-.68,p.y-.808))-.036));led=max(led,.35*aa(abs(hl+.012)-.006));mE+=vec3(.86,.93,1.)*led*hlm*${(o.hl??16).toFixed(1)};mE+=vec3(.86,.93,1.)*.12*hlm;
diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.12,.0,.0),max(tlm,tb));mR=mix(mR,.08,tlm);float ti=aa(abs(tl+.022)-.010);mE+=vec3(1.,.035,.02)*(tlm*2.2+tb*7.+ti*tlm*14.);`)
  .replace('#include <roughnessmap_fragment>','float roughnessFactor=mR<0.?roughness:mR;').replace('#include <metalnessmap_fragment>','float metalnessFactor=metalness;').replace('#include <emissivemap_fragment>','totalEmissiveRadiance+=mE;').replace('#include <lights_physical_fragment>','#include <lights_physical_fragment>\nmaterial.clearcoat*=gCoat;')};
 const b=add(shell(),paint,0,0,0);b.customDepthMaterial=undefined;
 const blk=std({color:'#060608',roughness:.8,side:2}),trim=std({color:'#0d0e11',roughness:.45,metalness:.3}),chrome=std({color:'#c8ccd2',roughness:.18,metalness:1});
 add(new RoundedBoxGeometry(.95,.45,3.6,2,.05),blk,0,.55,0);for(const z of[wz,-wz])for(const x of[-1,1]){const c=add(new THREE.CylinderGeometry(AR+.005,AR+.005,.4,48,1,true),blk,x*.72,WY,z);c.rotation.z=Math.PI/2;const l=add(new THREE.TorusGeometry(AR+.004,.02,10,60,Math.PI),trim,x*(W(z)+.022),WY,z);l.rotation.y=Math.PI/2}
 
 for(const x of[-1,1]){const m=add(new RoundedBoxGeometry(.24,.17,.13,5,.06),paint2(o),x*1.09,1.2,.66);m.rotation.y=-x*.12;add(new RoundedBoxGeometry(.12,.04,.08,2,.015),trim,x*.96,1.13,.66);add(new THREE.PlaneGeometry(.19,.12),chrome,x*1.09,1.2,.592).rotation.y=Math.PI;for(const z of[.0-.1,-.95]){add(new RoundedBoxGeometry(.035,.035,.24,4,.015),paint2(o),x*(W(z)+.012),.96,z)}
  chrome.side=2}
 // wheels
 for(const[w,x,z]of wheels){const g=new THREE.Group();g.position.set(x,WY,z);g.add(w);g.rotation.order='YXZ';g.rotation.y=z>0?(o.steer||0):0;(car.userData.spin??=[]).push(g);car.add(g)}
 {const c=document.createElement('canvas');c.width=512;c.height=150;const k=c.getContext('2d');k.fillStyle='#d9d8d0';k.fillRect(0,0,512,150);k.strokeStyle='#15171b';k.lineWidth=8;k.strokeRect(8,8,496,134);k.fillStyle='#15171b';k.font='800 112px "DejaVu Sans Condensed",sans-serif';k.textAlign='center';k.fillText('EX-04',256,115);const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=16;const m=std({map:t,roughness:.5});add(new RoundedBoxGeometry(.6,.2,.03,3,.01),trim,0,.72,-2.24);add(new THREE.PlaneGeometry(.56,.165),m,0,.72,-2.262).rotation.y=Math.PI;add(new THREE.PlaneGeometry(.46,.13),m,0,.585,2.262)}
 // camera box
 const cm=std({color:'#7b7e86',roughness:.38,metalness:.8});const cg=new THREE.Group();cg.position.set(0,1.765,-.38);car.add(cg);add(new RoundedBoxGeometry(1.02,.72,1.72,6,.07),cm,0,.42,-.1,cg);add(new RoundedBoxGeometry(.92,.1,1.5,3,.04),trim,0,.04,-.1,cg);add(new RoundedBoxGeometry(.94,.64,.1,4,.045),trim,0,.42,.77,cg);
 for(let i=0;i<6;i++){add(new RoundedBoxGeometry(.52,.02,.055,2,.008),std({color:'#050506',roughness:.9}),-.12,.782,-.25-.115*i,cg)}for(const x of[-1,1])for(let i=0;i<5;i++)add(new RoundedBoxGeometry(.02,.05,.5,2,.008),std({color:'#0b0c0e',roughness:.9}),x*.512,.28+.085*i,-.5,cg);
 const L=(r1,r2,h,z,m)=>{const q=add(new THREE.CylinderGeometry(r1,r2,h,56),m,.0,.42,z,cg);q.rotation.x=Math.PI/2;return q};L(.31,.33,.34,.92,cm);L(.335,.335,.07,1.1,cm);L(.285,.285,.02,1.135,trim);const gl=add(new THREE.SphereGeometry(.42,40,24,0,6.284,0,.62),new THREE.MeshPhysicalMaterial({color:'#05060d',roughness:.02,metalness:.2,clearcoat:1,iridescence:1,iridescenceIOR:1.9}),0,.42,.81,cg);gl.rotation.x=Math.PI/2;for(const r of[.25,.19])add(new THREE.TorusGeometry(r,.008,8,48),chrome,0,.42,1.146,cg);
 add(new THREE.CylinderGeometry(.045,.05,.16,16),trim,-.34,.84,-.72,cg);add(new THREE.CylinderGeometry(.022,.03,1.35,12),trim,-.34,1.55,-.72,cg);const led=add(new THREE.SphereGeometry(.022,10,8),std({color:'#000',emissive:'#36ff6a',emissiveIntensity:6}),.38,.62,-.966,cg);
 car.userData.eye=new THREE.Vector3(0,2.18,.95);return car}
const paint2=o=>new THREE.MeshPhysicalMaterial({color:o.paint||'#ffc107',metalness:.08,roughness:.34,clearcoat:1,clearcoatRoughness:.03});
export function wheelsFrom(scene){const out=[];scene.updateMatrixWorld(true);for(const[n,x,z]of[['WheelRearL',1,-1],['WheelRearR',-1,-1]]){const q=scene.getObjectByName(n);const e=new THREE.Euler().setFromQuaternion(q.quaternion,'YXZ');if(z>0){e.y=0;q.quaternion.setFromEuler(e)}q.updateMatrixWorld(true);const b=new THREE.Box3().setFromObject(q,true),c=b.getCenter(new THREE.Vector3()),s=b.getSize(new THREE.Vector3());const g=new THREE.Group();q.updateWorldMatrix(true,true);const mm=q.matrixWorld.clone();q.removeFromParent();mm.premultiply(new THREE.Matrix4().makeTranslation(-c.x,-c.y,-c.z));mm.decompose(q.position,q.quaternion,q.scale);g.add(q);const k=WR/(s.y/2);g.scale.set(k*.85,k,k);q.traverse(m=>{if(m.isMesh){m.castShadow=true;if(m.material.name=='Rim1'||m.material.name=='Rim2')m.material=new THREE.MeshStandardMaterial({color:'#d4d8de',metalness:.95,roughness:.22})}});for(const zz of[wz,-wz])out.push([g.clone(),Math.sign(c.x)*.82,zz])}return out}
