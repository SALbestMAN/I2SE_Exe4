// One race: builds the world, follows the simulator (25 messages a second) and shows the numbers.
import {LOOKS,SCALE} from './worlds/index.js';
const $=i=>document.getElementById(i),q=new URLSearchParams(location.search),id=LOOKS[q.get('world')]?q.get('world'):'jade';
const NAMES={jade:'Jade Valley',neon:'Neon District',canyon:'Red Canyon',frost:'Frost Peak',babel:'Babel Sky',sakura:'Sakura Garden'};
const PAINT={yellow:'#ffc107',red:'#c8140e',blue:'#0d4fc4',white:'#eceff1'};
const post=(u,b={})=>fetch('/api/'+u,{method:'POST',body:JSON.stringify(b)}).then(r=>r.json());
const home=(m)=>{if(parent!==window)parent.postMessage(m,location.origin);else location.href='index.html'};
const audio=()=>{try{return parent.gameAudio}catch{return null}};
const W=LOOKS[id];document.documentElement.style.setProperty('--ac',W.accent);
$('lname').textContent=$('wname').textContent=NAMES[id];$('lpic').src=`img/wide_${id}.jpg`;
let manual=q.get('drive')==='you',view='chase',eye=false,low=q.get('quality')==='light',game;
const say=async(p,t)=>{$('lbar').style.width=p*100+'%';if(t)$('ltext').textContent=t;await new Promise(r=>setTimeout(r,30))};
// ---------------------------------------------------------------- start
const fail=e=>{console.error(e);$('ltext').textContent='The world could not be opened: '+(e.message||e);$('lbar').style.width='0'};
(async()=>{
 const info=await(await fetch('/api/worlds')).json(),T=info.worlds[id];globalThis.TRACK=T.points.map(p=>[p[0]*SCALE,p[1]*SCALE]);
 let set={};try{set=JSON.parse(q.get('set')||'{}')}catch{}
 const st=await post('load',{world:id,manual,settings:set});if(st.error)throw new Error(st.error);
 const E=await import('./engine.js');E.Q.high=!low;E.Q.trees=E.Q.grass=low?.4:1;E.setSeed(11);const L={...W};if(L.sun)L.sun={...L.sun,dir:E.V(...L.sun.dir)};
 const m=await import(`./worlds/${id}.js`);game=await E.createWorld(L,m[id],{box:$('view'),paint:PAINT[q.get('paint')]||PAINT.yellow},say);
 drawMap(T.points);dial();listen();resize();run()})().catch(fail);
// ---------------------------------------------------------------- the messages of the simulator, played 60 ms late so that the movement is smooth
const buf=[];let last=null,dist=0,fresh=false;
function listen(){const es=new EventSource('/api/stream');es.onmessage=e=>{const s=JSON.parse(e.data);if(s.world!==id&&s.phase!=='idle')return;const now=performance.now();if(last&&last.phase!=='race'&&s.phase==='race')flash('GO','go');last=s;if(s.x===undefined)return;const p=buf[buf.length-1];
 const jump=p&&Math.hypot(s.x-p.s.x,s.y-p.s.y)>.12;if(jump)buf.length=0;buf.push({t:now,s});while(buf.length>12)buf.shift();fresh=true;show(s)};es.onerror=()=>{if(es.readyState===2)setTimeout(listen,1000)}}
const mix=(a,b,k)=>a+(b-a)*k,ang=(a,b,k)=>a+Math.atan2(Math.sin(b-a),Math.cos(b-a))*k;let clockT=null;
function pose(dt){if(!buf.length)return null;const n=buf.length,newest=buf[n-1];
 // our own clock runs in simulator steps (40 ms each) and is pulled gently behind the newest message
 const want=newest.s.seq-(manual?1.05:1.6)+Math.min(1.2,(performance.now()-newest.t)/40);if(clockT===null||Math.abs(want-clockT)>8)clockT=want;clockT+=dt*25+(want-clockT-dt*25)*Math.min(1,dt*4);
 let i=n-1;while(i>0&&buf[i-1].s.seq>=clockT)i--;const b=buf[i].s,a=buf[Math.max(0,i-1)].s;const k=b.seq===a.seq?1:Math.min(1,Math.max(0,(clockT-a.seq)/(b.seq-a.seq)));const v=mix(a.v,b.v,k)*SCALE;dist+=v*dt;const yaw=ang(a.yaw,b.yaw,k);
 return{x:mix(a.x,b.x,k)*SCALE,z:mix(a.y,b.y,k)*SCALE,a:Math.PI/2-yaw,v,wheel:mix(a.wheel,b.wheel,k),s:b.pos,out:b.out,dist,line:newest.s.line.map(p=>[p[0]*SCALE,p[1]*SCALE]),fresh,arrows:newest.s.phase!=='finish'}}
// ---------------------------------------------------------------- picture loop with automatic picture size
let t0=performance.now(),tt=0,slow=0,nf=0,acc=0,scale=1,ready=false,cap=1;
function base(){const d=Math.min(devicePixelRatio||1,2),h=innerHeight*d,top=low?800:1080;cap=Math.min(d,d*top/h)}
function resize(){base();game&&game.resize(innerWidth,innerHeight,cap*scale);const s=Math.min(innerWidth/1280,innerHeight/720);for(const e of[$('hud'),$('result')]){e.style.transform=`scale(${s})`;e.style.width=innerWidth/s+'px';e.style.height=innerHeight/s+'px'}}
addEventListener('resize',resize);
function run(){const step=now=>{requestAnimationFrame(step);let dt=Math.min(.2,(now-t0)/1000);t0=now;tt+=dt;const p=pose(dt);if(!p)return;p.hand=manual;const V=last&&last.phase==='finish'?'orbit':eye?'eye':view;try{game.draw(p,V,tt,dt)}catch(e){fail(e);throw e}fresh=false;audio()?.drive(p,last,id);
  if(!ready){if(++nf>3){ready=true;nf=0;acc=0;$('load').classList.add('gone');$('hud').hidden=false;setTimeout(()=>{$('load').hidden=true},700);post('go');audio()?.world(id);window.gameReady=true;window.game=game}return}
  // slower than 48 pictures a second: draw fewer dots. Fast again: draw more.
  acc+=dt;if(++nf>=50){const fps=nf/acc;window.gameFps=fps;if(document.visibilityState==='visible'){if(fps<48&&scale>.5){scale=Math.max(.5,scale*(fps<30?.75:.87));slow=0;resize()}else if(fps>57&&scale<1&&++slow>7){scale=Math.min(1,scale*1.1);slow=0;resize()}}nf=0;acc=0}};requestAnimationFrame(step)}
// ---------------------------------------------------------------- numbers on the screen
const f2=x=>x.toFixed(2),D={};const put=(i,v)=>{if(D[i]!==v){D[i]=v;$(i).textContent=v}};
let seen='',cnt=null,offs=0,laps=0,camWait=false;
function show(s){put('lap','Lap '+(s.lap+1));put('lapT',f2(s.lap_t));put('time',s.t.toFixed(1));put('len',`of ${Math.round(s.len)} s`);$('bar').style.width=Math.min(100,s.t/s.len*100)+'%';put('whT',`Wheel ${Math.round(s.wheel)}%`);$('wh').setAttribute('transform',`rotate(${((s.wheel-50)*2.2).toFixed(1)} 66 66)`);$('arg').setAttribute('transform',`rotate(${((s.wheel-50)*.9).toFixed(1)} 75 112)`);needle(s.speed,s.v);
 const k=Math.min(MP.length-1,Math.max(0,Math.round(s.pos*MP.length)));if(MP.length){$('dot').setAttribute('cx',MP[k][0]);$('dot').setAttribute('cy',MP[k][1])}
 const j=s.times.join();if(j!==seen){seen=j;const b=Math.min(...s.times);$('times').innerHTML=s.times.map((t,i)=>[t,i]).slice(-3).map(([t,i])=>`<li class="${t===b?'ac':''}"><span>Lap ${i+1}</span><span>${f2(t)}</span></li>`).join('')}
 if(s.lap>laps){laps=s.lap;const t=s.times[laps-1];flash(f2(t)+' s',t===Math.min(...s.times)&&laps>1?'best':'lap')}if(s.lap<laps)laps=s.lap;
 if(s.off>offs&&s.phase==='race'){flash('Off the road','off')}offs=s.off;
 if(s.phase==='countdown'){if(s.count!==cnt&&s.count>0){cnt=s.count;flash(String(cnt),'count')}}else cnt=null;
 if(s.manual!==manual||!D.k){manual=s.manual;D.k=1;keysText()}
 $('paused').hidden=!s.paused;if(s.phase==='finish'&&$('result').hidden)result(s);if(s.phase!=='finish'&&!$('result').hidden){$('result').hidden=true;$('hud').hidden=false}
 if(!eye&&!camWait&&s.phase!=='finish'&&s.seq%2===0){camWait=true;const im=new Image();im.onload=()=>{$('cam').src=im.src;camWait=false};im.onerror=()=>{camWait=false};im.src='/api/camera.jpg?'+s.seq}}
let ft;function flash(t,kind){const b=$('big');b.textContent=t;b.className='';void b.offsetWidth;b.className='on '+kind;clearTimeout(ft);ft=setTimeout(()=>{b.className=''},kind==='off'?900:1100);audio()?.event(kind)}
function keysText(){$('keys').innerHTML=manual?'<b>W A S D</b> drive <b>M</b> let the car drive <b>Space</b> pause <b>R</b> restart':'<b>Space</b> pause <b>R</b> restart <b>M</b> drive yourself'}
let MP=[];function drawMap(P){const xs=P.map(p=>p[0]),ys=P.map(p=>p[1]),a=Math.min(...xs),b=Math.max(...xs),c=Math.min(...ys),d=Math.max(...ys),k=Math.min(138/(b-a),92/(d-c));MP=P.map(p=>[(p[0]-(a+b)/2)*k+85,(p[1]-(c+d)/2)*k+62]);$('mp').setAttribute('d','M'+MP.map(p=>p.map(v=>v.toFixed(1)).join(' ')).join('L')+'Z')}
const pt=(a,r)=>[118+r*Math.cos(a*Math.PI/180),118+r*Math.sin(a*Math.PI/180)],A=v=>135+2.7*v,arc=(v0,v1,r)=>{const a=pt(A(v0),r),b=pt(A(v1),r);return`M${a[0].toFixed(1)} ${a[1].toFixed(1)}A${r} ${r} 0 ${(v1-v0)*2.7>180?1:0} 1 ${b[0].toFixed(1)} ${b[1].toFixed(1)}`};
function dial(){let s=`<svg width="236" height="236" viewBox="0 0 236 236" role="img" aria-label="Speed"><circle cx="118" cy="118" r="116" fill="#0d1117" fill-opacity=".86"></circle><path d="${arc(0,100,104)}" fill="none" stroke="#3a4350" stroke-width="10"></path><path id="dA" class="acs" fill="none" stroke-width="10"></path><path d="${arc(88,100,95)}" fill="none" stroke="#ff4a2a" stroke-width="4"></path>`;for(let v=0;v<=100;v+=5){const g=v%20==0,a=pt(A(v),92),b=pt(A(v),g?80:86);s+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#f4f6f8" stroke-width="${g?3:1.5}"></line>`;if(g){const c=pt(A(v),66);s+=`<text x="${c[0]}" y="${c[1]+5}" class="tk">${v}</text>`}}$('dial').innerHTML=s+'<line id="dN" stroke="#ff4a2a" stroke-width="5" stroke-linecap="round"></line><text x="118" y="139" class="sp"><tspan id="dV">0</tspan><tspan font-size="30">%</tspan></text><text id="dM" x="118" y="197" class="ms">0.00 m/s</text></svg>'}
let nd=0;function needle(sp,v){if(!$('dN'))return;nd+=(sp-nd)*.55;const x=Math.max(.5,Math.min(100,nd)),a=pt(A(x),98),b=pt(A(x),78),n=$('dN');n.setAttribute('x1',b[0]);n.setAttribute('y1',b[1]);n.setAttribute('x2',a[0]);n.setAttribute('y2',a[1]);$('dA').setAttribute('d',arc(0,x,104));$('dV').textContent=Math.round(sp);$('dM').textContent=f2(v)+' m/s'}
function result(s){const r=s.result,b=r.best,ts=r.times,lo=ts.length?Math.min(...ts)*.9:0,hi=ts.length?Math.max(...ts)*1.02:1;const rows=(ts.length>8?ts.slice(-8):ts).map((t,i)=>{const n=i+1+Math.max(0,ts.length-8);return`<li><span>Lap ${n}</span><span class="tr"><i style="width:${((t-lo)/(hi-lo)*100).toFixed(0)}%" class="${t===b?'bs':''}"></i></span><span class="${t===b?'ac':''}">${f2(t)} s</span></li>`}).join('');
 $('hud').hidden=true;const e=$('result');e.hidden=false;e.innerHTML=`<div class="panel"><div><p class="ac who">${NAMES[id]}, ${r.manual?'you drove':'the car drove'}</p><h1>${r.laps} lap${r.laps===1?'':'s'}</h1><p>in ${Math.round(s.len)} seconds, ${r.off} time${r.off===1?'':'s'} off the road</p></div><ul>${rows||'<li class="none">No full lap this time.</li>'}</ul><div class="two"><div><b>${b?f2(b)+' s':'none'}</b><span>Best lap</span></div><div><b>${f2(r.speed)} m/s</b><span>Average speed</span></div></div>${r.saved?`<p class="sv">Saved in <span>${r.saved}</span>: camera video, video with the driving line, and the commands as CSV.</p>`:''}<nav><button type="button" class="main" data-a="again">Race again</button><button type="button" data-a="worlds">Other world</button><button type="button" data-a="menu">Menu</button></nav></div>`;resize();e.querySelector('.main').focus();audio()?.event('finish')}
$('result').onclick=e=>{const a=e.target.dataset.a;if(!a)return;audio()?.event('click');if(a==='again'){laps=offs=0;seen='x';post('go')}else home({go:a})};
// ---------------------------------------------------------------- keys and buttons
const setEye=v=>{eye=v;$('bEye').setAttribute('aria-pressed',v);$('eyeBox').hidden=$('arrow').hidden=!v;$('pip').hidden=$('keys').hidden=v;audio()?.event('click')};
const nextCam=()=>{const L=['chase','close','high'];if(eye)setEye(false);else view=L[(L.indexOf(view)+1)%3];audio()?.event('click')};
const held=new Set();const MAP={KeyW:'w',ArrowUp:'w',KeyS:'s',ArrowDown:'s',KeyA:'a',ArrowLeft:'a',KeyD:'d',ArrowRight:'d',KeyX:'x'};const send=()=>post('keys',{keys:[...held]});
const over=()=>last&&last.phase==='finish';
addEventListener('keydown',e=>{if(e.metaKey||e.ctrlKey||e.altKey)return;const m=MAP[e.code];if(m&&manual&&!over()){e.preventDefault();if(!held.has(m)){held.add(m);send()}return}if(e.repeat||!ready)return;const k=e.code;
 if(k==='KeyC')setEye(!eye);else if(k==='KeyV')nextCam();else if(k==='KeyN')snd();else if(over())return;else if(k==='Space'){e.preventDefault();post('pause')}else if(k==='KeyR'){laps=offs=0;seen='x';post('restart')}else if(k==='KeyM'){held.clear();post('manual',{on:!manual})}else if(k==='Escape')post('pause',{on:true})});
addEventListener('keyup',e=>{const m=MAP[e.code];if(m&&held.delete(m)&&manual)send()});addEventListener('blur',()=>{if(held.size){held.clear();send()}});
const bt=(i,f)=>{$(i).onclick=e=>{e.currentTarget.blur();f()}};bt('bEye',()=>setEye(!eye));bt('bCam',nextCam);// the volume window belongs to the page around the race; the race waits while it is open
let held4mix=false;const snd=()=>{if(parent===window)return;held4mix=!!last&&!last.paused&&(last.phase==='race'||last.phase==='countdown');if(held4mix)post('pause',{on:true});parent.postMessage({mix:1},location.origin)};addEventListener('message',e=>{if(e.origin===location.origin&&e.data?.mixed&&held4mix){held4mix=false;post('pause',{on:false})}});bt('bSnd',snd);bt('pSnd',snd);bt('bOut',()=>home({go:'menu'}));bt('pGo',()=>post('pause',{on:false}));bt('pRe',()=>{laps=offs=0;seen='x';post('restart')});bt('pOut',()=>home({go:'menu'}));
document.addEventListener('visibilitychange',()=>{if(document.hidden&&last&&(last.phase==='race'||last.phase==='countdown'))post('pause',{on:true})});
