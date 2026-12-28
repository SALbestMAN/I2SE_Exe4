// The look of every world: light, sky colours and clouds. k = metres of the simulator -> size of the world.
const V=(x,y,z)=>[x,y,z];
export const LOOKS={
jade:{s0:.53,exp:1.08,sun:{dir:V(-.75,.42,.62),c:'#ffc98a',i:4.8},hemi:['#cfdcff','#7a7a4a',1.0],env:1,bloom:.18,accent:'#ffb84d',
 cloud:{y0:3,y1:26,lit:'#ffe6c4',shade:'#b8a99c',haze:'#f0d3ab',cover:.44,dens:.028,scale:150,keep:120,far:700}},
neon:{s0:.09,exp:1.1,night:1,hemi:['#5f8dff','#4a2c90',1.9],sun:{dir:V(-40,80,20),c:'#7fa8ff',i:.9},env:1.3,bloom:.2,accent:'#ff5fd8',set:{zebra:[.118,.03,.235,.395,.62,.8],holo:[.165,1.5],hy:24,hs:5.5,hr:.9}},
canyon:{s0:.53,exp:.95,sun:{dir:V(-.8,.38,.35),c:'#ffc48a',i:4.8},hemi:['#bcd2ff','#b06a3a',.75],env:.9,bloom:.14,accent:'#ff9a4d'},
frost:{s0:.53,exp:1.15,night:1,sun:{dir:V(.5,.6,-.4),c:'#9cc4ff',i:1.5},hemi:['#6fa4e8','#4a6a94',.8],env:1,bloom:.24,sat:1.1,accent:'#7fdcff'},
babel:{s0:0,exp:.92,sun:{dir:V(-.7,.36,.55),c:'#ffca88',i:4.8},hemi:['#cfe0ff','#d8b48a',.7],env:.8,bloom:.18,accent:'#ffc75a',
 cloud:{always:1,y0:-62,y1:10,lit:'#fff1dc',shade:'#8f9cc8',haze:'#ffd9ae',cover:.49,dens:.3,scale:330,far:1900,keep:110,hk:.0005}},
sakura:{s0:0,exp:.92,sun:{dir:V(-.6,.62,.45),c:'#fff0d8',i:3.8},hemi:['#dce9ff','#a8a070',.75],env:.8,bloom:.12,accent:'#ff9dbd'}};
export const SCALE=57;
