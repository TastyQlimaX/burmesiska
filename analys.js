// Uttalsanalys: jämför en inspelning med referensljudet, stavelse för stavelse.
// Mäter rytm (stavelselängder), melodi (tonhöjd) och ljudlikhet (MFCC + DTW).
(function(root){
const SR=16000,HOP=160,WIN=400,NFFT=512,NMEL=26,NCEP=12;

/* ---------- FFT och mel ---------- */
function fft(re,im){
  const n=re.length;
  for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
  for(let len=2;len<=n;len<<=1){
    const a=-2*Math.PI/len,wr=Math.cos(a),wi=Math.sin(a);
    for(let i=0;i<n;i+=len){let cr=1,ci=0;
      for(let k=0;k<len/2;k++){
        const p=i+k,q=p+len/2,tr=re[q]*cr-im[q]*ci,ti=re[q]*ci+im[q]*cr;
        re[q]=re[p]-tr;im[q]=im[p]-ti;re[p]+=tr;im[p]+=ti;
        const nr=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=nr}}}
}
const hann=new Float32Array(WIN).map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/(WIN-1)));
const hz2mel=f=>2595*Math.log10(1+f/700),mel2hz=m=>700*(10**(m/2595)-1);
const FB=(()=>{const lo=hz2mel(60),hi=hz2mel(7600),pts=[];
  for(let i=0;i<NMEL+2;i++)pts.push(Math.floor((NFFT+1)*mel2hz(lo+(hi-lo)*i/(NMEL+1))/SR));
  const fb=[];for(let m=1;m<=NMEL;m++){const f=new Float32Array(NFFT/2+1);
    for(let k=pts[m-1];k<pts[m];k++)f[k]=(k-pts[m-1])/Math.max(1,pts[m]-pts[m-1]);
    for(let k=pts[m];k<pts[m+1];k++)f[k]=(pts[m+1]-k)/Math.max(1,pts[m+1]-pts[m]);fb.push(f)}return fb})();

/* ---------- Grundmått per ruta (10 ms) ---------- */
function frameDb(x){
  const n=Math.max(0,Math.floor((x.length-WIN)/HOP)+1),db=new Float32Array(n);
  for(let t=0;t<n;t++){let s=0;const o=t*HOP;for(let i=0;i<WIN;i++)s+=x[o+i]*x[o+i];db[t]=10*Math.log10(s/WIN+1e-10)}
  return db;
}
function trim(x){
  const db=frameDb(x);if(!db.length)return x;
  let mx=-200;for(const v of db)mx=Math.max(mx,v);
  const srt=[...db].sort((x,y)=>x-y),floor=srt[Math.floor(srt.length*0.1)];
  const thr=Math.max(mx-35,Math.min(mx-12,floor+12));let a=0,b=db.length-1;
  while(a<b&&db[a]<thr)a++;while(b>a&&db[b]<thr)b--;
  a=Math.max(0,a-5);b=Math.min(db.length-1,b+5);
  return x.subarray(a*HOP,Math.min(x.length,b*HOP+WIN));
}
function yin(x,o){
  const W=512,tmin=32,tmax=230;
  if(o+W+tmax>x.length)return 0;
  const d=new Float32Array(tmax+1);
  for(let tau=1;tau<=tmax;tau++){let s=0;for(let j=0;j<W;j++){const v=x[o+j]-x[o+j+tau];s+=v*v}d[tau]=s}
  let run=0;
  for(let tau=1;tau<=tmax;tau++){run+=d[tau];const c=d[tau]*tau/(run||1);
    if(tau>=tmin&&c<0.15){let t=tau;while(t+1<=tmax&&d[t+1]*(t+1)/(run+d[t+1])<c&&d[t+1]<d[t])t++;
      const y0=d[t-1],y1=d[t],y2=t+1<=tmax?d[t+1]:d[t],den=y0-2*y1+y2,sh=den?0.5*(y0-y2)/den:0;
      return SR/(t+Math.max(-1,Math.min(1,sh)))}}
  return 0;
}
function features(x){
  const db=frameDb(x),n=db.length;let mx=-200;for(const v of db)mx=Math.max(mx,v);
  const mf=[],f0=new Float32Array(n),re=new Float32Array(NFFT),im=new Float32Array(NFFT);
  for(let t=0;t<n;t++){
    const o=t*HOP;re.fill(0);im.fill(0);for(let i=0;i<WIN;i++)re[i]=x[o+i]*hann[i];
    fft(re,im);
    const lm=new Float32Array(NMEL);
    for(let m=0;m<NMEL;m++){let s=0;const f=FB[m];for(let k=0;k<=NFFT/2;k++)if(f[k])s+=f[k]*(re[k]*re[k]+im[k]*im[k]);lm[m]=Math.log(s+1e-8)}
    const c=new Float32Array(NCEP);
    for(let k=1;k<=NCEP;k++){let s=0;for(let m=0;m<NMEL;m++)s+=lm[m]*Math.cos(Math.PI*k*(m+0.5)/NMEL);c[k-1]=s}
    mf.push(c);
    f0[t]=db[t]>mx-25?yin(x,o):0;
  }
  // normalisera varje koefficient (tar bort mycket av skillnaden mellan röster och mikrofoner)
  for(let k=0;k<NCEP;k++){let m=0;for(const c of mf)m+=c[k];m/=n||1;let v=0;for(const c of mf)v+=(c[k]-m)**2;const sd=Math.sqrt(v/(n||1))||1;for(const c of mf)c[k]=(c[k]-m)/sd}
  return {n,db,mf,f0,dur:x.length/SR};
}

/* ---------- Stavelser i referensen ---------- */
function smooth(a,w){const o=new Float32Array(a.length);for(let i=0;i<a.length;i++){let s=0,c=0;for(let j=i-w;j<=i+w;j++)if(j>=0&&j<a.length){s+=a[j];c++}o[i]=s/c}return o}
function segment(db,N,mf){
  // Stavelsegränser: dalar i ljudstyrkan plus ställen där klangen ändras snabbt (konsonanter).
  // Väljer alltid de N-1 bästa gränserna, med minst 50 ms mellan dem.
  const s=smooth(db,1),n=s.length;
  if(N<2||n<12)return {segs:[[0,n]],exact:N<=1,depth:0};
  const R=8,score=new Float32Array(n),dep=new Float32Array(n);
  let fx=new Float32Array(n);
  if(mf){for(let i=1;i<n-1;i++){let d=0;for(let k=0;k<mf[i].length;k++){const v=mf[i+1][k]-mf[i-1][k];d+=v*v}fx[i]=Math.sqrt(d/mf[i].length)}fx=smooth(fx,1)}
  let fm=0;for(const v of fx)fm+=v;fm/=n;
  let mx=-200;for(const v of s)mx=Math.max(mx,v);
  for(let i=3;i<n-3;i++){
    let l=-200,r=-200;for(let j=Math.max(0,i-R);j<i;j++)l=Math.max(l,s[j]);for(let j=i+1;j<=Math.min(n-1,i+R);j++)r=Math.max(r,s[j]);
    dep[i]=Math.max(0,Math.min(l,r)-s[i]);
    const isMin=s[i]<=s[i-1]&&s[i]<=s[i+1],isFx=fx[i]>=fx[i-1]&&fx[i]>=fx[i+1];
    if((isMin||isFx)&&s[i]>mx-40)score[i]=dep[i]+(fm?2*fx[i]/fm:0)}
  const cand=[];for(let i=0;i<n;i++)if(score[i]>0)cand.push([i,score[i]]);
  cand.sort((a,b)=>b[1]-a[1]);
  const pick=[];for(const c of cand){if(pick.length>=N-1)break;if(c[0]<5||c[0]>n-6)continue;if(pick.every(p=>Math.abs(p[0]-c[0])>=5))pick.push(c)}
  const b=[0,...pick.map(p=>p[0]).sort((x,y)=>x-y),n];
  const segs=[];for(let i=0;i<b.length-1;i++)segs.push([b[i],b[i+1]]);
  const depth=pick.length?Math.min(...pick.map(p=>dep[p[0]])):0;
  return {segs,exact:segs.length===N,depth};
}

/* ---------- DTW ---------- */
function dtw(A,B){
  const n=A.length,m=B.length,C=new Float32Array(n*m),D=new Float32Array((n+1)*(m+1)).fill(Infinity);
  for(let i=0;i<n;i++)for(let j=0;j<m;j++){let s=0;const a=A[i],b=B[j];for(let k=0;k<a.length;k++){const v=a[k]-b[k];s+=v*v}C[i*m+j]=Math.sqrt(s/a.length)}
  D[0]=0;const W=m+1;let avg=0;for(let k=0;k<C.length;k++)avg+=C[k];const pen=0.25*avg/C.length;
  for(let i=1;i<=n;i++)for(let j=1;j<=m;j++){const c=C[(i-1)*m+j-1];D[i*W+j]=Math.min(D[(i-1)*W+j-1]+c,D[(i-1)*W+j]+c+pen,D[i*W+j-1]+c+pen)}
  const path=[];let i=n,j=m;
  while(i>0&&j>0){path.push([i-1,j-1,C[(i-1)*m+j-1]]);const a=D[(i-1)*W+j-1],b=D[(i-1)*W+j],c=D[i*W+j-1];
    if(a<=b+pen&&a<=c+pen){i--;j--}else if(b<c)i--;else j--}
  return path.reverse();
}

/* ---------- Jämförelse ---------- */
const st=f=>12*Math.log2(f/100);
function median(a){if(!a.length)return NaN;const s=[...a].sort((x,y)=>x-y);return s[s.length>>1]}
function sylLabels(rom){
  return rom.replace(/[?!.,…"]/g,"").split(/[\s-]+/).filter(Boolean)
    .flatMap(t=>/^ceasar$/i.test(t)?["see","za"]:[t]);
}
const checked=t=>/[tkp]$/.test(t)||/^hoke/.test(t);

function compare(refX,userX,rom){
  const R=features(trim(refX)),U=features(trim(userX));
  let voicedU=0;for(const v of U.f0)if(v)voicedU++;
  if(U.dur<0.25||voicedU<8)return {error:"Jag hörde nästan inget tal. Prata nära mikrofonen och försök igen."};
  if(U.dur>R.dur*4+1.5)return {error:"Inspelningen är mycket längre än frasen. Säg bara frasen en gång."};
  const labels=sylLabels(rom);
  const {segs,exact}=segment(R.db,labels.length,R.mf);
  const us2=segment(U.db,labels.length,U.mf);
  const own=exact&&us2.exact&&us2.depth>=4;
  const path=dtw(R.mf,U.mf);
  const us=new Int32Array(R.n).fill(-1),ue=new Int32Array(R.n),cost=new Float32Array(R.n),cnt=new Float32Array(R.n);
  for(const [i,j,c] of path){if(us[i]<0)us[i]=j;ue[i]=j;cost[i]+=c;cnt[i]++}
  const refMed=median([...R.f0].filter(Boolean).map(st)),usrMed=median([...U.f0].filter(Boolean).map(st));
  const F=segs.reduce((s,[a,b])=>s+b-a,0);
  let Uall=0;
  const syl=segs.map(([a,b],k)=>{
    const u0=own?us2.segs[k][0]:us[a],u1=own?us2.segs[k][1]:ue[b-1]+1,u=Math.max(1,u1-u0);Uall+=u;
    let d=0,c=0;for(let i=a;i<b;i++){d+=cost[i];c+=cnt[i]}
    const rp=[],up=[];
    for(let i=a;i<b;i++)if(R.f0[i])rp.push(st(R.f0[i])-refMed);
    for(let j=u0;j<u1;j++)if(U.f0[j])up.push(st(U.f0[j])-usrMed);
    const third=a=>{const n=a.length,t=Math.max(1,Math.floor(n/3));return median(a.slice(n-t))-median(a.slice(0,t))};
    const lab=exact?labels[k]:(labels[Math.round(k*labels.length/segs.length)]||"·");
    return {label:lab,checked:checked(lab),f:b-a,u,dist:d/(c||1),
      rP:rp.length>=3?median(rp):NaN,uP:up.length>=3?median(up):NaN,
      rS:rp.length>=6?third(rp):NaN,uS:up.length>=6?third(up):NaN};
  });
  const tempo=U.dur/R.dur;
  let lr=0,pe=0,pc=0,dd=0;
  for(const s of syl){
    s.r=(s.u/Uall)/(s.f/F);lr+=Math.abs(Math.log(s.r));
    s.dP=s.uP-s.rP;s.dS=s.uS-s.rS;
    if(isFinite(s.dP)){pe+=Math.abs(s.dP)+(isFinite(s.dS)?0.5*Math.abs(s.dS):0);pc++}
    dd+=s.dist;
  }
  const meanDist=dd/syl.length;
  const rytm=Math.round(100*Math.exp(-1.2*lr/syl.length));
  const melodi=pc?Math.round(100*Math.exp(-(pe/pc)/8)):null;
  const ljud=Math.round(100*Math.max(0,Math.min(1,(1.3-meanDist)/(1.3-0.75))));
  const parts=[[rytm,.4],[ljud,.25]];if(melodi!=null)parts.push([melodi,.35]);
  const wsum=parts.reduce((s,p)=>s+p[1],0);let score=Math.round(parts.reduce((s,p)=>s+p[0]*p[1],0)/wsum);const other=meanDist>1.22;if(other)score=Math.min(score,40);

  // Status och tips per stavelse, de tydligaste först
  const tips=[];
  for(const s of syl){
    s.status="ok";const q=`«${s.label}»`;
    if(s.checked&&s.r>1.25){tips.push([s.r,`${q} ska vara kort och avhuggen. Stäng ljudet tvärt, som ett litet stopp i halsen.`]);s.status="len"}
    else if(s.r>1.4){tips.push([s.r,`${q} blev för lång (${s.r.toFixed(1)}× rösten). Korta ner vokalen.`]);s.status="len"}
    else if(s.r<0.65){tips.push([1/s.r,`${q} blev för kort. Ge vokalen lite mer tid.`]);s.status="len"}
    if(isFinite(s.dP)&&Math.abs(s.dP)>3.5){tips.push([Math.abs(s.dP)/2.5,`${q} låg för ${s.dP>0?"högt":"lågt"} jämfört med resten av frasen. Lyssna på tonen och härma den.`]);if(s.status==="ok")s.status="pitch"}
    else if(isFinite(s.dS)&&Math.abs(s.dS)>4&&Math.sign(s.uS)!==Math.sign(s.rS)){tips.push([Math.abs(s.dS)/3,`${q} ska ${s.rS<0?"falla":"stiga"} i tonhöjd, men din ${s.uS<0?"föll":"steg"}.`]);if(s.status==="ok")s.status="pitch"}
  }
  const worst=syl.reduce((a,b)=>b.dist>a.dist?b:a,syl[0]);
  if(syl.length>1&&worst.dist>meanDist*1.3&&worst.dist>0.8){tips.push([1.2,`«${worst.label}» låter mest olik rösten. Spela den långsamma versionen och härma just den stavelsen.`]);if(worst.status==="ok")worst.status="sound"}
  if(other)tips.push([9,"Det här låter inte som frasen. Lyssna på rösten en gång till och säg hela frasen."]);
  else if(ljud<30)tips.push([2.5,"Ljuden skiljer sig mycket från rösten, troligen vokalerna. Spela den långsamma versionen och härma en stavelse i taget."]);
  if(tempo>1.6)tips.push([0.9,"Du pratade mycket långsammare än rösten. Helt okej i början, men sikta på att flyta ihop stavelserna."]);
  else if(tempo<0.6)tips.push([0.9,"Du pratade snabbare än rösten. Ta det lugnt och tydligt."]);
  tips.sort((a,b)=>b[0]-a[0]);
  // Tonkurvor på referensens tidsaxel: din kurva läggs in via DTW-justeringen
  const rc=new Array(R.n).fill(null),uc=new Array(R.n).fill(null),acc=new Float32Array(R.n),an=new Float32Array(R.n);
  for(let i=0;i<R.n;i++)if(R.f0[i])rc[i]=st(R.f0[i])-refMed;
  for(const [i,j] of path)if(U.f0[j]){acc[i]+=st(U.f0[j])-usrMed;an[i]++}
  for(let i=0;i<R.n;i++)if(an[i])uc[i]=acc[i]/an[i];
  const med3=a=>a.map((v,i)=>{if(v==null)return null;const w=[a[i-1],v,a[i+1]].filter(x=>x!=null).sort((x,y)=>x-y);return w[w.length>>1]});
  const curve={ref:med3(rc),usr:med3(uc),bounds:segs.map(x=>x[0]),labels:syl.map(x=>x.label),n:R.n};
  return {score,rytm,melodi,ljud,tempo,exact,other,syl,curve,tips:tips.slice(0,3).map(t=>t[1])};
}

/* ---------- Avkodning i webbläsaren ---------- */
async function decode(buf){
  const AC=root.AudioContext||root.webkitAudioContext;
  const ctx=new AC();let ab;
  try{ab=await new Promise((res,rej)=>{const p=ctx.decodeAudioData(buf,res,rej);if(p&&p.then)p.then(res,rej)})}
  finally{try{ctx.close()}catch(e){}}
  const len=Math.max(1,Math.ceil(ab.duration*SR));
  const off=new OfflineAudioContext(1,len,SR),src=off.createBufferSource();
  src.buffer=ab;src.connect(off.destination);src.start();
  const r=await off.startRendering();return r.getChannelData(0);
}

root.Uttal={SR,compare,decode,sylLabels,_t:{features,segment,dtw,trim}};
})(typeof window!=="undefined"?window:globalThis);
