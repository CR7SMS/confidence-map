"""Self-contained interactive page for the practitioner map (reports/map.html): inline CSS/JS, data embedded
as JSON, no external requests. Called by analysis.map. Holds three gates (row-level pooled test, default; per-cell non-inferiority at three margins; per-cell significance) and the all-cells / >= 30-error-cells aggregates; the page switches between them."""

from __future__ import annotations

import json
import math
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confidence method map</title>
<style>
:root{--bg:#fbfbf9;--panel:#fff;--ink:#1c2230;--ink2:#566074;--line:#d9dde5;--acc:42,110,200;--hi:#fff;--grey:#e3e5ea;--grey-ink:#7a8294;--ring:#111}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#10141c;--panel:#171c27;--ink:#e8ecf4;--ink2:#9aa5ba;--line:#2b3445;--acc:120,170,240;--hi:#0b1220;--grey:#262d3b;--grey-ink:#8791a6;--ring:#f2f4f8}}
:root[data-theme="dark"]{--bg:#10141c;--panel:#171c27;--ink:#e8ecf4;--ink2:#9aa5ba;--line:#2b3445;--acc:120,170,240;--hi:#0b1220;--grey:#262d3b;--grey-ink:#8791a6;--ring:#f2f4f8}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:1.45rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:28px 0 8px}
p.sub{color:var(--ink2);margin:0 0 16px;max-width:70ch}
.ctl{display:flex;flex-wrap:wrap;gap:10px 18px;margin:12px 0}
.grp{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.grp>span{font-size:.78rem;color:var(--ink2);text-transform:uppercase;letter-spacing:.04em}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{background:var(--panel);color:var(--ink);border:0;padding:7px 11px;font:inherit;font-size:.85rem;cursor:pointer;border-right:1px solid var(--line)}
.seg button:last-child{border-right:0}
.seg button[aria-pressed="true"]{background:rgb(var(--acc));color:var(--hi);font-weight:600}
.seg button:focus-visible{outline:2px solid rgb(var(--acc));outline-offset:-2px}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
table.hm{border-collapse:separate;border-spacing:2px;width:100%;min-width:700px}
.hm th{font-weight:600;font-size:.72rem;color:var(--ink2);padding:4px 2px;text-align:center;vertical-align:bottom;line-height:1.15}
.hm th small{display:block;font-weight:400}
.hm th.rl{text-align:left;position:sticky;left:0;background:var(--panel);z-index:2;min-width:112px;max-width:150px;font-size:.8rem;color:var(--ink);padding:4px 8px}
.hm td{height:46px;min-width:56px;text-align:center;border-radius:5px;position:relative;cursor:default;padding:0;font-size:.82rem;line-height:1.1}
.hm td b{display:block;font-size:.9rem}
.hm td i{display:block;font-style:normal;font-size:.68rem;opacity:.85}
.hm td.na{background:var(--grey);color:var(--grey-ink);font-size:.7rem}
.hm td.low::after{content:"";position:absolute;inset:0;border-radius:5px;background:repeating-linear-gradient(135deg,transparent 0 6px,rgba(255,255,255,.4) 6px 7px);pointer-events:none}
:root[data-theme="dark"] .hm td.low::after{background:repeating-linear-gradient(135deg,transparent 0 6px,rgba(0,0,0,.3) 6px 7px)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .hm td.low::after{background:repeating-linear-gradient(135deg,transparent 0 6px,rgba(0,0,0,.3) 6px 7px)}}
.hm td.rec{outline:3px solid var(--ring);outline-offset:-3px}
.hm td.bud{outline:2px dashed var(--ring);outline-offset:-3px}
.hm tr.grouprow th{background:transparent;text-align:left;font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;padding:8px 8px 2px;position:static}
.flag{color:#b3541e;font-weight:600}
:root[data-theme="dark"] .flag{color:#e8a06f}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.78rem;color:var(--ink2);margin:10px 0}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:16px;height:16px;border-radius:4px;display:inline-block;position:relative;background:rgba(var(--acc),.7)}
.sw.low::after{content:"";position:absolute;inset:0;border-radius:4px;background:repeating-linear-gradient(135deg,transparent 0 3px,rgba(255,255,255,.55) 3px 4px)}
.sw.rec{outline:3px solid var(--ring);outline-offset:-3px}.sw.bud{outline:2px dashed var(--ring);outline-offset:-3px}.sw.na{background:var(--grey)}
table.rt{border-collapse:collapse;width:100%;font-size:.86rem}
.rt th,.rt td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}
.rt th{font-size:.74rem;color:var(--ink2);text-transform:uppercase;letter-spacing:.04em}
.rt td.m{font-weight:600}
.rt .nosafe{color:var(--ink2);font-style:italic;font-weight:400}
#tip{position:fixed;z-index:10;max-width:290px;background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:.78rem;box-shadow:0 4px 14px rgba(0,0,0,.25);pointer-events:none;display:none}
#tip b{font-size:.84rem}#tip div{margin-top:2px;color:var(--ink2)}#tip div.k{color:var(--ink)}
.note{font-size:.8rem;color:var(--ink2);max-width:80ch}
ul.rules{padding-left:18px;margin:6px 0;max-width:80ch}
.theme{margin-left:auto}
</style>
</head>
<body>
<main>
<h1>Which confidence method for which task?</h1>
<p class="sub">Per task type: the cheapest method that is not worse than the row's best method by more than a margin, tested on the mean difference pooled over the row's cells (4 models x 12 tasks, no API calls, two-stage bootstrap over cells and items). The two earlier per-cell gates are one click away under Gate.</p>

<div class="ctl" role="group" aria-label="Controls">
 <div class="grp"><span>Metric</span><div class="seg" id="c-metric"></div></div>
 <div class="grp"><span>View</span><div class="seg" id="c-view"></div></div>
 <div class="grp"><span>Methods</span><div class="seg" id="c-branch"></div></div>
 <div class="grp"><span>Gate</span><div class="seg" id="c-gate"></div></div>
 <div class="grp" id="g-margin"><span>Margin</span><div class="seg" id="c-margin"></div></div>
 <div class="grp" id="g-size"><span>Models</span><div class="seg" id="c-size"></div></div>
 <div class="grp" id="g-hard"><span>Cells</span><div class="seg" id="c-hard"></div></div>
 <div class="grp theme"><div class="seg" id="c-theme"></div></div>
</div>

<div class="wrap"><table class="hm" id="hm" aria-label="Heatmap"></table></div>
<div class="legend" id="legend"></div>

<h2>Recommendation</h2>
<div class="wrap"><table class="rt" id="rt"></table></div>

<h2>The rule</h2>
<ul class="rules">
<li><b>Pooled gate (default, per task type):</b> for each method the paired difference (method &minus; reference) of the metric is averaged over the type's cells (model &times; task, up to 200 items each). A two-stage cluster bootstrap (__PB__ resamples) resamples cells with replacement and, inside each selected cell, items (the same items for all methods), giving a 95% CI. The <b>reference</b> is the type's best method by pooled mean, fixed once from the point estimates (separately for all methods and for the no-logprobs methods). A method is <b>non-inferior</b> if the lower end of its CI is above &minus;margin (AUROC 0.02, coverage@95 0.03; the Margin control shows 0.01/0.05). <b>Use</b> = the cheapest non-inferior method; <b>if budget allows</b> = the reference. Few cells per type make the cell-resampling part coarse; read the CIs as approximate. Hover for the difference to Token probability as well.</li>
<li><b>Top tier (per cell; the two per-cell gates):</b> a cell is one model on one task. Paired bootstrap (same resampled items; __B__ resamples). <b>Non-inferiority gate (default):</b> a method is in the top tier if the one-sided 95% lower bound of (method &minus; best) is above &minus;margin. The best is re-selected inside every resample, which removes the selection bias of picking the best on the data it is tested on. Default margins: AUROC 0.02, coverage@95 0.03; the Margin control shows 0.01/0.05 too. <b>Significance gate (earlier):</b> top tier unless significantly worse than the best (Holm-adjusted p &lt; 0.05); it has little power at n &le; 200, so weak methods pass. Methods that were not run are "not run", not "worse".</li>
<li><b>Share (per-cell gates only):</b> cells where a method is in the top tier / cells where it was run, within a task type.</li>
<li><b>Use (per-cell gates):</b> the cheapest method with share &ge; 75% that was run in at least half of the type's cells. <b>If budget allows:</b> highest share. Otherwise "no safe default".</li>
<li><b>Names:</b> "Self-probing (verbalized)" (key p_true; formerly "Stated P(correct)") is a verbalized number, not a logit P(True); "Self-judge" is the answering model judging itself; "Adversarial (exploratory)" is an ad hoc two-call protocol.</li>
<li><b>No-logprobs:</b> only methods that do not need token log-probabilities; best and tiers are recomputed inside that family.</li>
<li><b>Difficulty:</b> cells with fewer than 30 errors (marked <span class="flag">&#9888;</span>) are too easy to rank methods; the Cells control restricts the analysis to cells with 30 or more errors.</li>
<li><b>Cost</b> = $ per 1k items at DeepInfra list prices, own calls plus the answer call a method re-uses.</li>
<li>Coverage@95: share of items auto-accepted (ranked by confidence) while precision stays &ge; 95%; 0 if unreachable.</li>
</ul>
<p class="note">Pooled gate: hatched = not shown non-inferior; &#10003; = non-inferior. Per-cell gates: hatched = share below 75%. Solid outline = Use. Dashed outline = if budget allows (pooled gate: the reference). Grey = method not run in at least half of the cells (or needs logprobs in the no-logprobs view). Tap a cell for details on touch screens.</p>
</main>
<div id="tip" role="tooltip"></div>
<script>
const D = /*DATA*/null;
const $ = id => document.getElementById(id);
const ST = {metric:'cov95', view:'type', branch:'all', size:'all', theme:'auto', gate:D.default_gate, margin:1, hard:false};
try{const s=JSON.parse(localStorage.getItem('mapState3')||'{}');Object.assign(ST,s);}catch(e){}
const sgn = v=> v==null||isNaN(v)?'n/a':(v<0?'−':'+')+Math.abs(v).toFixed(2);
const pk = (row,k,br,size)=> [row,k,br,size,ST.hard?1:0].join('|');
function poolNI(p,m,k){const s=p.m[m]; return m===p.ref || (s.lo!=null && s.lo > -D.margins[k][ST.margin]);}
function poolRec(p,k){ // Use = cheapest non-inferior (ties: name); budget = the reference
  if(!p) return {u:null,b:null};
  let best=null,bc=Infinity;
  Object.keys(p.m).forEach(m=>{ if(!poolNI(p,m,k)) return; const c=p.m[m].cost==null?Infinity:p.m[m].cost;
    if(best===null||c<bc||(c===bc&&m<best)){best=m;bc=c;} });
  return {u:best,b:p.ref};
}
const MN = {cov95:'Coverage@95%', auroc:'AUROC'};
const fmt = (v,n=2)=> v==null||isNaN(v)?'n/a':v.toFixed(n);
const pct = v=> Math.round(v*100)+'%';
const usd = v=> v==null||isNaN(v)?'n/a':'$'+(v<0.1?v.toFixed(3):v<10?v.toFixed(2):v.toFixed(1));
const gid = k=> ST.gate==='sig'?'sig':'ni'+D.margins[k][ST.margin];
const akey = (row,k,br,size)=> gid(k)+(ST.hard?':e30':'')+'|'+[row,k,br,size].join('|');
function seg(id, opts, key, cb){
  const el=$(id); el.innerHTML='';
  opts.forEach(([v,l])=>{const b=document.createElement('button');b.textContent=l;b.type='button';
    b.setAttribute('aria-pressed',ST[key]===v);b.onclick=()=>{ST[key]=v;save();render();};el.appendChild(b);});
}
function save(){try{localStorage.setItem('mapState3',JSON.stringify(ST));}catch(e){}}
function applyTheme(){const r=document.documentElement; if(ST.theme==='auto') r.removeAttribute('data-theme'); else r.setAttribute('data-theme',ST.theme);}
const tip=$('tip');
function showTip(html,e){tip.innerHTML=html;tip.style.display='block';const w=tip.offsetWidth,h=tip.offsetHeight;
  let x=(e.clientX||0)+14,y=(e.clientY||0)+14; if(x+w>innerWidth-8)x=innerWidth-w-8; if(y+h>innerHeight-8)y=(e.clientY||0)-h-10; if(x<8)x=8; tip.style.left=x+'px';tip.style.top=y+'px';}
function hideTip(){tip.style.display='none';}
function bind(td,html){td.addEventListener('mousemove',e=>showTip(html,e));td.addEventListener('mouseleave',hideTip);td.addEventListener('click',e=>{showTip(html,e);e.stopPropagation();});}
document.addEventListener('click',hideTip);
function cellBg(frac){const a=0.10+0.90*Math.max(0,Math.min(1,frac));return `rgba(var(--acc),${a.toFixed(3)})`;}
function textCol(frac){return (0.10+0.90*frac)>0.55?'var(--hi)':'var(--ink)';}
function lpOff(m){return ST.branch==='nolp' && D.lp[m];}
function header(first){
  let h='<thead><tr><th class="rl">'+first+'</th>';
  D.methods.forEach(m=>{h+=`<th title="${m}${D.lp[m]?' (needs token logprobs)':''}">${D.full[m]}${D.lp[m]?'&dagger;':''}<small>${usd(D.med[m])}</small></th>`;});
  return h+'</tr></thead>';
}
function topOf(r,k){ // top tier in the chosen gate, from the stored cell stats
  if(r.best) return true;
  if(ST.gate==='sig') return r.ph==null||r.ph>=0.05;
  return r.lb!=null && r.lb > -D.margins[k][ST.margin];
}
function renderPool(){
  const t=$('hm'); let h=header('Task type <small>$ = median per 1k items</small>')+'<tbody>';
  const sc=D.diff_scale[ST.metric], mg=D.margins[ST.metric][ST.margin];
  D.rows.forEach(row=>{
    const p=D.pagg[pk(row,ST.metric,ST.branch,ST.size)]; if(!p) return;
    const fl=D.flag[row]||0, rec=poolRec(p,ST.metric);
    h+=`<tr><th class="rl" scope="row">${row}<small>${p.n} cells${ST.hard?' (&ge;30 errors)':''}${fl&&!ST.hard?` <span class="flag" title="${fl} cells with fewer than 30 errors">&#9888; ${fl} easy</span>`:''}</small></th>`;
    D.methods.forEach(m=>{
      const s=p.m[m], off=lpOff(m);
      if(off||!s){h+=`<td class="na" data-r="${row}" data-m="${m}">${off?'logprobs':'not run'}</td>`;return;}
      const ref=m===p.ref, ni=poolNI(p,m,ST.metric);
      const frac=ref?1:Math.max(0,Math.min(1,1+s.d/sc));
      const u=rec.u===m, b=!u&&rec.b===m;
      h+=`<td class="${ni?'':'low '}${u?'rec ':''}${b?'bud':''}" style="background:${cellBg(frac)};color:${textCol(frac)}" data-r="${row}" data-m="${m}">`+
         (ref?`<b>ref</b><i>${fmt(s.mean)}</i>`:`<b>${sgn(s.d)}${ni?' &#10003;':''}</b><i>[${sgn(s.lo)}, ${sgn(s.hi)}]</i>`)+'</td>';
    });
    h+='</tr>';
  });
  t.innerHTML=h+'</tbody>';
  t.querySelectorAll('td').forEach(td=>{
    const row=td.dataset.r,m=td.dataset.m,p=D.pagg[pk(row,ST.metric,ST.branch,ST.size)],s=p.m[m];
    let html;
    if(lpOff(m)) html=`<b>${D.full[m]}</b><div>Needs token logprobs; hidden in the no-logprobs view.</div>`;
    else if(!s) html=`<b>${D.full[m]}</b><div class="k">${row}</div><div>Not run in at least half of this type's cells${ST.size!=='all'?' ('+ST.size+' models)':''}.</div>`;
    else{
      const ref=m===p.ref, ni=poolNI(p,m,ST.metric), rec=poolRec(p,ST.metric);
      const st=rec.u===m?'USE (cheapest non-inferior)':(ref?'REFERENCE = if budget allows':(ni?'non-inferior':'not shown non-inferior'));
      const vt=(p.tl&&!ref&&s.dtl!=null&&m!==p.tl)?`<div>Vs ${D.full[p.tl]}: ${sgn(s.dtl)} [${sgn(s.tlo)}, ${sgn(s.thi)}]</div>`:'';
      html=`<b>${D.full[m]}</b> <small>code: ${m}</small><div class="k">${row} &middot; ${ST.size} models &middot; ${p.n} cells</div>`+
        `<div class="k">Pooled mean ${MN[ST.metric]}: ${fmt(s.mean,3)} (over ${s.run} cells)</div>`+
        (ref?`<div>Reference: highest pooled mean in this family.</div>`:`<div class="k">Difference vs reference (${D.full[p.ref]}): ${sgn(s.d)} [${sgn(s.lo)}, ${sgn(s.hi)}] (95% CI, ${s.nb} shared cells)</div><div>Non-inferior if lower bound &gt; &minus;${mg}</div>`)+
        vt+`<div>Mean cost: ${usd(s.cost)} / 1k items</div><div>${D.lp[m]?'Needs token logprobs':'No logprobs needed'}</div><div class="k">${st}</div>`;
    }
    bind(td,html);
  });
}
function renderType(){
  if(ST.gate==='pool') return renderPool();
  const t=$('hm'); let h=header('Task type <small>$ = median per 1k items</small>')+'<tbody>';
  D.rows.forEach(row=>{
    const a=D.agg[akey(row,ST.metric,ST.branch,ST.size)]; if(!a){return;}
    const fl=D.flag[row]||0;
    h+=`<tr><th class="rl" scope="row">${row}<small>${a.n} cells${ST.hard?' (&ge;30 errors)':''}${fl&&!ST.hard?` <span class="flag" title="${fl} cells with fewer than 30 errors">&#9888; ${fl} easy</span>`:''}</small></th>`;
    D.methods.forEach(m=>{
      const s=a.m[m]; const off=lpOff(m);
      if(off||!s||s.run<0.5*a.n-1e-9){h+=`<td class="na" data-r="${row}" data-m="${m}">${off?'logprobs':(!s?'not run':s.run+'/'+a.n)}</td>`;return;}
      const low=s.share<0.75-1e-9, rec=a.rec.u===m, bud=!rec&&a.rec.b===m;
      h+=`<td class="${low?'low ':''}${rec?'rec ':''}${bud?'bud':''}" style="background:${cellBg(s.share)};color:${textCol(s.share)}" data-r="${row}" data-m="${m}"><b>${pct(s.share)}</b><i>${fmt(s.val)}</i></td>`;
    });
    h+='</tr>';
  });
  t.innerHTML=h+'</tbody>';
  t.querySelectorAll('td').forEach(td=>{
    const row=td.dataset.r,m=td.dataset.m,a=D.agg[akey(row,ST.metric,ST.branch,ST.size)],s=a.m[m];
    let html;
    if(lpOff(m)) html=`<b>${D.full[m]}</b><div>Needs token logprobs; hidden in the no-logprobs view.</div>`;
    else if(!s) html=`<b>${D.full[m]}</b><div class="k">${row}</div><div>Not run in any cell of this type${ST.size!=='all'?' ('+ST.size+' models)':''}.</div>`;
    else{
      const st=a.rec.u===m?'USE (cheapest with share &ge; 75%)':a.rec.b===m?'IF BUDGET ALLOWS (highest share)':s.share>=0.75?'meets the 75% share':'below the 75% share';
      html=`<b>${D.full[m]}</b> <small>${m}</small><div class="k">${row} &middot; ${ST.size} models</div><div class="k">Top tier in ${s.top} of ${s.run} cells run (${pct(s.share)}); ${a.n} cells in type</div><div>Mean ${MN[ST.metric]}: ${fmt(s.val,3)}</div><div>Mean cost: ${usd(s.cost)} / 1k items</div><div>${D.lp[m]?'Needs token logprobs':'No logprobs needed'}</div><div class="k">${st}${s.run<0.5*a.n?' (not eligible: run in < half of cells)':''}</div>`;
    }
    bind(td,html);
  });
}
function renderCell(){
  const t=$('hm'); let h=header('Task / model')+'<tbody>'; let last='';
  const scale=ST.metric==='auroc'?(v=>(v-0.5)/0.5):(v=>v);
  D.cells.forEach((c,ci)=>{
    if(ST.hard&&c.low) return;
    if(c.row!==last){h+=`<tr class="grouprow"><th colspan="${D.methods.length+1}">${c.row}</th></tr>`;last=c.row;}
    const key=ST.metric+'|'+ST.branch;
    h+=`<tr><th class="rl" scope="row">${c.task}${c.low?` <span class="flag" title="fewer than 30 errors (${c.nerr}): too few to rank methods">&#9888;</span>`:''}<small>${c.model} &middot; ${c.nerr} errors</small></th>`;
    D.methods.forEach(m=>{
      const r=c.g[key]&&c.g[key][m];
      if(lpOff(m)||!r){h+=`<td class="na">${lpOff(m)?'logprobs':'not run'}</td>`;return;}
      const low=!topOf(r,ST.metric);
      h+=`<td class="${low?'low':''}" style="background:${cellBg(scale(r.v))};color:${textCol(scale(r.v))}" data-c="${ci}" data-m="${m}"><b>${r.v==null?'':fmt(r.v,2)}${r.best?'&#9733;':''}</b></td>`;
    });
    h+='</tr>';
  });
  t.innerHTML=h+'</tbody>';
  t.querySelectorAll('td[data-c]').forEach(td=>{
    const c=D.cells[+td.dataset.c],m=td.dataset.m,r=c.g[ST.metric+'|'+ST.branch][m];
    const ci=r.lo==null?'':` [${fmt(r.lo,2)}, ${fmt(r.hi,2)}]`;
    const mg=D.margins[ST.metric][ST.margin];
    const tt=topOf(r,ST.metric);
    const why=ST.gate==='sig'?(r.best?'':`Best minus this: ${fmt(r.d,3)} [${fmt(r.dlo,3)}, ${fmt(r.dhi,3)}], Holm p = ${r.ph<0.001?'<0.001':fmt(r.ph,3)}`)
      :(r.best?'':`Point gap to best: ${fmt(-r.d,3)}; lower bound of (this &minus; best of each resample): ${fmt(r.lb,3)} vs &minus;${mg}`);
    bind(td,`<b>${D.full[r.m||m]||m}${r.best?' &#9733;':''}</b><div class="k">${c.task} &middot; ${c.model}</div><div class="k">${MN[ST.metric]}: ${fmt(r.v,3)}${ci}</div><div class="k">${tt?'In the top tier':(ST.gate==='sig'?'Significantly worse than the best':'Not shown to be within the margin of the best')}</div><div>${why}</div><div>Cost: ${usd(c.cost[m])} / 1k items</div><div>${c.n} items, ${c.units[m]} scored units, accuracy ${fmt(c.acc[m],3)}; cell has ${c.nerr} errors${c.low?' (flagged: fewer than 30)':''}</div><div>${D.lp[m]?'Needs token logprobs':'No logprobs needed'}</div>`);
  });
}
function legend(){
  const cellv=ST.view==='cell';
  const gt=ST.gate==='sig'?'significantly worse than the best':'not shown non-inferior to the best';
  if(!cellv && ST.gate==='pool'){
    $('legend').innerHTML='<span>Colour = pooled mean difference to the reference (dark = at the reference, light = '+D.diff_scale[ST.metric]+' or more below); text: difference [95% CI]; ref = reference (pooled mean shown)</span><span>&#10003; non-inferior (lower bound &gt; &minus;margin)</span><span><i class="sw low"></i>not shown non-inferior</span><span><i class="sw rec"></i>Use</span><span><i class="sw bud"></i>If budget allows (reference)</span><span><i class="sw na"></i>run in &lt; half of cells / needs logprobs</span><span>&dagger; needs logprobs</span>';
    return;
  }
  $('legend').innerHTML= cellv
   ? '<span>Colour = '+MN[ST.metric]+' (light to dark = low to high'+(ST.metric==='auroc'?', 0.5 to 1':'')+')</span><span><i class="sw low"></i>'+gt+'</span><span>&#9733; best in cell</span><span><span class="flag">&#9888;</span> fewer than 30 errors</span><span><i class="sw na"></i>not run / needs logprobs</span>'
   : '<span>Colour = share of cells in the top tier (cell text: mean '+MN[ST.metric]+')</span><span><i class="sw low"></i>share &lt; 75%</span><span><i class="sw rec"></i>Use</span><span><i class="sw bud"></i>If budget allows</span><span><i class="sw na"></i>run in &lt; half of cells / needs logprobs</span><span>&dagger; needs logprobs</span>';
}
function renderRecPool(){
  const t=$('rt'); let h='<thead><tr><th>Task type</th><th>Use</th><th>$/1k</th><th>Use: difference vs reference [95% CI]</th><th>If budget allows (reference)</th><th>No-logprobs option</th><th>No-logprobs reference</th></tr></thead><tbody>';
  const k=ST.metric;
  D.rows.forEach(row=>{
    const a=D.pagg[pk(row,k,'all',ST.size)], n=D.pagg[pk(row,k,'nolp',ST.size)]; if(!a) return;
    const ra=poolRec(a,k), rn=poolRec(n,k);
    const nm=x=>x?`${D.full[x]}`:'<span class="nosafe">none</span>';
    const dd=(p,x)=>(!x||x===p.ref)?'(reference)':`${sgn(p.m[x].d)} [${sgn(p.m[x].lo)}, ${sgn(p.m[x].hi)}]`;
    h+=`<tr><td>${row} <small>${a.n} cells</small></td><td class="m">${nm(ra.u)}</td><td>${ra.u?usd(a.m[ra.u].cost):'-'}</td><td>${ra.u?dd(a,ra.u):'-'}</td><td>${nm(ra.b)} <small>(${usd(a.m[ra.b].cost)})</small></td><td>${nm(rn.u)}${rn.u?' <small>('+usd(n.m[rn.u].cost)+'; '+dd(n,rn.u)+')</small>':''}</td><td>${nm(rn.b)}</td></tr>`;
  });
  t.innerHTML=h+'</tbody>';
}
function renderRec(){
  if(ST.gate==='pool') return renderRecPool();
  const t=$('rt'); let h='<thead><tr><th>Task type</th><th>Use</th><th>$/1k</th><th>If budget allows</th><th>No-logprobs option</th><th>Notes</th></tr></thead><tbody>';
  D.rows.forEach(row=>{
    const a=D.agg[akey(row,ST.metric,'all',ST.size)], n=D.agg[akey(row,ST.metric,'nolp',ST.size)];
    if(!a)return;
    const nm=(x)=>x?`${D.full[x]} <small>(${D.short[x]})</small>`:'<span class="nosafe">no safe default</span>';
    const sh=(ag,x)=>x?pct(ag.m[x].share):'';
    const notes=[a.n+' cells'];
    if(a.rec.u) notes.push('Use: top tier in '+sh(a,a.rec.u)+', mean '+fmt(a.m[a.rec.u].val));
    if(a.rec.b&&a.rec.b!==a.rec.u) notes.push('budget pick: '+sh(a,a.rec.b)+', mean '+fmt(a.m[a.rec.b].val));
    h+=`<tr><td>${row}</td><td class="m">${nm(a.rec.u)}</td><td>${a.rec.u?usd(a.m[a.rec.u].cost):'-'}</td><td>${a.rec.b?nm(a.rec.b)+' <small>('+sh(a,a.rec.b)+'; '+usd(a.m[a.rec.b].cost)+')</small>':'-'}</td><td>${nm(n.rec.u)}${n.rec.u?' <small>('+usd(n.m[n.rec.u].cost)+')</small>':''}</td><td>${notes.join('; ')}</td></tr>`;
  });
  t.innerHTML=h+'</tbody>';
}
function render(){
  applyTheme();
  seg('c-metric',[['cov95','Coverage@95'],['auroc','AUROC']],'metric');
  seg('c-view',[['type','By task type'],['cell','Model x task']],'view');
  seg('c-branch',[['all','All methods'],['nolp','No logprobs']],'branch');
  seg('c-gate',[['pool','Pooled per type'],['ni','Per-cell non-inferiority'],['sig','Per-cell significance']],'gate');
  const mg=D.margins[ST.metric];
  seg('c-margin',[[0,mg[0]+''],[1,mg[1]+' (default)'],[2,mg[2]+'']],'margin');
  seg('c-size',[['all','All'],['small','Small (8B, 30B)'],['large','Large (70B, 235B)']],'size');
  seg('c-hard',[[false,'All'],[true,'30+ errors only']],'hard');
  seg('c-theme',[['auto','Auto'],['light','Light'],['dark','Dark']],'theme');
  $('g-size').style.display=ST.view==='type'?'flex':'none';
  $('g-margin').style.display=ST.gate!=='sig'?'flex':'none';
  $('g-hard').style.display=ST.view==='type'?'flex':'none';
  hideTip(); legend();
  if(ST.view==='type')renderType();else renderCell();
  renderRec();
}
render();
</script>
</body>
</html>
"""


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def build_payload(cells, aggs, lp, order, med, rows, short, full, margins, min_err, default_gate="pool", pagg=None) -> dict:
    from analysis.map import DEFAULT_LEVEL, DIFF_SCALE, gate_id
    d = {"methods": order, "short": short, "full": full, "lp": lp, "med": {m: _r(med[m], 5) for m in order}, "rows": rows,
         "margins": {k: list(v) for k, v in margins.items()}, "default_gate": default_gate, "agg": {}, "cells": [],
         "flag": {}, "pagg": {}, "diff_scale": dict(DIFF_SCALE)}
    for (row, k, br, size, e30), res in (pagg or {}).items():
        if res is None:
            continue
        d["pagg"]["|".join([row, k, br, size, "1" if e30 else "0"])] = {
            "n": res["n_cells"], "ref": res["ref"], "tl": res["tl"],
            "m": {m: {"run": s["n_run"], "mean": _r(s["mean"]), "cost": _r(s["cost"], 5), "d": _r(s["d"]), "lo": _r(s["lo"]),
                      "hi": _r(s["hi"]), "nb": s["n_both"], "dtl": _r(s.get("dtl")), "tlo": _r(s.get("tlo")), "thi": _r(s.get("thi"))}
                  for m, s in res["stats"].items()}}
    for (gate, lvl, me), agg in aggs.items():
        for (row, k, br, size), a in agg.items():
            key = gate_id(gate, k, lvl) + (":e30" if me else "") + "|" + "|".join([row, k, br, size])
            d["agg"][key] = {
                "n": a["n_cells"], "rec": {"u": a["rec"]["recommended"], "b": a["rec"]["budget"]},
                "m": {m: {"run": s["n_run"], "top": s["n_top"], "share": _r(s["share"]), "val": _r(s["mean_value"]),
                          "cost": _r(s["mean_cost"], 5)} for m, s in a["summary"].items()}}
    for row in rows:
        d["flag"][row] = sum(c["diff"]["low_err"] for c in cells if row == rows[-1] or c["row"] == row)
    for c in cells:
        g = {}
        for k in margins:
            for br in ("all", "nolp"):
                sig = c["gates"].get((k, br, "sig"))
                ni = c["gates"].get((k, br, gate_id("ni", k, DEFAULT_LEVEL)))
                if not sig:
                    continue
                g[f"{k}|{br}"] = {m: {"v": _r(v["value"]), "lo": _r(v["ci"][0]), "hi": _r(v["ci"][1]), "best": v["best"],
                                      "d": _r(v["diff"]), "dlo": _r(v["lo"]), "dhi": _r(v["hi"]), "ph": _r(v["p_holm"]),
                                      "lb": _r(ni[m]["lb"]) if ni and m in ni else None} for m, v in sig.items()}
        d["cells"].append({"row": c["row"], "task": c["task"], "model": c["model"], "g": g,
                           "cost": {m: _r(v, 5) for m, v in c["cost"].items()},
                           "n": max(i["n_items"] for i in c["info"].values()),
                           "units": {m: i["n_units"] for m, i in c["info"].items()},
                           "acc": {m: _r(i["accuracy"]) for m, i in c["info"].items()},
                           "nerr": c["diff"]["n_err"], "low": bool(c["diff"]["low_err"])})
    return d


def write_html(path: Path, cells, aggs, lp, order, med, default_gate: str = "pool", pagg=None) -> None:
    from analysis.map import FULL, MARGINS, MIN_ERR, POOLED, ROWS, SHORT, B
    from analysis.map_pool import POOL_B
    payload = build_payload(cells, aggs, lp, order, med, list(ROWS) + [POOLED], SHORT, FULL, MARGINS, MIN_ERR, default_gate, pagg)
    html = (TEMPLATE.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":"))).replace("__B__", f"{B:,}")
            .replace("__PB__", f"{POOL_B:,}"))
    path.write_text(html, encoding="utf-8")
