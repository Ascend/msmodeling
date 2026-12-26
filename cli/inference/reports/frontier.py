# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------


"""Offline performance frontier shared by the two single-device text-generate reports."""

FRONTIER_STYLE = """
#frontier{box-sizing:border-box;background:#fff;border:1px solid #e1e5eb;border-radius:14px;
margin:14px auto;padding:16px 18px;max-width:1360px;font-variant-numeric:tabular-nums}
#frontier *{box-sizing:border-box}
#frontier [hidden]{display:none!important}
#frontier h2{font-size:17px;font-weight:650;margin:0;letter-spacing:-.2px}
#frontier button,#frontier select,#frontier input{font:inherit;font-size:13px;color:inherit}
#frontier button,#frontier select,#frontier input[type=number]{border:1px solid #dce2ea;background:white;
border-radius:7px;padding:6px 9px;cursor:pointer}
#frontier input[type=number]{width:96px;cursor:text}
#frontier button[aria-pressed=true]{background:#172337;color:white;border-color:#172337}
#frontier :focus-visible{outline:2px solid #007e83;outline-offset:2px}
#frontier .pf-line,#frontier label{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
#frontier .pf-head{justify-content:space-between}
#frontier .pf-tools{gap:10px 18px;color:#4b5563;font-size:13px;margin:12px 0 9px}
#frontier select:disabled{appearance:none;opacity:1;cursor:default}
#frontier input[type=checkbox]{accent-color:#066e71;width:15px;height:15px;margin:0}
#frontier .pf-tools label:last-child{margin-left:auto;cursor:pointer}
#frontier .pf-body{display:grid;grid-template-columns:minmax(0,1fr) 258px;gap:16px;margin:10px 0}
#frontier .pf-body>div{min-width:0}
#frontier .pf-note{font-size:13px;color:#59667a;margin:0}
#frontier svg{height:clamp(320px,29vw,420px);width:100%;display:block;margin:0;overflow:visible}
#frontier svg text{font:12px system-ui,sans-serif;fill:#58677b}
#frontier svg .pf-tag{font-weight:650;fill:white;pointer-events:none}
#frontier .pf-point{cursor:pointer}
#frontier .pf-point:hover,#frontier .pf-point:focus{stroke:#192d45;stroke-width:2.5}
#frontier .pf-side{background:#f7f9fb;border:1px solid #e3e9ef;padding:12px;border-radius:11px;align-self:start}
#frontier .pf-side strong{font-size:14px}
#frontier .pf-list{max-height:308px;overflow:auto}
#frontier .pf-item{display:grid;width:100%;gap:4px;align-items:center;
grid-template-columns:minmax(0,1fr) 50px 73px;text-align:right;padding:8px 6px}
#frontier .pf-item span:first-child{text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#frontier .pf-cols{font-size:12px;color:#627287;margin-top:4px}
#frontier button.pf-item{border-color:transparent;background:transparent;font-size:13px}
#frontier button.pf-item:hover,#frontier button.pf-item[aria-pressed=true]{background:#e5edf3;color:#172337}
#frontier .pf-chip{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
#frontier .pf-summary{margin-top:6px;border-top:1px solid #dfe7ee;padding:10px 4px 0;color:#59667a;font-size:12px}
#frontier .pf-read{padding:10px 12px;border-radius:8px;background:#f3f8fa;min-height:40px;
font-size:13px;color:#23495c;overflow-wrap:anywhere}
@media(max-width:900px){#frontier{max-width:calc(100% - 16px);padding:12px}#frontier .pf-body{grid-template-columns:1fr}
#frontier .pf-list{max-height:165px}#frontier .pf-tools label:last-child{margin-left:0}
#frontier .pf-item{grid-template-columns:minmax(0,1fr) 75px 98px}}
"""

FRONTIER_PANEL = """
<section id="frontier" aria-label="性能前沿">
 <div class="pf-line pf-head"><h2 id="pf-title">性能前沿</h2><div id="pf-tabs" class="pf-line"></div></div>
 <div class="pf-line pf-tools">
  <label>横轴 <select id="pf-x"></select></label>
  <label>纵轴 <select id="pf-y"></select></label>
  <label id="pf-cost" hidden>美元 / 卡时 <input type="number" min="0" step="any" placeholder="填写成本" id="pf-price"></label>
  <label><input type="checkbox" id="pf-best" checked>只看最优点</label>
 </div>
 <p class="pf-note" id="pf-guide"></p>
 <div class="pf-body">
  <div id="pf-plot"></div>
  <div class="pf-side">
   <div class="pf-line pf-head"><strong id="pf-legend"></strong><button type="button" id="pf-reset">全部</button></div>
   <div class="pf-item pf-cols" id="pf-cols"></div>
   <div class="pf-list" id="pf-list"></div>
   <div class="pf-summary" id="pf-summary"></div>
  </div>
 </div>
 <div class="pf-read" id="pf-read" aria-live="polite"></div>
</section>
"""

FRONTIER_SCRIPT = r"""
(() => {
 const el=id=>document.getElementById("pf-"+id);
 const axis=typeof requestAxis!=="undefined"?requestAxis:null;
 const data=axis?.report||JSON.parse(document.getElementById("report-data").textContent);
 const lengthField=axis?.enabled?axis.bind(el("x").parentElement,update):null;
 const e2e=()=>el("x").value==="e2e";
 const multi=Array.isArray(data.strategies);
 const strategies=multi?data.strategies:[{name:"整网",num_devices:data.num_devices||data.tp_size}];
 const metrics=multi?data.metrics:[data.phase==="prefill"?"ttft":"itl"];
 const controls=[...document.querySelectorAll(".strategy-filter")];
 const colors=multi?controls.slice(1).map(b=>b.querySelector("i").style.background):["#087e83"];
 const positive=v=>Number.isFinite(v)&&v>0;
 const fmt=(v,n=2)=>v.toLocaleString("en-US",{maximumFractionDigits:n});
 const short=v=>v>=1e6?fmt(v/1e6)+"M":v>=1000?fmt(v/1000)+"k":fmt(+v.toPrecision(4),4);
 let phase=metrics.includes("itl")?"itl":metrics[0],focus=-1,pinned=null;
 let samples=[],series=[],xTitle,yTitle,latencyName,unit,oomCount;
 const plot=el("plot");
 const ns="http://www.w3.org/2000/svg";
 const svg=document.createElementNS(ns,"svg");
 svg.setAttribute("role","group");
 plot.replaceChildren(svg);

 function add(parent,tag,text,cls){
  const n=document.createElement(tag);
  if(cls)n.className=cls;
  n.textContent=text;
  parent.append(n);
  return n
 }
 function button(parent,title,on,action){
  const b=add(parent,"button",title);
  b.type="button";
  b.setAttribute("aria-pressed",on);
  b.onclick=action;
  return b
 }
 function options(id,items){
  const select=el(id);
  select.replaceChildren();
  for(const [value,title] of items)add(select,"option",title).value=value;
  select.disabled=items.length<2;
  select.onchange=update
 }
 function setup(){
  const previous=el("x").value,previousY=el("y").value;
  const prefill=phase==="ttft";
  const steps=!multi&&!prefill&&data.query_length>1&&!positive(data.average_tokens_per_step);
  latencyName=prefill?(multi?"TTFT":"整网时延"):steps?"Step 时延":"ITL";
  unit=steps?"步":"Token";
  const flow=prefill?"输入":steps?"请求步数":"输出";
  const xs=[["time",latencyName+" (ms)"]];
  if(!prefill)xs.unshift(["speed",steps?"单用户执行速度 (步/s)":"单用户生成速度 (tok/s/用户)"]);
  if(axis?.enabled)xs.unshift(["e2e",axis.label+" (tok/s/用户)"]);
  const ys=[["chip","单卡"+flow+"吞吐 ("+(steps?"步":"tok")+"/s/卡)"]];
  if(!steps)ys.push(["cost","每美元"+flow+" Token (tok/$)"]);
  options("x",xs);options("y",ys);
  if(ys.some(([key])=>key===previousY))el("y").value=previousY;
  if(xs.some(([key])=>key===previous))el("x").value=previous;
  el("tabs").replaceChildren();
  if(metrics.length>1){
   for(const [key,label] of [["itl","Decode"],["ttft","Prefill"]]){
    button(el("tabs"),label,phase===key,()=>{phase=key;setup()})
   }
  }
  const index=new Map(strategies.map((s,i)=>[s.name,i]));
  samples=data.points.map(p=>{
   const i=multi?index.get(p.strategy_name):0;
   const oom=multi?(prefill?p.prefill_oom:p.decode_oom):p.oom;
   // Strategy ITL already accounts for accepted speculative tokens.
   const ms=multi?p[phase+"_ms"]:p.latency_ms/(prefill?1:data.average_tokens_per_step||1);
   const speed=1000/ms;
   const tokens=prefill?(multi?data.input_length:data.query_length):1;
   const chip=p.batch_size*tokens*speed/strategies[i]?.num_devices;
   return {i,oom,ms,speed,chip,batch:p.batch_size,source:p}
  });
  update()
 }
 function bestPoints(group){
  // Recompute dominance for the current X metric, including the wait for the first token in E2E mode.
  const order=el("x").value==="time"?1:-1;
  const sorted=group.slice().sort((a,b)=>order*(a.x-b.x)||b.chip-a.chip);
  let best=0;
  return sorted.filter(p=>{
   if(p.chip<=best)return false;
   best=p.chip;return true
  })
 }
 function read(p){
  if(!p){
   el("read").textContent="点击圆点查看 Batch、时延与吞吐。"+(multi?"点击右侧策略可单独查看该曲线。":"");
   return
  }
  const values=[strategies[p.i].name,"Batch "+p.batch,latencyName+" "+fmt(p.ms,3)+" ms"];
  if(e2e())values.push(axis.reading(p.x));
  else if(phase==="itl")values.push("单用户 "+fmt(p.speed)+" "+unit+"/s");
  values.push("单卡 "+fmt(p.chip)+" "+unit+"/s");
  if(el("y").value==="cost"&&positive(p.y))values.push(fmt(p.y)+" Token/美元");
  el("read").textContent=values.join("   ·   ")
 }
 function select(index){
  focus=index;update()
 }
 function pin(p){
  pinned=p;read(p);
  for(const dot of svg.querySelectorAll(".pf-point")){
   dot.setAttribute("r",dot.dataset.key===p.i+"-"+p.batch?7:4.6)
  }
  if(!multi)for(const item of el("list").children)item.setAttribute("aria-pressed",+item.dataset.batch===p.batch)
 }
 function legend(groups,points,money){
  el("legend").textContent=multi?"策略峰值":"Batch 读数";
  el("reset").hidden=!multi;
  const cols=el("cols");
  cols.replaceChildren();
  const titles=[multi?"并行策略":"Batch",multi?"Batch":latencyName+" ms",money?"tok/$":unit==="步"?"步/s/卡":"TPS/卡"];
  for(const t of titles)add(cols,"span",t);
  const list=el("list");list.replaceChildren();
  function entry(i,name,p){
   const b=button(list,"",multi&&focus===i,()=>multi?select(focus===i?-1:i):pin(p));
   b.className="pf-item";
   b.title=name;
   if(!multi)b.dataset.batch=p.batch;
   const a=add(b,"span",name);
   const dot=document.createElement("i");
   dot.className="pf-chip";dot.style.background=colors[i];a.prepend(dot);
   add(b,"span",!p?"—":multi?p.batch:fmt(p.ms));
   add(b,"span",p&&positive(p.y)?short(p.y):"—");
  }
  if(multi){
   strategies.forEach((s,i)=>{
    const peak=groups[i].reduce((a,p)=>!a||p.chip>a.chip?p:a,null);
    entry(i,s.name,peak)
   })
  }else{
   for(const p of points.slice().sort((a,b)=>a.batch-b.batch))entry(0,p.batch,p)
  }
  const note="显示 "+points.length+" / "+series.reduce((n,g)=>n+g.total,0)+" 个有效点";
  el("summary").textContent=note+(oomCount?" · 已排除 "+oomCount+" 个 OOM":"")
 }
 function update(){
  pinned=null;
  const time=el("x").value==="time",money=el("y").value==="cost",price=el("price").valueAsNumber;
  el("cost").hidden=!money;
  if(lengthField)lengthField.hidden=!e2e();
  xTitle=el("x").selectedOptions[0].text;
  yTitle=el("y").selectedOptions[0].text;
  el("title").textContent=(e2e()?"端到端生成速度":xTitle.split(" (")[0])+"与"+yTitle.split(" (")[0];
  svg.setAttribute("aria-label",el("title").textContent);
  const note=e2e()?axis.guide()+"纵轴按当前阶段计算。":phase==="ttft"?"按本批输入 Token 数与执行时间折算。":
   unit==="步"?"缺少每步有效产出，按执行步数展示。":"单用户速度 = 1,000 ÷ ITL（毫秒）。";
  el("guide").textContent=note+(time?"越靠左上越好。":"越靠右上越好。")+
   (money?"每美元 Token 按单卡吞吐 × 3,600 ÷ 每卡时成本估算。":"折线连接各批次中速度与吞吐的最优点。")+
   (!multi&&!data.num_devices?" 按 TP = "+data.tp_size+" 估算卡数。":"");
  const groups=strategies.map(()=>[]);
  oomCount=0;
  for(const p of samples){
   if(p.oom||(e2e()&&(p.source.prefill_oom||(p.source.decode_oom&&!axis.rate(p.source))))){
    if(focus<0||focus===p.i)oomCount++;
    continue
   }
   if(!positive(p.ms)||!positive(p.chip))continue;
   p.x=e2e()?axis.rate(p.source):time?p.ms:p.speed;
   if(!positive(p.x))continue;
   p.y=money?(positive(price)?p.chip*3600/price:0):p.chip;
   groups[p.i].push(p)
  }
  series=[];
  groups.forEach((group,i)=>{
   if(focus>=0&&i!==focus)return;
   const best=bestPoints(group);
   series.push({i,best,total:group.length,points:el("best").checked?best:group})
  });
  const points=series.flatMap(g=>g.points);
  legend(groups,points,money);read(null);draw()
 }
 function mark(tag,attrs,text){
  const n=document.createElementNS(ns,tag);
  for(const [key,v] of Object.entries(attrs))n.setAttribute(key,v);
  if(text!=null)n.textContent=text;
  svg.append(n);return n
 }
 function draw(){
  svg.replaceChildren();
  const w=svg.clientWidth,h=svg.clientHeight;
  if(!w||!h)return;
  const points=series.flatMap(g=>g.points);
  const label=(x,y,t,anchor="middle")=>mark("text",{x,y,"text-anchor":anchor},t);
  if(!points.length||points.some(p=>!positive(p.y))){
   label(w/2,h/2,points.length?"请输入每卡每小时成本":"没有可绘制的有效点");return
  }
  const left=w<500?52:69,right=w-22,top=37,bottom=h-50;
  const lo=points.reduce((v,p)=>Math.min(v,p.x),Infinity);
  const hi=points.reduce((v,p)=>Math.max(v,p.x),0);
  const peak=points.reduce((v,p)=>Math.max(v,p.y),0);
  const dx=(hi-lo)*.055||hi*.06;
  const origin=Math.max(0,lo-dx),extent=hi+dx-origin;
  const step=10**Math.floor(Math.log10(peak/5))/2;
  const ceiling=Math.ceil(peak*1.08/5/step)*step*5;
  const x=p=>left+(right-left)*(p.x-origin)/extent;
  const y=p=>bottom-(bottom-top)*p.y/ceiling;
  const line=(a,b,c,d)=>mark("line",{x1:a,y1:b,x2:c,y2:d,stroke:"#e2e8ee"});
  label(left,16,yTitle,"start");label((left+right)/2,h-6,e2e()&&w<500?"端到端速度 (tok/s/用户)":xTitle);
  for(let i=0;i<=5;i++){
   const v=ceiling*i/5,row=y({y:v});
   line(left,row,right,row);label(left-9,row+4,short(v),"end")
  }
  const ticks=Math.max(2,Math.floor((right-left)/87));
  for(let i=0;i<=ticks;i++){
   const v=origin+extent*i/ticks,col=x({x:v});
   line(col,top,col,bottom);label(col,bottom+20,short(v))
  }
  const boxes=[];
  for(const {i,best} of series){
   if(!best.length)continue;
   if(best.length>1)mark("polyline",{points:best.map(p=>x(p)+","+y(p)).join(" "),
    fill:"none",stroke:colors[i],"stroke-width":2.3,"stroke-linejoin":"round"});
  }
  for(const {i,best} of series){
   if(!best.length)continue;
   const ends=multi?[best[best.length-1],best[0]]:best;
   for(const p of ends){
    const tag=mark("text",{class:"pf-tag"},multi?strategies[i].name:"B "+p.batch);
    const width=tag.getComputedTextLength()+14;
    const a=Math.min(right-width,Math.max(left,x(p)-width/2));
    const b=[y(p)-30,y(p)-54,y(p)+10].find(t=>t>=24&&t+21<bottom&&a>=left&&
     !boxes.some(r=>t<r.b+24&&t+24>r.b&&a<r.end&&a+width>r.a)&&
     !points.some(q=>x(q)>a-5&&x(q)<a+width+5&&y(q)>t-6&&y(q)<t+26));
    if(b===undefined){tag.remove();continue}
    if(b<y(p)-31)mark("line",{x1:x(p),y1:y(p),x2:x(p),y2:b+21,stroke:colors[i],"stroke-dasharray":"3 2"});
    boxes.push({a,b,end:a+width});
    mark("rect",{x:a,y:b,width,height:21,rx:5,fill:colors[i],"pointer-events":"none"});
    tag.setAttribute("x",a+7);tag.setAttribute("y",b+15);svg.append(tag);
    if(multi)break
   }
  }
  for(const {i,best,points:group} of series){
   const keep=new Set(best);
   for(const p of group){
    const title=strategies[i].name+" · Batch "+p.batch+" · "+xTitle+" "+fmt(p.x)+" · "+yTitle+" "+fmt(p.y);
    const n=mark("circle",{cx:x(p),cy:y(p),r:p===pinned?7:4.6,class:"pf-point",fill:colors[i],
     stroke:"white","stroke-width":1.4,opacity:keep.has(p)?1:0.4,tabindex:0,role:"button",
     "aria-label":title,"data-key":i+"-"+p.batch});
    const tip=document.createElementNS(ns,"title");tip.textContent=title;n.append(tip);
    n.onmouseenter=n.onfocus=()=>read(p);
    n.onmouseleave=n.onblur=()=>read(pinned);
    n.onclick=()=>pin(p);
    n.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();pin(p)}}
   }
  }
 }
 el("best").onchange=update;
 el("price").oninput=update;
 el("reset").onclick=()=>select(-1);
 setup();
 new ResizeObserver(draw).observe(plot)
})();
"""
