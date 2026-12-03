(() => {
  'use strict';
  const root = document.getElementById('wave-replay');
  if (!root) return;
  const data = JSON.parse(document.getElementById('wave-replay-data').textContent);
  const get = id => root.querySelector('#' + id);
  const svg = get('wave-stage');
  const controls = {mode:get('wave-mode'), origin:get('wave-origin'), model:get('wave-model'),
    horizon:get('wave-horizon'), hour:get('wave-hour'), speed:get('wave-speed'), truth:get('wave-truth')};
  let timer = null;
  const colors = {bg:'#081e2c', axis:'#98b1bd', grid:'#26404e', actual:'#57d4ca', predicted:'#ffbf69', inactive:'#385260'};
  const f = value => Number(value).toLocaleString(undefined,{maximumFractionDigits:0});
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const text = (x,y,t,size=13,color=colors.axis,extra='') => `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" ${extra}>${esc(t)}</text>`;
  const line = (x1,y1,x2,y2,color=colors.grid,extra='') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" ${extra}/>`;
  const chosen = () => data.forecasts[controls.origin.value][controls.model.value];
  function stop() { clearInterval(timer); timer=null; get('wave-play').textContent='Play'; }
  function limits() {
    const forecast = controls.mode.value === 'forecast';
    const origin = Number(controls.origin.value);
    controls.hour.min = forecast ? origin-6 : 0;
    controls.hour.max = forecast ? origin+Number(controls.horizon.value) : 168;
    root.querySelectorAll('[data-forecast-control]').forEach(el => el.hidden=!forecast);
  }
  function reset() { stop(); limits(); controls.hour.value=controls.mode.value==='forecast' ? controls.origin.value : 60; draw(); }
  function network(cx, cy, radius, times, hour, color, label, subtitle) {
    let html=text(cx-radius,cy-radius-30,label,19,'#f2f7f8')+text(cx-radius,cy-radius-10,subtitle,12);
    if (!times) return html + text(cx,cy,'Aggregate forecast only',17,'#f2f7f8','text-anchor="middle"') +
      text(cx,cy+24,'Choose a learned model or Recent rate for node replay.',12,colors.axis,'text-anchor="middle"');
    const pts = data.nodes.map(n=>[cx+n.x*radius,cy+n.y*radius]);
    for (const [a,b] of data.edges) html += line(...pts[a],...pts[b],'#41606e','stroke-width=".65" opacity=".38"');
    data.nodes.forEach((node,i)=>{
      const adopted=times[i]!==null && times[i]<hour;
      const recent=adopted && times[i]>=hour-1;
      const [x,y]=pts[i];
      if(recent) html+=`<circle cx="${x}" cy="${y}" r="9" fill="${color}" opacity=".18"/>`;
      html+=`<circle cx="${x}" cy="${y}" r="${recent?4.8:adopted?3.6:2.7}" fill="${adopted?color:colors.inactive}" stroke="${recent?'#ffffff':'none'}" stroke-width="1"><title>User ${node.id}; ${adopted?'adopted before this boundary':'not active at this boundary'}</title></circle>`;
    });
    return html;
  }
  function chart(x,y,w,h,first,last,series,maximum,cursor,label,origin=null,band=null) {
    const X=t=>x+(t-first)/(last-first)*w, Y=v=>y+h-v/maximum*h;
    let html=text(x,y-20,label,16,'#f2f7f8');
    for(let i=0;i<=4;i++) {
      const v=maximum*i/4, t=first+(last-first)*i/4;
      html+=line(x,Y(v),x+w,Y(v))+text(x-10,Y(v)+4,f(v),11,colors.axis,'text-anchor="end"');
      html+=text(X(t),y+h+22,String(Math.round(t)),11,colors.axis,'text-anchor="middle"');
    }
    if(origin!==null) {
      html+=`<rect x="${X(origin)}" y="${y}" width="${X(last)-X(origin)}" height="${h}" fill="#ffbf69" opacity=".045"/>`;
      html+=line(X(origin),y,X(origin),y+h,'#e5c697','stroke-dasharray="5 4"')+text(X(origin)+6,y+15,'Forecast begins',11,'#e5c697');
    }
    if(band) {
      const upper=band.hours.map((t,i)=>`${X(t)},${Y(band.high[i])}`);
      const lower=band.hours.map((t,i)=>`${X(t)},${Y(band.low[i])}`).reverse();
      html+=`<polygon points="${upper.concat(lower).join(' ')}" fill="${colors.predicted}" opacity=".16"/>`;
    }
    series.forEach(s=>{
      if(!s.values.length) return;
      const d=s.values.map(([t,v],i)=>`${i?'L':'M'}${X(t).toFixed(2)},${Y(v).toFixed(2)}`).join(' ');
      html+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width||2.5}" ${s.dash?'stroke-dasharray="6 4"':''}/>`;
    });
    html+=line(X(cursor),y,X(cursor),y+h,'#ffffff','opacity=".8" stroke-width="1.4"');
    html+=text(x+w/2,y+h+43,'Hour boundary since July 1, 2012 · UTC',12,colors.axis,'text-anchor="middle"');
    return html;
  }
  function draw() {
    const hour=Number(controls.hour.value), forecast=controls.mode.value==='forecast';
    const origin=Number(controls.origin.value), horizon=Number(controls.horizon.value);
    const actualTime = forecast && !controls.truth.checked ? Math.min(hour,origin) : hour;
    get('wave-readout').textContent=`Hour ${hour} · July ${1+Math.floor(hour/24)}, ${String(hour%24).padStart(2,'0')}:00 UTC`;
    let html=`<rect width="1100" height="650" rx="14" fill="${colors.bg}"/>`;
    html+=text(32,35,forecast?`${controls.model.value} · ${horizon}-hour forecast from hour ${origin}`:'Higgs diffusion · observed event replay',22,'#f2f7f8');
    if(!forecast) {
      html+=network(255,280,172,data.observed_times,hour,colors.actual,'Observed network','160 topology-selected users; fixed positions');
      const values=data.new.map((v,i)=>[i,v]);
      html+=chart(555,145,495,280,0,168,[{values,color:'#456570',width:1.5},
        {values:values.filter(v=>v[0]<=hour),color:colors.actual}],Math.ceil(Math.max(...data.new)/50)*50,hour,'New first-time retweeters / hour');
      html+=text(75,520,`${f(data.observed[hour])} / ${f(data.n_nodes)} users have adopted`,23,'#f2f7f8');
      html+=text(75,551,`${f(data.new[hour])} first-time retweeters in the hour ending here`,16,colors.actual);
      html+=text(75,598,'Bright halo = adopted in the last hour. Edges show possible influence routes, not verified transmissions.',13);
      get('wave-note').textContent='Observed replay of the full week. The gray curve supplies retrospective context; the teal trace follows the playhead. No model is being evaluated in this view.';
    } else {
      const sample=chosen(), end=origin+horizon, start=origin-6;
      html+=network(255,219,115,data.observed_times,actualTime,colors.actual,
        controls.truth.checked?'Observed adopters':'Observed through origin',
        controls.truth.checked?'Held-out observations are revealed for comparison':'Future observations are hidden');
      html+=network(805,219,115,sample.times,hour,colors.predicted,
        sample.times?'One simulated trajectory':'Aggregate model',
        sample.times?'Fixed random draw #1; not the ensemble mean':'IC/LT node histories are not recorded');
      const obs=Array.from({length:end-start+1},(_,i)=>[start+i,data.new[start+i]])
        .filter(([t])=>controls.truth.checked || t<=origin);
      const pred=Array.from({length:horizon},(_,i)=>[origin+i+1,sample.new_mean[i+1]]);
      const yMax=Math.max(5,...obs.map(v=>v[1]),...sample.new_p90.slice(1,horizon+1));
      const maximum=Math.ceil(yMax/5)*5;
      const band={hours:pred.map(v=>v[0]),low:sample.new_p10.slice(1,horizon+1),high:sample.new_p90.slice(1,horizon+1)};
      html+=chart(80,420,950,140,start,end,[{values:obs,color:colors.actual},{values:pred,color:colors.predicted}],
        maximum,hour,'New first-time retweeters / hour · ensemble mean & 10–90% simulation band',origin,band);
      const index=Math.max(0,Math.min(horizon,hour-origin));
      const actual=controls.truth.checked || hour<=origin ? f(data.observed[actualTime]) : 'hidden';
      const predicted=hour<origin ? f(data.observed[hour]) : f(sample.mean[index]);
      html+=text(80,365,`Observed cumulative: ${actual}`,15,colors.actual);
      html+=text(590,365,`Predicted cumulative mean: ${predicted}`,15,colors.predicted);
      get('wave-note').textContent=`Training and state initialization stop strictly before hour ${origin}. From that point, ${controls.model.value} receives no true future activity. Network: one draw on 160 shown users. Chart: all ${f(data.n_nodes)} users averaged over ${data.runs} draws. Controls replay precomputed results; they do not retrain.`;
    }
    html+=text(1068,628,`Hour ${hour} · first RT = adoption`,12,colors.axis,'text-anchor="end"');
    svg.innerHTML=html;
    svg.setAttribute('aria-label', `${forecast?'Forecast':'Observed replay'} at hour ${hour}`);
  }
  get('wave-play').addEventListener('click',()=>{
    if(timer) return stop();
    if(Number(controls.hour.value)>=Number(controls.hour.max)) controls.hour.value=controls.hour.min;
    get('wave-play').textContent='Pause';
    timer=setInterval(()=>{
      controls.hour.value=Number(controls.hour.value)+1; draw();
      if(Number(controls.hour.value)>=Number(controls.hour.max)) stop();
    },700/Number(controls.speed.value));
  });
  get('wave-reset').addEventListener('click',reset);
  controls.hour.addEventListener('input',()=>{stop();draw();});
  for(const key of ['mode','origin','horizon']) controls[key].addEventListener('change',reset);
  controls.model.addEventListener('change',()=>{stop();draw();});
  controls.truth.addEventListener('change',draw);
  controls.speed.addEventListener('change',stop);
  get('wave-demo').addEventListener('click',()=>{
    controls.mode.value='forecast'; controls.origin.value='96'; controls.model.value='Momentum GNN'; reset();
  });
  function download(blob,name) {
    const url=URL.createObjectURL(blob), a=document.createElement('a'); a.href=url; a.download=name;
    document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  const filename=()=>`higgs-${controls.mode.value}-h${controls.hour.value}`;
  get('wave-svg').addEventListener('click',()=>download(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}),filename()+'.svg'));
  get('wave-png').addEventListener('click',()=>{
    const xml=new XMLSerializer().serializeToString(svg), url=URL.createObjectURL(new Blob([xml],{type:'image/svg+xml'}));
    const img=new Image();
    img.onload=()=>{
      const canvas=document.createElement('canvas');canvas.width=2200;canvas.height=1300;
      canvas.getContext('2d').drawImage(img,0,0,2200,1300);
      URL.revokeObjectURL(url);
      canvas.toBlob(blob=>{if(blob) download(blob,filename()+'.png');},'image/png');
    };
    img.onerror=()=>{URL.revokeObjectURL(url);get('wave-note').textContent='PNG export failed in this browser. Use Download SVG or a screenshot instead.';};
    img.src=url;
  });
  limits();controls.hour.value=60;draw();
})();
