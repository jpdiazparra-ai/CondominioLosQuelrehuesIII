'use strict';
const D=JSON.parse(document.getElementById('board-data').textContent),$=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const money=v=>v===null||v===undefined?'Sin informar':new Intl.NumberFormat('es-CL',{style:'currency',currency:'CLP',maximumFractionDigits:0}).format(v);
const number=v=>new Intl.NumberFormat('es-CL').format(v);
const when=v=>v?v.slice(8,10)+'/'+v.slice(5,7)+'/'+v.slice(0,4):'Sin fecha';
const sum=(rows,field='amount')=>rows.reduce((total,r)=>total+(r[field]??0),0);
const norm=v=>String(v??'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();
const labelYear=v=>v==='all'?'Todos los años al corte':v==='undated'?'Movimientos sin fecha':v+(v===D.meta.asOf.slice(0,4)?' · hasta '+when(D.meta.asOf):' · histórico registrado');
const C=__BOARD_COLORS__;
let year='all',generation=0,charts=[];
const chooseYear=rows=>rows.filter(r=>r.inCash&&(year==='all'||(r.date?r.date.slice(0,4):'undated')===year));
const td=(value,cls='')=>'<td'+(cls?' class="'+cls+'"':'')+'>'+esc(value)+'</td>';
const amount=(v)=>td(money(v),'number'+(v<0?' negative':''));
function emptyRows(columns,text='No hay registros para esta selección.'){return '<tr><td colspan="'+columns+'" class="muted">'+esc(text)+'</td></tr>'}
function aggregate(rows,key,value){const totals=new Map();for(const r of rows)totals.set(r[key],(totals.get(r[key])||0)+value(r));return [...totals].map(([name,total])=>({name,total})).sort((a,b)=>b.total-a.total||a.name.localeCompare(b.name,'es'));}
function chart(id,data,layout={},message='No hay movimientos fechados para esta selección.'){
 const el=$(id);if(!data.length){if(el.data)Plotly.purge(el);el.innerHTML='<div class="empty">'+esc(message)+'</div>';return Promise.resolve();}
 if(!el.data)el.innerHTML='';
 const base={autosize:true,height:el.clientHeight||330,paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{family:'Arial, sans-serif',color:'#647e8d',size:11},separators:',.',margin:{l:65,r:15,t:18,b:60},legend:{orientation:'h',y:1.13,x:0,font:{size:10}},xaxis:{showgrid:false,automargin:true},yaxis:{gridcolor:'#e9eff2',zerolinecolor:'#c8d4db',automargin:true,title:{text:'CLP'},tickformat:',.2~s'},...layout};
 const task=Plotly.react(el,data,base,{responsive:true,displaylogo:false,scrollZoom:false});charts.push(task);return task;
}
function bars(entries,color){return [{type:'bar',orientation:'h',x:entries.map(r=>r.total),y:entries.map(r=>r.name),customdata:entries.map(r=>r.name),marker:{color},hovertemplate:'%{customdata}<br>%{x:$,.0f}<extra></extra>'}];}
function barLayout(entries=[]){return {showlegend:false,margin:{l:12,r:25,t:8,b:35},xaxis:{title:'CLP',gridcolor:'#e9eff2',tickformat:',.2~s',automargin:true},yaxis:{autorange:'reversed',automargin:true,showgrid:false,tickmode:'array',tickvals:entries.map(r=>r.name),ticktext:entries.map(r=>r.name.length>26?r.name.slice(0,25)+'…':r.name)}};}
function init(){
 $('cutoff').textContent=when(D.meta.asOf);$('revision').textContent='Datos '+D.meta.revision;
 $('scope').textContent='Posición global al '+when(D.meta.asOf)+'. No cambia al filtrar los detalles del informe.';
 $('footer-cut').textContent='Consulta de la fuente: '+D.meta.capturedAt+' · Santiago · Corte de datos '+D.meta.revision+' · Corte financiero '+when(D.meta.asOf);
 const s=D.summary,items=[['Ingresos registrados al corte',s.income,'Libro Ingresos · montos con signo'],['Egresos pagados · bruto',s.expenses,'Costos negativos con Estado Pagado'],['Reintegros recibidos',s.refunds,'Costos positivos con Estado Pagado'],['Caja calculada al corte',s.cash,'Ingresos + reintegros − egresos'],['Compromisos por pagar',s.pending,'Fuente operativa · sin duplicar auxiliares'],['Caja tras pagar compromisos',s.cashAfterPending,'Escenario de salida, no pago realizado']];
 $('summary-kpis').innerHTML=items.map(([label,value,note])=>'<article class="metric"><small>'+esc(label)+'</small><strong>'+esc(money(value))+'</strong><span>'+esc(note)+'</span></article>').join('');
 $('cash-equation').textContent=money(s.income)+' de ingresos + '+money(s.refunds)+' de reintegros − '+money(s.expenses)+' de egresos = '+money(s.cash)+' de caja calculada. Al cubrir '+money(s.pending)+' pendientes, el saldo estimado sería '+money(s.cashAfterPending)+'.';
 $('year').innerHTML='<option value="all">Todos los años al corte</option>'+D.years.map(y=>'<option value="'+esc(y)+'">'+esc(labelYear(y))+'</option>').join('')+(D.annual.some(r=>r.year==='undated')?'<option value="undated">Sin fecha</option>':'');
 for(const [id,key,title] of [['provider','provider','Todos los proveedores'],['category','category','Todos los centros']]){
  const values=[...new Set(D.costs.filter(r=>r.inCash).map(r=>r[key]))].sort((a,b)=>a.localeCompare(b,'es'));
  $(id).innerHTML='<option value="">'+title+'</option>'+values.map(v=>'<option value="'+esc(v)+'">'+esc(v)+'</option>').join('');
 }
 $('pending-total').textContent=money(s.pending);
 $('pending-note').textContent='Fuente operativa: '+D.meta.providerSource+'. Es el saldo abierto de la publicación completa; no se filtra por año ni por proveedor en los gráficos de pagos. Se mantiene separado de la caja realizada.';
 const pending=D.costs.filter(r=>r.state==='No pagado'&&r.pending>0);
 if(D.meta.hasCostStatus){
  $('pending-table').querySelector('thead').innerHTML='<tr><th>ID</th><th>Fecha registrada</th><th>Proveedor</th><th>Centro / detalle</th><th class="number">Pendiente</th><th>Referencia</th></tr>';
  $('pending-table').querySelector('tbody').innerHTML=pending.map(r=>'<tr>'+td(r.id)+td(when(r.date))+td(r.provider)+td(r.category+(r.detail?' · '+r.detail:''))+amount(r.pending)+td('Costos · fila '+r.row)+'</tr>').join('')||emptyRows(6,'No hay costos negativos con Estado No pagado.');
 }else{
  $('pending-table').querySelector('thead').innerHTML='<tr><th>ID</th><th>Motivo / referencia</th><th class="number">Pendiente</th><th>Fila del auxiliar</th></tr>';
  $('pending-table').querySelector('tbody').innerHTML=D.auxProviders.filter(r=>r.pending!==null&&r.pending>0).map(r=>'<tr>'+td(r.id)+td(r.reference)+amount(r.pending)+td(r.row)+'</tr>').join('')||emptyRows(4);
 }
 $('aux-table').querySelector('tbody').innerHTML=D.auxProviders.map(r=>'<tr>'+td(r.id)+td(r.reference)+amount(r.budget)+amount(r.paid)+amount(r.pending)+td(r.row)+'</tr>').join('')||emptyRows(6);
 $('aux-comparison').textContent='Pendiente auxiliar: '+money(s.auxPending)+' · Pendiente operativo: '+money(s.pending)+' · Diferencia: '+money(s.pending-s.auxPending)+'. Estos saldos se comparan; no se suman.';
 const q=D.quality;
 const observations=[],unmatched=D.checks.filter(r=>r.Estado!=='Coincide').length;
 if(q.missingAmounts)observations.push(number(q.missingAmounts)+' registro(s) sin monto válido: los totales corresponden a los importes que se pueden calcular.');
 if(Math.abs(s.pending-s.auxPending)>.01)observations.push('Pendiente operativo '+money(s.pending)+' frente a '+money(s.auxPending)+' en el auxiliar de proveedores; revisar la diferencia, sin sumar ambos saldos.');
 if(unmatched)observations.push(number(unmatched)+' conciliación(es) del histórico publicado por revisar.');
 if(observations.length){$('source-attention').hidden=false;$('source-attention').innerHTML='<b>Observaciones del corte.</b> '+observations.map(esc).join(' ')+' <a href="#control">Ver controles y referencias ↓</a>';}

 $('quality').innerHTML=[['Movimientos realizados sin fecha',q.undatedCount,'Se mantienen en caja, fuera del calendario.'],['Movimientos futuros excluidos',q.futureCount,'Ingresos y costos pagados posteriores al corte.'],['Registros sin monto válido',q.missingAmounts,'Se conservan para revisión, sin completar con cero.'],['Costos sin estado reconocido',q.unclassifiedCosts,'Fuera de caja y de compromisos hasta clasificar.']].map(([name,n,note])=>'<div>'+esc(name)+'<b>'+number(n)+'</b>'+esc(note)+'</div>').join('');
 const exceptions=[...D.income.map(r=>({...r,book:'Ingresos'})),...D.costs.map(r=>({...r,book:'Costos'}))].filter(r=>r.amount===null||r.state==='Sin clasificar'||r.state==='No pagado'&&r.amount>0||r.future&&['Recibido','Pagado'].includes(r.state));
 $('exceptions-table').querySelector('tbody').innerHTML=exceptions.map(r=>'<tr>'+td(r.book)+td(r.id)+td(when(r.date))+td(r.state)+amount(r.amount)+td(r.amount===null?'Sin monto válido':r.state==='Sin clasificar'?'Estado sin clasificar':r.state==='No pagado'?'Reintegro No pagado; no es caja ni deuda':'Fecha posterior al corte')+'</tr>').join('')||emptyRows(6,'No hay exclusiones de caja por estas causas.');
 $('checks-table').querySelector('tbody').innerHTML=D.checks.map(r=>'<tr>'+td(r.Control)+amount(r.Calculado)+amount(r.Publicado)+amount(r.Diferencia)+td(r.Estado)+'</tr>').join('')||emptyRows(5);
 $('alerts').innerHTML=D.alerts.map(v=>'<li>'+esc(v)+'</li>').join('');
 $('sources').innerHTML=D.meta.sources.map(r=>'<a target="_blank" rel="noopener noreferrer" href="'+esc(r.url)+'">'+esc(r.sheet)+' ↗</a>').join('');
 $('year').onchange=()=>{year=$('year').value;draw()};
 for(const id of ['provider','category','cost-query'])$(id).addEventListener(id==='cost-query'?'input':'change',draw);
 $('income-query').addEventListener('input',draw);
 $('reset-cost').onclick=()=>{$('provider').value='';$('category').value='';$('cost-query').value='';draw()};
 $('annual-table').querySelector('tbody').onclick=e=>{const row=e.target.closest('[data-year]');if(row){year=row.dataset.year;$('year').value=year;draw()}};
 $('print').onclick=()=>{const closed=[...document.querySelectorAll('details:not([open])')];closed.forEach(el=>el.open=true);window.addEventListener('afterprint',()=>closed.forEach(el=>el.open=false),{once:true});window.print()};
 draw();
}
function draw(){
 const epoch=++generation;charts=[];window.__boardReady=false;
 const income=chooseYear(D.income),paid=chooseYear(D.costs),expenses=paid.filter(r=>r.amount<0),refunds=paid.filter(r=>r.amount>0);
 const p={income:sum(income),expenses:-sum(expenses),refunds:sum(refunds)};p.net=p.income+p.refunds-p.expenses;
 $('period-title').textContent=labelYear(year);
 $('period-kpis').innerHTML=[['Ingresos del período',p.income],['Egresos pagados',p.expenses],['Reintegros del período',p.refunds],['Flujo neto del período',p.net]].map(([label,value])=>'<div class="period-metric"><small>'+esc(label)+'</small><strong>'+esc(money(value))+'</strong></div>').join('');
 const annual=D.annual.filter(r=>r.year!=='undated'),opacity=annual.map(r=>year==='all'||r.year===year?1:.35);
 chart('annual-chart',annual.length?[
  {type:'bar',name:'Ingresos',x:annual.map(r=>r.year),y:annual.map(r=>r.income),customdata:annual.map(r=>r.year),marker:{color:C.income,opacity},hovertemplate:'%{x}<br>Ingresos: %{y:$,.0f}<extra></extra>'},
  {type:'bar',name:'Egresos pagados',x:annual.map(r=>r.year),y:annual.map(r=>r.expenses),customdata:annual.map(r=>r.year),marker:{color:C.expenses,opacity},hovertemplate:'%{x}<br>Egresos: %{y:$,.0f}<extra></extra>'},
  {type:'bar',name:'Reintegros',x:annual.map(r=>r.year),y:annual.map(r=>r.refunds),customdata:annual.map(r=>r.year),marker:{color:C.refunds,opacity},hovertemplate:'%{x}<br>Reintegros: %{y:$,.0f}<extra></extra>'}
 ]:[],{barmode:'group',bargap:.28,xaxis:{type:'category',showgrid:false}}).then(()=>{
  const el=$('annual-chart');if(!el.data)return;el.removeAllListeners('plotly_click');el.removeAllListeners('plotly_doubleclick');
  el.on('plotly_click',event=>{year=event.points[0].customdata;$('year').value=year;draw()});el.on('plotly_doubleclick',()=>{year='all';$('year').value='all';draw()});
 });
 $('annual-table').querySelector('tbody').innerHTML=D.annual.map(r=>'<tr data-year="'+esc(r.year)+'"'+(year===r.year?' class="chosen"':'')+'>'+td(r.year==='undated'?'Sin fecha':labelYear(r.year))+amount(r.income)+amount(r.expenses)+amount(r.refunds)+amount(r.net)+td(number(r.transactions),'number')+'</tr>').join('')||emptyRows(6);
 $('annual-table').querySelector('tfoot').innerHTML='<tr>'+td('TOTAL AL CORTE')+amount(D.summary.income)+amount(D.summary.expenses)+amount(D.summary.refunds)+amount(D.summary.cash)+td(number(D.annual.reduce((t,r)=>t+r.transactions,0)),'number')+'</tr>';
 const months=new Map();
 for(const r of [...income,...paid])if(r.date){const key=r.date.slice(0,7);if(!months.has(key))months.set(key,{month:key,income:0,expenses:0,refunds:0});}
 for(const r of income)if(r.date)months.get(r.date.slice(0,7)).income+=r.amount;
 for(const r of paid)if(r.date){const m=months.get(r.date.slice(0,7));if(r.amount<0)m.expenses-=r.amount;else m.refunds+=r.amount;}
 const keys=[...months.keys()].sort();if(keys.length){let current=keys[0];const last=keys[keys.length-1];while(current<=last){if(!months.has(current))months.set(current,{month:current,income:0,expenses:0,refunds:0});const [y,m]=current.split('-').map(Number);current=(m===12?y+1:y)+'-'+String(m===12?1:m+1).padStart(2,'0');}}
 let running=0;const monthly=[...months.values()].sort((a,b)=>a.month.localeCompare(b.month)).map(r=>({...r,net:r.income+r.refunds-r.expenses,running:running+=r.income+r.refunds-r.expenses}));
 const monthNames=['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic'],step=Math.max(1,Math.ceil(monthly.length/10));
 const monthAxis={type:'category',tickmode:'array',tickvals:monthly.filter((r,i)=>i%step===0).map(r=>r.month),ticktext:monthly.filter((r,i)=>i%step===0).map(r=>monthNames[Number(r.month.slice(5))-1]+' '+r.month.slice(0,4)),showgrid:false};
 chart('monthly-chart',monthly.length?[
  {type:'bar',name:'Ingresos',x:monthly.map(r=>r.month),y:monthly.map(r=>r.income),marker:{color:C.income},hovertemplate:'%{x}<br>%{y:$,.0f}<extra>Ingresos</extra>'},
  {type:'bar',name:'Egresos',x:monthly.map(r=>r.month),y:monthly.map(r=>-r.expenses),marker:{color:C.expenses},hovertemplate:'%{x}<br>%{y:$,.0f}<extra>Egresos pagados</extra>'},
  {type:'bar',name:'Reintegros',x:monthly.map(r=>r.month),y:monthly.map(r=>r.refunds),marker:{color:C.refunds},hovertemplate:'%{x}<br>%{y:$,.0f}<extra>Reintegros</extra>'}
 ]:[],{barmode:'relative',xaxis:monthAxis});
 chart('net-chart',monthly.length?[{type:'scatter',mode:'lines+markers',name:'Flujo acumulado',x:monthly.map(r=>r.month),y:monthly.map(r=>r.running),line:{color:C.cash,width:3},marker:{size:5},hovertemplate:'%{x}<br>Acumulado: %{y:$,.0f}<extra></extra>'}]:[],{showlegend:false,xaxis:monthAxis});
 const undatedIn=sum(income.filter(r=>!r.date)),undatedCost=sum(paid.filter(r=>!r.date));
 $('monthly-note').textContent='El acumulado comienza en cero y no incluye saldo inicial. Sin asignación mensual en esta selección: '+money(undatedIn)+' de ingresos y '+money(undatedCost)+' de costos firmados. Estos importes sí forman parte de los indicadores del período.';
 const provider=$('provider').value,category=$('category').value,query=norm($('cost-query').value.trim());
 const costShown=paid.filter(r=>(!provider||r.provider===provider)&&(!category||r.category===category)&&(!query||norm([r.id,r.provider,r.category,r.detail,r.row].join(' ')).includes(query))).sort((a,b)=>(b.date||'').localeCompare(a.date||'')||a.id.localeCompare(b.id));
 const shownOut=costShown.filter(r=>r.amount<0),shownRefund=costShown.filter(r=>r.amount>0);
 $('cost-context').textContent=labelYear(year)+' · '+number(costShown.length)+' registros · Egresos: '+money(-sum(shownOut))+' · Reintegros: '+money(sum(shownRefund))+'. El filtro de detalle no altera la caja global ni los compromisos pendientes.';
 let providers=aggregate(shownOut,'provider',r=>-r.amount);if(providers.length>10)providers=[...providers.slice(0,10),{name:'Otros proveedores',total:providers.slice(10).reduce((t,r)=>t+r.total,0)}];
 chart('supplier-chart',providers.length?bars(providers,C.cash):[],barLayout(providers),'No hay egresos pagados para estos filtros.').then(()=>{const el=$('supplier-chart');if(!el.data)return;el.removeAllListeners('plotly_click');el.on('plotly_click',e=>{const chosen=e.points[0].customdata;if([...$('provider').options].some(o=>o.value===chosen)){$('provider').value=chosen;draw()}})});
 const categories=aggregate(shownOut,'category',r=>-r.amount);chart('category-chart',categories.length?bars(categories,C.expenses):[],barLayout(categories),'No hay egresos pagados para estos filtros.');
 $('cost-table').querySelector('tbody').innerHTML=costShown.map(r=>'<tr>'+td(r.id)+td(when(r.date))+td(r.provider)+td(r.category)+td(r.detail||'Sin detalle')+amount(r.amount<0?-r.amount:0)+amount(r.amount>0?r.amount:0)+td('Costos · fila '+r.row+(r.originRow?' · origen '+r.originRow:''))+'</tr>').join('')||emptyRows(8);
 const incomeGroups=aggregate(income,'category',r=>r.amount);chart('income-chart',incomeGroups.length?bars(incomeGroups,C.income):[],barLayout(incomeGroups),'No hay ingresos para este período.');
 const iq=norm($('income-query').value.trim());const incomeShown=income.filter(r=>!iq||norm([r.id,r.parcel,r.owner,r.category,r.row].join(' ')).includes(iq)).sort((a,b)=>(b.date||'').localeCompare(a.date||'')||a.id.localeCompare(b.id));
 $('income-context').textContent=number(incomeShown.length)+' movimientos en la tabla · '+money(sum(incomeShown))+' · '+labelYear(year)+'. La búsqueda no modifica el gráfico ni los totales del período.';
 $('income-table').querySelector('tbody').innerHTML=incomeShown.map(r=>'<tr>'+td(r.id)+td(when(r.date))+td(r.parcel)+td(r.owner)+td(r.category)+amount(r.amount)+td('Ingresos · fila '+r.row+(r.originRow?' · origen '+r.originRow:''))+'</tr>').join('')||emptyRows(7);
 Promise.all(charts).then(()=>{if(epoch===generation)window.__boardReady=true}).catch(error=>{$('report-error').textContent='No se pudo preparar un gráfico: '+error.message});
}
try{init()}catch(error){$('report-error').textContent='No se pudo preparar el informe: '+error.message;throw error;}
