"""Editable board presentation, sharing the HTML report's data and financial cut.

The web app generates this deck in Python without a Node service. Complete
transaction annexes and speaker notes preserve every record from the HTML.
"""
from collections import defaultdict
from io import BytesIO
import json
import math

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE,XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches,Pt

from board_report import board_data,cutoff_day
from board_theme import PALETTE as P


def build_board_pptx(snapshot,as_of=None):
    d=board_data(snapshot,as_of);s=d['summary'];q=d['quality']
    deck=Presentation();deck.slide_width=Inches(13.333);deck.slide_height=Inches(7.5)
    deck.core_properties.title='Condominio Los Queltehues III · Informe para junta directiva'
    deck.core_properties.author='Administración · Condominio Los Queltehues III'
    day=d['meta']['asOf'];cut=day[8:10]+'/'+day[5:7]+'/'+day[:4]
    links=[];appendix_links=[]
    def color(value):return RGBColor.from_string(P.get(value,value).lstrip('#'))
    def money(v):
        return 'Sin informar' if v is None or not math.isfinite(float(v)) else '$'+f'{v:,.0f}'.replace(',','.')
    def date(v):return v[8:10]+'/'+v[5:7]+'/'+v[:4] if v else 'Sin fecha'
    def text(sl,x,y,w,h,value,size=16,tone='ink',bold=False):
        sh=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.word_wrap=True
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        for i,line in enumerate(str(value).split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color(tone);p.space_after=Pt(7)
        return sh
    def rect(sl,x,y,w,h,tone):
        sh=sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
        style=sh._element.find(qn('p:style'))
        if style is not None:sh._element.remove(style)
        sh.fill.solid();sh.fill.fore_color.rgb=color(tone);sh.line.fill.background();return sh
    def slide(title,subtitle,section='INFORME EJECUTIVO'):
        sl=deck.slides.add_slide(deck.slide_layouts[6]);sl.background.fill.solid();sl.background.fill.fore_color.rgb=color('paper')
        text(sl,.5,.24,11,.24,'LOS QUELTEHUES III  /  JUNTA DIRECTIVA  /  '+section,9,'muted',True)
        text(sl,.5,.78,12.25,.75,title,27,'navy',True);text(sl,.5,1.54,12.25,.48,subtitle,12,'muted')
        rect(sl,.5,2.15,.8,.035,'accent');rect(sl,.5,7.01,12.3,.012,'line')
        text(sl,.5,7.11,10.9,.22,'Corte financiero '+cut+' · Fuente consultada '+d['meta']['capturedAt']+' · Revisión '+d['meta']['revision'],8,'muted')
        text(sl,12.05,7.09,.75,.24,str(len(deck.slides)).zfill(2)+' / TOTAL',9,'muted')
        sl.notes_slide.notes_text_frame.text='Mismo corte y criterios que el informe HTML. '+subtitle
        return sl
    def note(sl,value):text(sl,.6,6.48,12.05,.4,value,10,'muted')
    def cards(sl,items,y=2.5):
        w=12.25/len(items)
        for i,(label,value,caption,tone) in enumerate(items):
            x=.5+i*w;rect(sl,x,y,w-.12,1.17,'surface');rect(sl,x,y,w-.12,.035,tone)
            text(sl,x+.14,y+.12,w-.4,.25,label,10,'muted',True)
            text(sl,x+.14,y+.46,w-.4,.4,value,25,tone,True)
            text(sl,x+.14,y+.92,w-.4,.22,caption,9,'muted')
    def table(sl,headers,rows,x=.6,y=2.55,w=12.1,h=3.5,ratios=None,size=11):
        tbl=sl.shapes.add_table(len(rows)+1,len(headers),Inches(x),Inches(y),Inches(w),Inches(h)).table
        if ratios:
            for col,r in zip(tbl.columns,ratios):col.width=Inches(w*r/sum(ratios))
        for i,row in enumerate([headers,*rows]):
            for j,val in enumerate(row):
                cell=tbl.cell(i,j);cell.text=str(val);cell.fill.solid();cell.fill.fore_color.rgb=color('navy' if i==0 else 'paper' if i%2==0 else 'surface')
                cell.margin_top=cell.margin_bottom=Inches(.04);cell.margin_left=cell.margin_right=Inches(.08)
                for p in cell.text_frame.paragraphs:
                    p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=i==0;p.font.color.rgb=color('#FFFFFF' if i==0 else 'ink');p.space_after=Pt(0)
        return tbl
    def chart(sl,labels,series,x=.6,y=2.45,w=12.1,h=3.75,horizontal=False,line=False):
        cd=CategoryChartData();cd.categories=[str(v) for v in labels]
        for name,values,tone in series:cd.add_series(name,[float(v)/1e6 for v in values])
        chart_type=XL_CHART_TYPE.LINE if line else XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        c=sl.shapes.add_chart(chart_type,Inches(x),Inches(y),Inches(w),Inches(h),cd).chart
        c.has_legend=len(series)>1
        if c.has_legend:c.legend.position=XL_LEGEND_POSITION.BOTTOM;c.legend.include_in_layout=False;c.legend.font.size=Pt(10)
        c.category_axis.tick_labels.font.name='Aptos';c.category_axis.tick_labels.font.size=Pt(10)
        c.value_axis.tick_labels.font.size=Pt(10);c.value_axis.tick_labels.number_format='#,##0.0'
        c.value_axis.has_title=True;c.value_axis.axis_title.text_frame.text='Millones de CLP'
        for ser,(_,values,tone) in zip(c.series,series):
            ser.format.line.color.rgb=color(tone)
            if not line:ser.format.fill.solid();ser.format.fill.fore_color.rgb=color(tone)
        if horizontal:c.category_axis.reverse_order=True
        elif len(labels)>12:
            skip=OxmlElement('c:tickLblSkip');skip.set('val',str(math.ceil(len(labels)/12)));c.category_axis._element.append(skip)
        return c
    def group(rows,key,amount):
        values=defaultdict(float)
        for r in rows:values[r[key]]+=amount(r)
        return sorted(values.items(),key=lambda v:(-v[1],v[0]))
    def reference(sl,rows):sl.notes_slide.notes_text_frame.text+='\n\nRegistros completos:\n'+json.dumps(rows,ensure_ascii=False,indent=2)
    def clip(value,length):
        value=str(value);return value if len(value)<=length else value[:length-1]+'…'

    sl=slide('Gestión financiera del condominio','Ingresos, egresos y compromisos al '+cut,'PORTADA')
    rect(sl,.5,2.45,8.2,3.5,'navy');text(sl,.85,2.8,7.4,.3,'CONDOMINIO LOS QUELTEHUES III',12,'#D3DFE0',True)
    text(sl,.85,3.42,7.2,1.25,'Una base común para\nrevisar cifras y acordar prioridades',29,'#FFFFFF',True)
    text(sl,.85,5.1,7.2,.45,'Corte de datos '+d['meta']['revision']+' · CLP nominales',14,'#D3DFE0')
    text(sl,9.1,2.8,3.6,.3,'RECORRIDO DE LA JUNTA',11,'accent',True)
    text(sl,9.1,3.35,3.6,2.5,'01  Caja al corte\n02  Ingresos y gastos\n03  Proveedores\n04  Controles y anexos',19)
    note(sl,'Resumen ejecutivo y anexos completos. Caja calculada con los libros publicados; no sustituye una conciliación bancaria.')

    index=slide('Índice · del resumen a los respaldos','Cada sección puede abrirse desde esta lámina. Los anexos contienen la totalidad de los movimientos.','NAVEGACIÓN')
    navigation=[('03','Posición financiera','Ingresos, egresos, reintegros y caja.'),('04–05','Histórico anual','Comparación de años y tabla de cifras.'),('06–07','Evolución mensual','Flujos mensuales y acumulado del período.'),('08–10','Origen y uso de recursos','Proveedores, centros de costo e ingresos.'),('11–13','Compromisos y controles','Pendientes, calidad y conciliaciones.'),('14–16','Criterios y decisiones','Fuentes, acuerdos a revisar y acceso a anexos.')]
    for i,(n,title,desc) in enumerate(navigation):
        x=.65+(i//3)*6.2;y=2.55+(i%3)*1.1;text(index,x,y,.9,.3,n,15,'accent',True)
        sh=text(index,x+1,y,4.9,.35,title,17,'navy',True);links.append((sh,[2,3,5,7,10,13][i]))
        text(index,x+1,y+.42,4.9,.45,desc,12,'muted')
    note(index,'Los anexos conservan IDs, importes y referencias. Las descripciones completas de las filas también están en las notas de cada lámina.')

    sl=slide('La caja resulta de los movimientos realizados','Posición global al corte. Los compromisos abiertos se presentan por separado.')
    cards(sl,[('INGRESOS RECIBIDOS',money(s['income']),'Libro Ingresos · con signo','income'),('EGRESOS PAGADOS',money(s['expenses']),'Importe bruto de Costos Pagado','expense'),('REINTEGROS',money(s['refunds']),'Costos positivos Pagado','refunds')])
    cards(sl,[('CAJA CALCULADA',money(s['cash']),'Ingresos + reintegros − egresos','navy'),('COMPROMISOS ABIERTOS',money(s['pending']),d['meta']['providerSource'],'pending'),('CAJA TRAS COMPROMISOS',money(s['cashAfterPending']),'Escenario de salida, sin nuevos ingresos','accent')],y=4.12)
    note(sl,'Los saldos sin monto válido y las diferencias con el auxiliar se identifican en Calidad del corte y Conciliaciones.')

    annual=[r for r in d['annual'] if r['year']!='undated']
    sl=slide('Ingresos y egresos · comparación por año','Histórico registrado hasta el corte; el año actual comprende únicamente las fechas anteriores o iguales al corte.')
    if annual:chart(sl,[r['year'] for r in annual],[('Ingresos',[r['income'] for r in annual],'income'),('Egresos pagados',[r['expenses'] for r in annual],'expense'),('Reintegros',[r['refunds'] for r in annual],'refunds')])
    else:text(sl,.8,3.2,11,1,'Sin movimientos realizados con fecha válida para comparar años.',20,'muted')
    note(sl,'Los años no tienen necesariamente igual período de recaudación. Los movimientos sin fecha se conservan en la tabla siguiente.')

    sl=slide('Histórico anual · cifras para la revisión','El total de los años más los movimientos sin fecha concilia con la caja calculada al corte.')
    rows=[[r['year'] if r['year']!='undated' else 'Sin fecha',money(r['income']),money(r['expenses']),money(r['refunds']),money(r['net']),str(r['transactions'])] for r in d['annual']]
    rows.append(['TOTAL',money(s['income']),money(s['expenses']),money(s['refunds']),money(s['cash']),str(sum(r['transactions'] for r in d['annual']))])
    # Large histories continue in the annex rather than shrinking figures.
    if len(rows)<=12:table(sl,['Año','Ingresos','Egresos pagados','Reintegros','Flujo neto','Mov.'],rows,h=min(3.5,.37*(len(rows)+1)),ratios=[.8,1.35,1.35,1.25,1.35,.5])
    else:table(sl,['Año','Ingresos','Egresos pagados','Reintegros','Flujo neto','Mov.'],rows[:10],h=3.7,ratios=[.8,1.35,1.35,1.25,1.35,.5]);note(sl,'El histórico anual completo se incluye en los anexos; se muestran los primeros diez grupos.')
    reference(sl,d['annual'])

    income=[r for r in d['income'] if r['inCash']];paid=[r for r in d['costs'] if r['inCash']]
    out=[r for r in paid if r['amount']<0];months={}
    for r in income+paid:
        if r['date']:months.setdefault(r['date'][:7],dict(income=0.,expenses=0.,refunds=0.))
    for r in income:
        if r['date']:months[r['date'][:7]]['income']+=r['amount']
    for r in paid:
        if r['date']:months[r['date'][:7]]['expenses' if r['amount']<0 else 'refunds']+=abs(r['amount'])
    if months:
        import pandas as pd
        for month in pd.period_range(min(months),max(months),freq='M'):months.setdefault(str(month),dict(income=0.,expenses=0.,refunds=0.))
    monthly=[dict(month=k,**months[k]) for k in sorted(months)]
    labels=[r['month'] for r in monthly]
    sl=slide('Flujos mensuales · recaudación y pagos','Todos los meses entre el primer y el último movimiento fechado; los meses sin registros tienen flujo cero.')
    if monthly:chart(sl,labels,[('Ingresos',[r['income'] for r in monthly],'income'),('Egresos pagados',[r['expenses'] for r in monthly],'expense'),('Reintegros',[r['refunds'] for r in monthly],'refunds')])
    else:text(sl,.8,3.2,11,1,'No hay movimientos fechados para el gráfico mensual.',20,'muted')
    note(sl,'Las barras comparan importes positivos de cada tipo. Los registros sin fecha no se ubican artificialmente en un mes.')
    reference(sl,monthly)

    running=0.;net=[]
    for r in monthly:running+=r['income']+r['refunds']-r['expenses'];net.append(running)
    sl=slide('Flujo neto acumulado · evolución del período','El acumulado parte en cero; no incorpora saldo inicial ni movimientos sin fecha.')
    if monthly:chart(sl,labels,[('Flujo neto acumulado',net,'navy')],line=True)
    else:text(sl,.8,3.2,11,1,'Sin movimientos fechados para calcular la evolución.',20,'muted')
    note(sl,'Fuera del calendario: '+money(q['undatedIncome'])+' de ingresos y '+money(q['undatedCostsSigned'])+' de costos firmados; sí se incluyen en caja global.')
    reference(sl,[dict(r,cumulative=v) for r,v in zip(monthly,net)])

    providers=group(out,'provider',lambda r:-r['amount']);shown=providers[:10]
    if len(providers)>10:shown=shown+[('Otros proveedores',sum(v for _,v in providers[10:]))]
    sl=slide('Proveedores · destino de los egresos pagados','Diez mayores importes y resto agrupado. Todos los registros se mantienen individualmente en los anexos.')
    if shown:chart(sl,[clip(k,36) for k,v in shown],[('Pagado',[v for k,v in shown],'navy')],horizontal=True)
    else:text(sl,.8,3.2,11,1,'Sin egresos pagados al corte.',20,'muted')
    note(sl,'Los reintegros y los compromisos abiertos no se mezclan con estas barras de egresos. Proveedores sin nombre permanecen identificados.')
    reference(sl,[{'provider':k,'paid':v} for k,v in providers])

    categories=group(out,'category',lambda r:-r['amount'])
    sl=slide('Centros de costo · composición del gasto','Distribución de egresos pagados al corte, según la clasificación de Costos.')
    top=categories[:10]
    if len(categories)>10:top+=[('Otros centros',sum(v for _,v in categories[10:]))]
    if top:chart(sl,[clip(k,38) for k,v in top],[('Pagado',[v for k,v in top],'expense')],horizontal=True)
    else:text(sl,.8,3.2,11,1,'Sin egresos pagados para clasificar.',20,'muted')
    note(sl,'Los centros de costo describen el destino del gasto; no se utilizan para inferir el nombre de un proveedor.')
    reference(sl,[{'category':k,'paid':v} for k,v in categories])

    groups=group(income,'category',lambda r:r['amount'])
    sl=slide('Ingresos · origen de la recaudación','Clasificaciones del libro Ingresos; importes firmados y realizados al corte.')
    shown=groups[:10]
    if len(groups)>10:shown+=[('Otras clasificaciones',sum(v for _,v in groups[10:]))]
    if shown:chart(sl,[clip(k,38) for k,v in shown],[('Ingresos',[v for k,v in shown],'income')],horizontal=True)
    else:text(sl,.8,3.2,11,1,'Sin ingresos reconocidos al corte.',20,'muted')
    note(sl,'Los auxiliares de proyectos y mantención no se agregan como nuevos ingresos: el libro Ingresos es la base de caja.')
    reference(sl,[{'category':k,'income':v} for k,v in groups])

    sl=slide('Compromisos · contrastar la fuente y el auxiliar','Pendiente operativo: '+d['meta']['providerSource']+'. Los dos saldos se comparan y nunca se suman.')
    cards(sl,[('PENDIENTE OPERATIVO',money(s['pending']),'Fuente que utiliza la aplicación','pending'),('PENDIENTE AUXILIAR',money(s['auxPending']),'Deudas proveedores · referencia','credit'),('DIFERENCIA A REVISAR',money(s['pending']-s['auxPending']),'Operativo menos auxiliar','accent')])
    text(sl,.7,4.15,11.8,1.5,'El Estado No pagado representa un compromiso abierto, no un egreso ya realizado.\nLa fecha registrada no acredita un vencimiento contractual.\nLa caja tras pagar pendientes es un escenario de salida; no incluye nuevos cobros.',17,'muted')
    note(sl,'Los registros que sustentan ambos saldos se incluyen completos en el anexo de proveedores.')

    sl=slide('Calidad del corte · identificar lo que falta revisar','Estos controles acompañan el informe completo y no desaparecen al consultar un año o proveedor.')
    cards(sl,[('SIN FECHA',str(q['undatedCount']),'Realizados incluidos en caja','credit'),('FECHAS FUTURAS',str(q['futureCount']),'Realizados excluidos del corte','accent'),('SIN MONTO VÁLIDO',str(q['missingAmounts']),'No se sustituyen por cero','pending'),('SIN ESTADO',str(q['unclassifiedCosts']),'Fuera de caja y compromisos','navy')])
    issues=sum(r['Estado']!='Coincide' for r in d['checks'])
    text(sl,.7,4.1,11.9,.6,f'{issues} de {len(d["checks"])} conciliaciones publicadas requieren revisión.',21,'navy',True)
    text(sl,.7,4.95,11.9,.9,'Los totales muestran los importes calculables. Un saldo operativo de cero no reemplaza la revisión de registros sin monto y diferencias con auxiliares.',17,'muted')
    note(sl,'Los controles publicados se refieren al histórico completo de las ocho hojas, no a un filtro de la copia HTML.')

    sl=slide('Conciliaciones · cálculo y referencia publicada','Controles originales del histórico completo. No se recalculan por el corte diario de caja.')
    checks=d['checks']
    table(sl,['Control','Calculado','Publicado','Diferencia','Estado'],[[clip(r['Control'],48),money(r['Calculado']),money(r['Publicado']),money(r['Diferencia']),r['Estado']] for r in checks[:12]],h=3.8,ratios=[3.3,1.2,1.2,1.2,.9],size=10)
    note(sl,'Las diferencias y las referencias ausentes se conservan como Revisar. El anexo incluye todos los controles y observaciones.')
    reference(sl,checks)

    sl=slide('Fuentes y criterios · una lectura trazable','Corte de datos '+d['meta']['revision']+' · consulta '+d['meta']['capturedAt']+' · America/Santiago')
    for i,source in enumerate(d['meta']['sources']):
        x=.7+(i//4)*6.2;y=2.5+(i%4)*.66
        sh=text(sl,x,y,5.7,.32,source['sheet']+'  ↗',15,'navy',True)
        sh.text_frame.paragraphs[0].runs[0].hyperlink.address=source['url']
    text(sl,.7,5.45,11.9,.65,'Caja = ingresos + reintegros − egresos Pagado.\nMovimientos sin fecha permanecen fuera del calendario; los futuros se excluyen del corte.',15,'muted')
    note(sl,'Datos capturados del mismo Snapshot que el HTML y la pantalla. No constituyen una conciliación bancaria certificada.')

    sl=slide('Puntos para revisión y acuerdos de la junta','Temas sustentados en las cifras y controles del corte; no representan acuerdos ya adoptados.')
    agenda=[('01','Validar cifras y referencias',f'Revisar {issues} conciliaciones y {q["missingAmounts"]} registros sin monto válido.'),
            ('02','Conciliar compromisos','Contrastar '+money(s['pending'])+' operativos con '+money(s['auxPending'])+' del auxiliar.'),
            ('03','Dejar responsables y respaldo','Registrar responsables, evidencias y fecha de regularización de las diferencias.'),
            ('04','Actualizar el informe de seguimiento','Recargar la publicación en la aplicación y generar un nuevo corte para la próxima revisión.')]
    for i,(n,title,body) in enumerate(agenda):
        y=2.5+i*.85;text(sl,.7,y,.5,.35,n,19,'accent',True);text(sl,1.4,y,10.9,.3,title,17,'navy',True);text(sl,1.4,y+.35,10.9,.4,body,13,'muted')

    appendix=slide('Anexos · revisar del total al movimiento','Tablas nativas de PowerPoint, con todos los registros del HTML y sus referencias.','ÍNDICE DE RESPALDOS')
    for i,title in enumerate(['A · Histórico anual completo','B · Libro Ingresos completo','C · Libro Costos completo','D · Proveedores y auxiliares','E · Controles y observaciones']):
        sh=text(appendix,.8,2.55+i*.62,11.8,.4,title,19,'navy',True);appendix_links.append(sh)
    note(appendix,'Recorrido ejecutivo: 16 láminas. Los anexos se abren desde este índice y quedan fuera del avance normal de la presentación.')
    starts=[]
    def annex(title,headers,rows,ratios,records=None,page_size=16):
        start=len(deck.slides);starts.append(start)
        for offset in range(0,max(1,len(rows)),page_size):
            chunk=rows[offset:offset+page_size] or [['Sin registros']+['']*(len(headers)-1)]
            sl=slide(title,f'Registros {offset+1 if rows else 0}–{min(offset+page_size,len(rows))} de {len(rows)} · importes CLP · IDs y filas de origen','ANEXOS DE CONSULTA')
            table(sl,headers,chunk,y=2.35,h=min(4.2,.245*(len(chunk)+1)),ratios=ratios,size=9)
            if records is not None:reference(sl,records[offset:offset+page_size])
            sh=text(sl,.65,6.75,6,.22,'↖ Volver al índice de anexos',9,'credit');links.append((sh,15))
        return start
    annual_rows=[[r['year'] if r['year']!='undated' else 'Sin fecha',money(r['income']),money(r['expenses']),money(r['refunds']),money(r['net']),str(r['transactions'])] for r in d['annual']]
    annex('A · Histórico anual completo',['Año','Ingresos','Egresos','Reintegros','Flujo neto','Mov.'],annual_rows,[.8,1.3,1.3,1.3,1.3,.5],d['annual'])
    income_rows=[[r['id'],date(r['date']),clip(r['parcel'],10),clip(r['owner'],30),clip(r['category'],24),money(r['amount']),'Sí' if r['inCash'] else 'No','Fila '+r['row']+' / '+r['originRow']] for r in d['income']]
    annex('B · Libro Ingresos completo',['ID','Fecha','Parcela','Propietario','Clasificación','Monto','En caja','Origen'],income_rows,[.9,.9,.5,2.1,1.7,1.1,.55,.9],d['income'])
    cost_rows=[[r['id'],date(r['date']),clip(r['provider'],27),clip(r['category'],20),money(r['amount']),r['state'],'Sí' if r['inCash'] else 'No','Fila '+r['row']+' / '+r['originRow']] for r in d['costs']]
    annex('C · Libro Costos completo',['ID','Fecha','Proveedor','Centro','Monto firmado','Estado','En caja','Origen'],cost_rows,[.85,.9,2,1.3,1.2,.95,.5,.9],d['costs'])
    aux_rows=[[r['id'],clip(r['reference'],57),money(r['budget']),money(r['paid']),money(r['pending']),r['row']] for r in d['auxProviders']]
    annex('D · Auxiliar de proveedores',['ID','Motivo / referencia','Presupuesto','Abono auxiliar','Pendiente','Fila'],aux_rows,[.8,3.3,1.1,1.1,1.1,.5],d['auxProviders'])
    pending_records=[r for r in d['costs'] if r['state']=='No pagado' and r['pending']>0]
    annex('D · Compromisos operativos de Costos',['ID','Proveedor','Detalle / centro','Pendiente','Fecha registrada','Fila'],[[r['id'],clip(r['provider'],32),clip(r['detail'] or r['category'],46),money(r['pending']),date(r['date']),r['row']] for r in pending_records],[.8,2.1,3,1.1,1,.5],pending_records)
    annex('E · Controles del histórico completo',['Control','Calculado','Publicado','Diferencia','Estado'],[[clip(r['Control'],58),money(r['Calculado']),money(r['Publicado']),money(r['Diferencia']),r['Estado']] for r in checks],[3.4,1.2,1.2,1.2,.8],checks)
    # Each source observation gets a readable line; full wording remains in notes.
    annex('E · Observaciones de las fuentes',['N.º','Observación'],[[str(i+1),clip(v,155)] for i,v in enumerate(d['alerts'])],[.5,8],d['alerts'],page_size=10)
    for sh,target in zip(appendix_links,[starts[0],starts[1],starts[2],starts[3],starts[5]]):links.append((sh,target))
    for sh,target in links:sh.click_action.target_slide=deck.slides[target]
    for i,sl in enumerate(deck.slides,1):
        if i>16:sl._element.set('show','0')
        for sh in sl.shapes:
            if sh.has_text_frame:
                for p in sh.text_frame.paragraphs:
                    for run in p.runs:
                        if '/ TOTAL' in run.text:run.text=f'{i:02d} / {len(deck.slides):02d}'
    deck.core_properties.subject='Resumen ejecutivo y anexos completos del mismo corte que el informe HTML. CLP.'
    output=BytesIO();deck.save(output);return output.getvalue()
