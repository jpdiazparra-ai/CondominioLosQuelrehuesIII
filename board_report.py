"""Self-contained board report, derived from the application's shared Snapshot."""
from datetime import datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from plotly.offline import get_plotlyjs

from board_theme import recolor,BOARD_COLORS
from condominio_data import PUBLICATION_URL, URLS, SHEETS, parse_money, classify_costs, normalize

ROOT=Path(__file__).parent/'assets_board_report'
REPORT_VERSION=3


def cutoff_day(as_of=None):
    return pd.Timestamp(as_of if as_of is not None else datetime.now(ZoneInfo('America/Santiago')).date()).normalize()


def _number(value):
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None


def _text(row,key,default=''):
    value=row.get(key,default)
    return default if pd.isna(value) or not str(value).strip() else str(value).strip()


def board_data(snapshot,as_of=None):
    """Keep signed refunds, undated entries and open commitments separate.

    Future-dated realized entries stay in traceability but are excluded from
    cash at the report date. Auxiliary supplier balances are never added twice.
    """
    day=cutoff_day(as_of);cutoff=day.strftime('%Y-%m-%d')
    records={}
    for kind,column in [('ingresos','abono'),('costos','monto')]:
        frame=snapshot.frames[kind].copy()
        if kind=='costos':frame=classify_costs(frame)
        dates=pd.to_datetime(frame.fecha,dayfirst=True,errors='coerce')
        values=parse_money(frame[column])
        rows=[]
        for idx,row in frame.iterrows():
            date=dates.loc[idx];amount=_number(values.loc[idx])
            state='Recibido' if kind=='ingresos' else row['estado_pago']
            future=pd.notna(date) and date.normalize()>day
            cash=amount is not None and (kind=='ingresos' or state=='Pagado') and not future
            rows.append({'id':_text(row,'id'),'date':date.strftime('%Y-%m-%d') if pd.notna(date) else None,
                'amount':amount,'state':state,'category':_text(row,'cc','Sin clasificación'),
                'provider':_text(row,'proveedor','Proveedor no informado'),
                'detail':_text(row,'detalle') or _text(row,'ccc'),
                'parcel':_text(row,'parcela'),'owner':_text(row,'propietario'),
                'row':_text(row,'fila_publicada'),'originRow':_text(row,'fila_origen'),
                'inCash':bool(cash),'future':bool(future),
                'pending':float(max(-amount,0)) if amount is not None and state=='No pagado' else 0.})
        records[kind]=rows
    inc=records['ingresos'];cost=records['costos']
    recognized_income=[r for r in inc if r['inCash']]
    paid=[r for r in cost if r['inCash']]
    income=sum(r['amount'] for r in recognized_income)
    expenses=-sum(r['amount'] for r in paid if r['amount']<0)
    refunds=sum(r['amount'] for r in paid if r['amount']>0)
    # The source model decides whether Costos/Estado or the legacy auxiliary is
    # authoritative. Do not replace that decision with a guessed merge.
    source_has_status=any(c in snapshot.frames['costos'] for c in ('estado','estado_de_pago'))
    raw=snapshot.raw.get('costos')
    if raw is not None:
        for _,row in raw.iterrows():
            names={normalize(v) for v in row if pd.notna(v)}
            if {'id','monto_firmado'}.issubset(names):
                source_has_status=bool(names & {'estado','estado_de_pago','estado_pago'});break
    pending=float(snapshot.totals['proveedores'])
    aux=snapshot.frames['proveedores'];aux_records=[]
    for idx,row in aux.iterrows():
        def amount(key):return _number(parse_money(pd.Series([row.get(key)])).iloc[0])
        aux_records.append({'id':_text(row,'id'),'reference':_text(row,'motivo','Sin referencia'),
                            'budget':amount('presupuesto'),'paid':amount('abono'),
                            'pending':amount('pendiente_a_proveedor'),'row':_text(row,'fila_publicada')})
    eligible=recognized_income+paid
    years=sorted({r['date'][:4] for r in eligible if r['date']})
    annual=[]
    for year in [*years,*(['undated'] if any(not r['date'] for r in eligible) else [])]:
        selected=lambda rows:[r for r in rows if (r['date'][:4] if r['date'] else 'undated')==year]
        a,b=selected(recognized_income),selected(paid)
        received=sum(r['amount'] for r in a)
        out=-sum(r['amount'] for r in b if r['amount']<0)
        rein=sum(r['amount'] for r in b if r['amount']>0)
        annual.append({'year':year,'income':received,'expenses':out,'refunds':rein,
                       'net':received+rein-out,'transactions':len(a)+len(b)})
    quality={'undatedIncome':sum(r['amount'] for r in recognized_income if not r['date']),
        'undatedCostsSigned':sum(r['amount'] for r in paid if not r['date']),
        'undatedCount':sum(not r['date'] for r in eligible),
        'futureCount':sum(r['future'] and r['amount'] is not None and (r['state'] in ['Recibido','Pagado']) for r in inc+cost),
        'futureIncome':sum(r['amount'] for r in inc if r['future'] and r['amount'] is not None),
        'futureCostsSigned':sum(r['amount'] for r in cost if r['future'] and r['amount'] is not None and r['state']=='Pagado'),
        'missingAmounts':sum(r['amount'] is None for r in inc+cost),
        'unclassifiedCosts':sum(r['state']=='Sin clasificar' for r in cost)}
    checks=json.loads(snapshot.checks.to_json(orient='records',force_ascii=False))
    return {'meta':{'name':'Condominio Los Queltehues III','asOf':cutoff,'capturedAt':snapshot.captured_at,
            'revision':snapshot.revision,'source':PUBLICATION_URL,'currency':'CLP',
            'providerSource':'Costos · Estado No pagado' if source_has_status else 'Deudas proveedores · pendiente publicado',
            'hasCostStatus':source_has_status,
            'sources':[{'sheet':name,'url':URLS[key]} for key,(name,gid) in SHEETS.items()]},
        'income':inc,'costs':cost,'auxProviders':aux_records,'annual':annual,'years':years,
        'summary':{'income':income,'expenses':expenses,'refunds':refunds,'cash':income+refunds-expenses,
                   'pending':pending,'cashAfterPending':income+refunds-expenses-pending,
                   'auxPending':float(snapshot.totals.get('proveedores_auxiliar',0))},
        'quality':quality,'checks':checks,'alerts':list(snapshot.alerts)}


def build_board_html(snapshot,as_of=None):
    data=board_data(snapshot,as_of)
    raw=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    plotly=get_plotlyjs().replace('</script','<\\/script')
    replacements={'__BOARD_DATA__':raw,'__BOARD_STYLE__':recolor((ROOT/'style.css').read_text()),
                  '__BOARD_APP__':(ROOT/'app.js').read_text().replace('__BOARD_COLORS__',json.dumps(BOARD_COLORS)),'__PLOTLY__':plotly}
    import re
    document=re.sub('|'.join(map(re.escape,replacements)),lambda m:replacements[m[0]],(ROOT/'template.html').read_text())
    return document.encode('utf-8')


def render_board_download(st,snapshot):
    @st.cache_data(ttl=300,max_entries=3,show_spinner=False)
    def report_bytes(revision,as_of,report_version,_snapshot):
        return build_board_html(_snapshot,as_of)
    day=cutoff_day().strftime('%Y-%m-%d')
    with st.container(key='board_report_export'):
        st.markdown(recolor('''<style>
        .st-key-board_report_export{padding:12px 16px;border:1px solid #dce6eb;border-left:3px solid #1c5665;border-radius:8px;background:#f7fafb;margin:8px 0 18px;}
        .st-key-board_report_export [data-testid="stDownloadButton"] button{background:#194858;color:#fff;border:1px solid #194858;border-radius:6px;min-height:40px;}
        .st-key-board_report_export [data-testid="stDownloadButton"] button:hover{background:#103b49;color:#fff;border-color:#103b49;}
        </style>'''),unsafe_allow_html=True)
        text,action=st.columns([3,1.4],vertical_alignment='center')
        text.markdown('**Informe para junta directiva**')
        text.caption('Ingresos y gastos por año, evolución mensual, proveedores y referencias. Interactivo y disponible sin conexión · corte al '+pd.Timestamp(day).strftime('%d/%m/%Y')+'.')
        try:
            document=report_bytes(snapshot.revision,day,REPORT_VERSION,snapshot)
            action.download_button('Descargar informe de junta · HTML',document,
                file_name=f'Junta_Condominio_{day}_{snapshot.revision}.html',mime='text/html',
                key='board_html_download',icon=':material/download:',on_click='ignore',width='stretch',
                help='Informe completo del condominio, independiente de los filtros de la pantalla. Dentro del HTML puedes filtrar años y explorar proveedores y movimientos.')
        except Exception as exc:
            action.error('No se pudo preparar el informe HTML: '+str(exc))
