import json
import re
import unittest
from copy import deepcopy
from datetime import datetime
from html.parser import HTMLParser

import pandas as pd

from condominio_data import build_snapshot
from board_report import board_data,build_board_html
from test_condominio_data import fixture
from test_payment_status import status_fixture


class BoardReportTests(unittest.TestCase):
    def test_same_cash_signs_and_no_duplicate_supplier_commitments(self):
        s=build_snapshot(status_fixture());before=deepcopy(s.frames)
        data=board_data(s,'2026-11-11');m=data['summary']
        self.assertEqual(m['income'],3500)
        self.assertEqual(m['expenses'],1500)
        self.assertEqual(m['refunds'],100)
        self.assertEqual(m['cash'],2100)
        self.assertEqual(m['pending'],100)
        self.assertEqual(m['auxPending'],60)
        self.assertEqual(m['cashAfterPending'],2000)
        self.assertTrue(data['meta']['hasCostStatus'])
        self.assertEqual(sum(r['net'] for r in data['annual']),m['cash'])
        for key in before:pd.testing.assert_frame_equal(before[key],s.frames[key])

    def test_future_paid_entries_excluded_but_kept_for_traceability(self):
        raw=status_fixture()
        raw['ingresos'].loc[len(raw['ingresos'])]=['ING-0099',99,'01/01/2027',17,'Propietario 17','$500','Gasto Común','Transferencia',None]
        raw['costos'].loc[len(raw['costos'])]=['COS-005',5,'01/01/2027','($200)','Jardín','Pagado']
        data=board_data(build_snapshot(raw),'2026-11-11')
        self.assertEqual(data['summary']['cash'],2100)
        self.assertEqual(data['quality']['futureCount'],2)
        self.assertEqual(data['quality']['futureIncome'],500)
        self.assertEqual(data['quality']['futureCostsSigned'],-200)
        self.assertNotIn('2027',data['years'])
        self.assertFalse(next(r for r in data['income'] if r['id']=='ING-0099')['inCash'])

    def test_undated_entries_never_get_an_invented_year(self):
        raw=status_fixture()
        raw['ingresos'].loc[len(raw['ingresos'])]=['ING-0099',99,None,17,'Propietario 17','$123','Gasto Común','Transferencia',None]
        raw['costos'].loc[len(raw['costos'])]=['COS-005',5,None,'($23)','Jardín','Pagado']
        data=board_data(build_snapshot(raw),'2026-11-11')
        self.assertEqual(data['summary']['cash'],2200)
        self.assertEqual(data['quality']['undatedCount'],2)
        undated=next(r for r in data['annual'] if r['year']=='undated')
        self.assertEqual((undated['income'],undated['expenses'],undated['net']),(123,23,100))
        self.assertEqual(sum(r['net'] for r in data['annual']),2200)

    def test_missing_amount_and_explicit_zero_are_distinct(self):
        raw=fixture();raw['ingresos'].loc[4,5]='-';raw['ingresos'].loc[5,5]=None
        data=board_data(build_snapshot(raw),'2026-11-11')
        self.assertEqual(data['income'][0]['amount'],0)
        self.assertIsNone(data['income'][1]['amount'])
        self.assertEqual(data['quality']['missingAmounts'],1)
        self.assertFalse(data['meta']['hasCostStatus'])
        self.assertEqual(data['summary']['pending'],60)

    def test_annual_history_and_html_use_same_captured_data(self):
        raw=status_fixture()
        raw['ingresos'].loc[len(raw['ingresos'])]=['ING-0099',99,'01/12/2025',17,'</script><script>bad()</script>','$50','Gasto Común','Transferencia',None]
        snapshot=build_snapshot(raw)
        data=board_data(snapshot,'2026-11-11')
        self.assertEqual(data['years'],['2025','2026'])
        self.assertEqual(data['annual'][0]['income'],50)
        document=build_board_html(snapshot,'2026-11-11').decode()
        embedded=json.loads(re.search(r'id="board-data">(.*?)</script>',document,re.S)[1])
        self.assertEqual(embedded,data)
        self.assertNotIn('</script><script>bad()',document)
        self.assertNotIn('__BOARD_',document)
        self.assertNotIn('__PLOTLY__',document)
        class Scripts(HTMLParser):
            def handle_starttag(self,tag,attrs):
                if tag=='script':self.assert_no_source(attrs)
            def assert_no_source(self,attrs):
                if 'src' in dict(attrs):raise AssertionError('External script required')
        Scripts().feed(document)


if __name__=='__main__':unittest.main()
