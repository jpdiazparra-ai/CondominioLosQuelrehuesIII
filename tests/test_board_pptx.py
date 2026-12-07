import json
from io import BytesIO
import unittest
from collections import Counter

from pptx import Presentation
from board_report import board_data,build_board_html
from board_pptx import build_board_pptx
from board_theme import PALETTE
from condominio_data import build_snapshot
from test_payment_status import status_fixture


class BoardPowerPointTests(unittest.TestCase):
    def test_matches_html_cash_and_preserves_every_record_in_native_annexes(self):
        s=build_snapshot(status_fixture());data=board_data(s,'2026-11-11')
        deck=Presentation(BytesIO(build_board_pptx(s,'2026-11-11')))
        self.assertGreater(len(deck.slides),16)
        self.assertTrue(all(sl._element.get('show','1')=='1' for sl in list(deck.slides)[:16]))
        self.assertTrue(all(sl._element.get('show')=='0' for sl in list(deck.slides)[16:]))
        self.assertIn('Condominio Los Queltehues III',deck.core_properties.author)
        text=' '.join(sh.text for sh in deck.slides[2].shapes if sh.has_text_frame)
        for v in data['summary'].values():
            if v!=data['summary']['auxPending']:self.assertIn('$'+f'{v:,.0f}'.replace(',','.'),text)
        income=[];costs=[]
        for sl in deck.slides:
            for shape in sl.shapes:
                if not shape.has_table:continue
                for row in list(shape.table.rows)[1:]:
                    key=row.cells[0].text
                    if key.startswith('ING-'):income.append(key)
                    # The pending subset is also shown separately, so inspect
                    # Costos pages only when checking each complete ledger row.
                    if key.startswith('COS-') and any('C · Libro Costos completo' in sh.text for sh in sl.shapes if sh.has_text_frame):costs.append(key)
        self.assertEqual(Counter(income),Counter(r['id'] for r in data['income']))
        self.assertEqual(Counter(costs),Counter(r['id'] for r in data['costs']))
        self.assertGreater(sum(sh.has_chart for sl in deck.slides for sh in sl.shapes),4)
        for sl in deck.slides:
            for sh in sl.shapes:
                self.assertLessEqual(sh.top+sh.height,deck.slide_height)
                self.assertLessEqual(sh.left+sh.width,deck.slide_width)
        targets=[sh.click_action.target_slide for sl in deck.slides for sh in sl.shapes if sh.click_action.target_slide is not None]
        self.assertGreater(len(targets),10)
        all_text=' '.join(sh.text for sl in deck.slides for sh in sl.shapes if sh.has_text_frame)
        self.assertNotIn('/ TOTAL',all_text)

    def test_future_and_missing_data_survive_in_notes_without_changing_cutoff(self):
        raw=status_fixture();raw['ingresos'].loc[4,2]='01/01/2027';raw['costos'].loc[4,3]=None
        s=build_snapshot(raw);data=board_data(s,'2026-11-11')
        deck=Presentation(BytesIO(build_board_pptx(s,'2026-11-11')))
        notes=' '.join(sl.notes_slide.notes_text_frame.text for sl in deck.slides)
        self.assertIn('2027-01-01',notes)
        self.assertIn('"inCash": false',notes)
        self.assertIn('"amount": null',notes)
        header=' '.join(sh.text for sh in deck.slides[2].shapes if sh.has_text_frame)
        self.assertIn('$'+f'{data["summary"]["cash"]:,.0f}'.replace(',','.'),header)
        document=build_board_html(s,'2026-11-11').decode()
        self.assertNotIn('__BOARD_COLORS__',document)
        self.assertIn(PALETTE['income'],document)
        self.assertIn(PALETTE['pending'],document)

    def test_undated_only_history_still_exports(self):
        raw=status_fixture();raw['ingresos'].loc[4:,2]=None;raw['costos'].loc[4:,2]=None
        deck=Presentation(BytesIO(build_board_pptx(build_snapshot(raw),'2026-11-11')))
        self.assertIn('Sin fecha',' '.join(c.text for sl in deck.slides for sh in sl.shapes if sh.has_table for row in sh.table.rows for c in row.cells))


if __name__=='__main__':unittest.main()
