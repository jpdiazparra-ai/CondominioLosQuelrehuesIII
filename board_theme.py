"""One restrained financial palette; recoloring never changes layout or values."""
import re

PALETTE={'navy':'#243B4A','ink':'#293E49','muted':'#63747E','income':'#39786F',
         'expense':'#B08762','refunds':'#91A69C','pending':'#985C63','credit':'#6C879B',
         'accent':'#B28B5F','line':'#DFE5E6','paper':'#FCFCFA','surface':'#F3F6F5'}
BOARD_COLORS={k:PALETTE[v] for k,v in {'income':'income','expenses':'expense','refunds':'refunds','cash':'navy','pending':'pending'}.items()}
GROUPS={
 'navy':['#102e43','#102f45','#103e58','#104b63','#123e56','#153149','#15364e','#153e56','#153e56','#173b4b','#174e6c','#18354b','#194858','#1a374d','#203e58','#20465d','#214960','#224b59','#244d66','#244f69','#254d68','#254f67','#264a62','#293e49','#2b4a62','#2d5268','#315968','#42647b','#7357d9','#7457ce','#7457ce','#0f6bff'],
 'income':['#13697a','#16957f','#16957f','#26837b','#2b9b88','#2c9a8a','#2d8274','#347e73','#397767','#39786f','#438574','#4eaa94','#67aaa2'],
 'expense':['#a86631','#ad7c59','#ae8056','#b7791f','#bd8c3a','#d87917','#d9803f','#df9635','#e7a16a','#d69468'],
 'pending':['#8b5ba9','#8c708e','#aa7bc4','#b23e49','#b7474d','#ba565e','#c95759','#a93240','#a95459','#a04f55'],
 'credit':['#3279d5','#377db9','#3b83ad','#4c7cb0','#5285bd','#6c879b','#8d70cf'],
 'accent':['#8b67d6','#936ed5','#ab7651','#a47c5f','#b18a53','#b18a5d'],
 'refunds':['#88c9bc','#899e91','#81b9c6'],
 'muted':['#64748b','#687c91','#687f8d','#6c8797','#71869a','#71879a','#72899c','#74838b','#75869a','#7990a3','#7c94a6','#7e929a','#8095a6','#8190a1','#8190a2','#8497a8','#8796a7','#8797a8','#8a9dac','#8b9dac'],
}
MAP={old.lower():PALETTE[role] for role,values in GROUPS.items() for old in values}
MAP.update({'#103b49':'#1B2D38','#6e3b18':'#243B4A','#a86631':'#88633F','#154e65':'#304F5B','#1b6470':'#3F6669','#102f45':'#243B4A',
 '#fff1f2':'#F7EEEE','#fff9f9':'#FCF7F7','#fceff0':'#F7EDEF','#f7dce1':'#EDDBDE',
 '#fbe0e5':'#F2E3E6','#e6b4bb':'#D5B4BA','#eaf5f0':'#EEF4F1','#eef4fc':'#F0F3F5',
 '#f0f7fa':'#F1F5F4','#f8fbfd':'#F9FAF8','#eaf2f7':'#EDF2F2','#edf4f8':'#EFF3F3',
 '#f7fafc':'#F7F9F8','#f6f9fc':'#F4F7F6','#f4f8fb':'#F2F5F4','#eaf1f6':'#EDF2F2',
 '#edf2f4':'#F1F3F2','#f3f7f8':'#F3F6F5','#edf2f6':'#EDF1F1','#e9eff2':'#E9EEEE'})


def recolor(text):
    return re.sub(r'#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b',
        lambda m:MAP.get(m[0][:7].lower(),m[0][:7])+m[0][7:],text)


def theme_figure(figure):
    from plotly.basedatatypes import BasePlotlyType
    keys={'color','colors','colorway','fillcolor','gridcolor','linecolor','paper_bgcolor',
          'plot_bgcolor','bgcolor','zerolinecolor','tickcolor','bordercolor'}
    def paint(value):
        if isinstance(value,str):return recolor(value)
        if isinstance(value,(tuple,list)):return [paint(v) for v in value]
        return value
    def visit(node):
        # Read assigned properties and update only color slots through Plotly's
        # public setters. In particular, never round-trip x/y through encoded
        # JSON: Plotly 6 may represent those numeric arrays as binary objects.
        for key in list(node._props or {}):
            value=node[key]
            if key in keys:node[key]=paint(value)
            elif isinstance(value,BasePlotlyType):visit(value)
            elif isinstance(value,(tuple,list)):
                for child in value:
                    if isinstance(child,BasePlotlyType):visit(child)
    for trace in figure.data:visit(trace)
    visit(figure.layout)
    return figure
