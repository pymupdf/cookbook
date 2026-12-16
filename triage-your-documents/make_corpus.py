"""Build a small synthetic test corpus that exercises every triage route."""
import os, random

import pymupdf
random.seed(1)
LOREM = ("PyMuPDF is a high performance Python library for data extraction, analysis, "
         "conversion and manipulation of PDF documents. ") * 3

def para(n=6): return " ".join(LOREM for _ in range(n))

doc = pymupdf.open()
# 1 plain text
p = doc.new_page(); p.insert_textbox(pymupdf.Rect(50,50,545,790), "Annual report\n\n"+para(8), fontsize=10)
# 2 blank (just a page number)
p = doc.new_page(); p.insert_text((290,820), "2", fontsize=8)
# 3 two-column text
p = doc.new_page()
p.insert_textbox(pymupdf.Rect(50,50,290,790), para(6), fontsize=9)
p.insert_textbox(pymupdf.Rect(305,50,545,790), para(6), fontsize=9)
# 4 ruled table
p = doc.new_page(); p.insert_text((50,60),"Quarterly revenue by region",fontsize=14)
rows=[["Region","Q1","Q2","Q3","Q4"]]+[[f"Region {i}"]+[f"{random.randint(100,999)}.{random.randint(10,99)}" for _ in range(4)] for i in range(12)]
y=90
for r in rows:
    for j,c in enumerate(r):
        rect=pymupdf.Rect(50+j*95,y,145+j*95,y+22); p.draw_rect(rect,width=0.5); p.insert_text((rect.x0+4,rect.y1-7),c,fontsize=9)
    y+=22
p.insert_textbox(pymupdf.Rect(50,y+20,545,790), para(2), fontsize=9)
# 5 AcroForm
p = doc.new_page(); p.insert_text((50,60),"Application form",fontsize=14)
for i,lab in enumerate(["Name","Email","Phone","Address","Account number"]):
    p.insert_text((50,110+i*40),lab,fontsize=10)
    w=pymupdf.Widget(); w.field_type=pymupdf.PDF_WIDGET_TYPE_TEXT; w.field_name=lab; w.rect=pymupdf.Rect(150,95+i*40,450,115+i*40); w.field_value=f"value {i}"; p.add_widget(w)
w=pymupdf.Widget(); w.field_type=pymupdf.PDF_WIDGET_TYPE_CHECKBOX; w.field_name="agree"; w.rect=pymupdf.Rect(150,320,165,335); w.field_value=True; p.add_widget(w)
# 6 vector chart with little text
p = doc.new_page(); p.insert_text((50,60),"Figure 3: throughput",fontsize=12)
for i in range(40):
    h=random.randint(20,300); p.draw_rect(pymupdf.Rect(60+i*12,500-h,68+i*12,500),color=None,fill=(0.2,0.4,0.8))
p.draw_line((55,500),(550,500)); p.draw_line((55,180),(55,500))
for i in range(200):
    x=random.uniform(60,540); y=random.uniform(550,780); p.draw_circle((x,y),2,fill=(0.8,0.2,0.2),color=None)
doc.save("_native.pdf")

# Render a text page to an image → "scanned" page
src = pymupdf.open("_native.pdf")
scan_png = src[0].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY).tobytes("png")
# only the table area of page 4, so the pasted scan keeps roughly its printed size
table_png = src[3].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY,
                              clip=pymupdf.Rect(45, 45, 535, 380)).tobytes("png")
# 7 full scan (image only)
p = doc.new_page(); p.insert_image(p.rect, stream=scan_png)
# 8 already OCR'd scan: image + invisible text layer (render_mode 3)
p = doc.new_page(); p.insert_image(p.rect, stream=scan_png)
p.insert_textbox(pymupdf.Rect(50,50,545,790),"Annual report\n\n"+para(8),fontsize=10,render_mode=3)
# 9 hybrid: native text on top half, pasted scanned table on bottom half
p = doc.new_page(); p.insert_textbox(pymupdf.Rect(50,50,545,380), para(4), fontsize=10)
p.insert_image(pymupdf.Rect(50,400,545,790), stream=table_png)
# 10 broken text layer: embedded font whose ToUnicode map is removed below,
#    so extraction returns glyph ids instead of characters
p = doc.new_page()
p.insert_font(fontname="brk", fontbuffer=pymupdf.Font("cour").buffer)   # embedded font
p.insert_textbox(pymupdf.Rect(50,50,545,790), para(5), fontsize=10, fontname="brk")
# 11 scan with a photo, small caption (image but not text-like) -> figure
img = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0,0,400,300), 0)
for x in range(0,400,4):
    for y in range(0,300,4):
        c=(int(127+127*__import__('math').sin(x/30)), int(127+127*__import__('math').cos(y/25)), (x*y)%255)
        for dx in range(4):
            for dy in range(4): img.set_pixel(x+dx,y+dy,c)
p = doc.new_page(); p.insert_image(pymupdf.Rect(50,80,545,450), pixmap=img); p.insert_text((50,480),"Photo 1: site overview",fontsize=10)
# 12 rotated landscape text page
p = doc.new_page(); p.insert_textbox(pymupdf.Rect(50,50,545,790), para(5), fontsize=10); p.set_rotation(90)
# strip the ToUnicode map from that font: extraction can no longer map glyphs to text
for f in doc[9].get_fonts(full=True):
    doc.xref_set_key(f[0], "ToUnicode", "null")
doc.save("sample_mixed.pdf", garbage=3, deflate=True)
print("pages:", doc.page_count)
src.close()
os.remove("_native.pdf")   # intermediate file, only needed for the renders
