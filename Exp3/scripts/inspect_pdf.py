"""Render every final page and create contact sheets for visual inspection."""
import json
from pathlib import Path
import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
pdf = ROOT / 'submission/09024211_刘酝潇_实验三报告.pdf'
dest = ROOT / 'results/preview'
dest.mkdir(parents=True, exist_ok=True)
doc = fitz.open(pdf)
thumbs, outside = [], []
for i, page in enumerate(doc):
    pix = page.get_pixmap(matrix=fitz.Matrix(1.15, 1.15), alpha=False)
    pix.save(dest / f'page-{i+1:02}.png')
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for span in line['spans']:
                x0, y0, x1, y1 = span['bbox']
                if x0 < 13 or x1 > page.rect.width-13 or y0 < 10 or y1 > page.rect.height-10:
                    outside.append({'page': i+1, 'text': span['text'], 'bbox': list(span['bbox'])})
    thumb = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
    thumb.thumbnail((260, 368))
    tile = Image.new('RGB', (280, 400), '#e7edf2')
    tile.paste(thumb, ((280-thumb.width)//2, 8))
    ImageDraw.Draw(tile).text((12, 382), f'Page {i+1}', fill='#18384e')
    thumbs.append(tile)
for start in range(0, len(thumbs), 12):
    sheet = Image.new('RGB', (280*4, 400*3), 'white')
    for j, thumb in enumerate(thumbs[start:start+12]):
        sheet.paste(thumb, ((j%4)*280, (j//4)*400))
    sheet.save(dest / f'contact-{start//12+1}.png')
texts = [p.get_text() for p in doc]
result = {'pages': len(doc), 'outside_page_margin': outside,
    'name_present': '刘酝潇' in texts[0], 'id_present': '09024211' in texts[0],
    'code_appendix_present': any('完整实验代码' in t for t in texts),
    'replacement_characters': sum(t.count('\ufffd') for t in texts)}
(dest / 'layout.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
