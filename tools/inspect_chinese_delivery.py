"""渲染两个最新报告的全部页面并复核提交包中的四个文件。"""
import hashlib
import json
import zipfile
from pathlib import Path
import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / '.local-run/pdf-preview'
DEST.mkdir(parents=True, exist_ok=True)
reports = {2: ROOT/'Exp2-Pruning/submission/09024211_刘酝潇_Lab2_Report.pdf',
    3: ROOT/'Exp3/submission/09024211_刘酝潇_实验三报告.pdf'}
audit = {}
for lab, file in reports.items():
    doc = fitz.open(file)
    thumbs = []
    outside, replacements = [], 0
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(1.15, 1.15), alpha=False)
        pix.save(DEST / f'lab{lab}-page-{i+1:02}.png')
        text = page.get_text()
        replacements += text.count('\ufffd')
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    x0, y0, x1, y1 = span['bbox']
                    if x0 < 10 or x1 > page.rect.width-10 or y0 < 8 or y1 > page.rect.height-8:
                        outside.append({'page': i+1, 'text': span['text']})
        im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
        im.thumbnail((260, 368))
        tile = Image.new('RGB', (280, 400), '#e7edf2')
        tile.paste(im, ((280-im.width)//2, 8))
        ImageDraw.Draw(tile).text((12, 382), f'Lab {lab} / Page {i+1}', fill='#18384e')
        thumbs.append(tile)
    for start in range(0, len(thumbs), 12):
        sheet = Image.new('RGB', (1120, 1200), 'white')
        for j, im in enumerate(thumbs[start:start+12]):
            sheet.paste(im, ((j%4)*280, (j//4)*400))
        sheet.save(DEST / f'lab{lab}-contact-{start//12+1}.png')
    alltext = '\n'.join(p.get_text() for p in doc)
    assert '刘酝潇' in alltext and '09024211' in alltext
    assert not outside and not replacements
    audit[str(lab)] = {'pages': len(doc), 'outside_page': outside, 'replacement_characters': replacements}
summary = json.loads((ROOT/'submission/交付检查.json').read_text(encoding='utf-8'))
with zipfile.ZipFile(summary['submission']) as z:
    assert z.testzip() is None and len(z.namelist()) == 4
    for relative, sha in summary['members_sha256'].items():
        assert hashlib.sha256(z.read(relative)).hexdigest() == sha
audit['zip_members'] = list(summary['members_sha256'])
(DEST/'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False, indent=2))
