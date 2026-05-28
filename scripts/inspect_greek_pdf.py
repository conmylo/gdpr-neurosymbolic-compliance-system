from pathlib import Path
import fitz
import re
import json

p = Path('data/legal_documents/greek_law_4624_2019.pdf')
if not p.exists():
    raise FileNotFoundError(p)

doc = fitz.open(str(p))
text = '\n'.join(page.get_text() for page in doc)
print('length', len(text))
print(json.dumps({term: text.count(term) for term in ['Article', 'Άρθρο', '15', '16', '4624', 'consent', 'συγκατάθεση']}, ensure_ascii=False, indent=2))
print('--- first Άρθρο lines ---')
for m in re.finditer(r'(Άρθρο.*?)\n', text):
    print(m.group(0))
    if m.start() > 2000:
        break

print('--- age 15 context ---')
count = 0
for m in re.finditer(r'(.{0,120}15.{0,120})', text):
    print('----')
    print(m.group(1).replace('\n', ' '))
    count += 1
    if count >= 10:
        break
