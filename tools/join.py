"""The parts of frames/ or rows/ put together: one file a country.    python tools/join.py frames | rows
Rows that exist are kept as they are unless --again is said (and never after publication: then there is a file called PUBLISHED)."""
import json, sys
from data import *

what = sys.argv[1]
if what == 'frames':
    new = {}
    for p in sorted((ROOT / 'frames').glob('part-*.tsv')):
        for l in p.read_text('utf8').splitlines()[1:]: new[l.split('\t')[0]] = l
        p.unlink()
    changed = []
    for c in sorted({k[:2] for k in new}):
        p = ROOT / 'frames' / (c + '.tsv'); old = {l.split('\t')[0]: l for l in p.read_text('utf8').splitlines()[1:]} if p.exists() else {}
        L = {k: v for k, v in new.items() if k[:2] == c}; L = {**old, **L} if '--again' in sys.argv and not (ROOT / 'PUBLISHED').exists() else {**L, **old}
        changed += [k for k in L if old.get(k, '').split('\t')[1:4] != L[k].split('\t')[1:4]]; j = ROOT / 'pack' / (c + '.json')
        if j.exists(): changed += list(json.loads(j.read_text('utf8'))['same'])   # they have no file: if one is a town by itself now, it needs one
        p.write_text('id\tlat\tlon\tradius\tpieces\tmoved\tnote\n' + ''.join(L[k] + '\n' for k in sorted(L, key=lambda k: int(k[3:]))), encoding='utf8', newline='\n'); print(c, len(L))
    import squares; changed += squares.apply()
    todo = ROOT / 'frames/changed.txt'   # it grows until their files are made
    if todo.exists(): changed += todo.read_text().split()
    todo.write_text('\n'.join(sorted(set(changed))) + '\n'); print(len(set(changed)), 'to be made again')
else:
    new = {}
    for p in sorted((ROOT / 'rows').glob('part-*.jsonl')):
        for l in p.read_text('utf8').splitlines(): r = json.loads(l); new[r['id']] = r
        p.unlink()
    todo = ROOT / 'frames/changed.txt'
    if todo.exists(): todo.write_text(''.join(k + '\n' for k in todo.read_text().split() if k not in new))
    for c in sorted({k[:2] for k in new}):
        p = ROOT / 'rows' / (c + '.jsonl'); L = {r['id']: r for r in map(json.loads, p.read_text('utf8').splitlines())} if p.exists() else {}
        L.update({k: v for k, v in new.items() if k[:2] == c}); p.write_text(''.join(json.dumps(L[k], ensure_ascii=False) + '\n' for k in sorted(L, key=lambda k: int(k[3:]))), encoding='utf8', newline='\n'); print(c, len(L), 'with errors', sum('error' in r for r in L.values()), 'without houses', sum(not r.get('n') for r in L.values()))
