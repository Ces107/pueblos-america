"""The files of the quarters of the cities, the same shape as those of the towns: pack/<cc>/<town>-<n>.bin.
    python tools/pack_quarters.py <part> <parts> [country ...]        python tools/pack_quarters.py index [country ...]
A house that stands in the file of a town is lit there. One that stands in several quarters, in the one whose middle is nearest, measured in radii.
index writes pack/<cc>/<town>-calles.json (its streets) and pack/<cc>/<town>.json for each city: {city, n: houses in its quarters, q: [[number, name, [the other quarters inside], lat, lon, houses that can be lit]]}, and takes the part files in rows/ to know them."""
import collections, csv, json, math, re, sys
import numpy as np
from data import *
import pack


def read(only):
    Q = []
    for c in SPANISH:
        if only and c not in only: continue
        for r in csv.DictReader(open(ROOT / 'quarters' / (c + '.tsv'), encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE): Q.append(dict(id=r['id'], cc=c, name=r['name'], others=[v for v in r['others'].split('|') if v], lat=float(r['lat']), lon=float(r['lon']), r=int(r['radius']), pop=0, city=r['city'], auto=bool(re.fullmatch(r'(Norte|Sur|Este|Oeste) de ' + re.escape(r['city']) + r'( \d+)?', r['name']))))
    return Q


def rule(Q):
    C = collections.defaultdict(list); at = {q['id']: q for q in Q}; near = lambda la, lo: (int(la // .05), int(lo // .05))
    for q in Q: C[near(q['lat'], q['lon'])].append((q['id'], q['lat'], q['lon'], q['r']))
    for c in {q['cc'] for q in Q}:
        for a in json.load(open(ROOT / 'pack' / (c + '.json'), encoding='utf8'))['t']: C[near(a[3], a[4])].append((a[0], a[3], a[4], a[7]))

    def whose(id):
        q = at[id]; k = kx(q['lat']); i, j = near(q['lat'], q['lon']); L = [((lo - q['lon']) * k, (la - q['lat']) * KY, r, u) for a in (-1, 0, 1) for b in (-1, 0, 1) for u, la, lo, r in C[i + a, j + b] if u != id]

        def f(x, y):
            mine = np.hypot(x, y) / q['r']; ok = np.ones(len(x), bool)
            for a, b, r, u in L:
                d = np.hypot(x - a, y - b) / r; ok &= ~(d <= 1) if u.count('-') == 1 else ~((d <= 1) & ((d < mine) | (d == mine) & (u < id)))
            return ok
        return f
    return whose


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'index':
        Q = read(a[1:]); R = {}
        for p in (ROOT / 'rows').glob('part-*.jsonl'):
            for r in map(json.loads, open(p, encoding='utf8')): R[r['id']] = r
        G = collections.defaultdict(list); ST = collections.defaultdict(list); lost = []; tot = 0; size = 0
        for q in Q:
            r = R.get(q['id'], {}); size += r.get('bytes', 0)
            if not r.get('n'): lost.append((q['id'], r.get('error'))); continue
            if r['can'] < 20: (ROOT / 'pack' / q['cc'] / (q['id'] + '.bin')).unlink(missing_ok=True); continue
            t, n = q['id'].rsplit('-', 1); G[t, q['city']].append([int(n), r['name'], q['others'] or r['st'][1:4], round(q['lat'], 5), round(q['lon'], 5), r['can']]); ST[t].append((int(n), r['st'])); tot += r['can']
        for (t, city), L in G.items(): (ROOT / 'pack' / t[:2] / (t + '.json')).write_text(json.dumps(dict(city=city, n=sum(v[5] for v in L), q=sorted(L, key=lambda v: flat(v[1]))), ensure_ascii=False, separators=(',', ':')), encoding='utf8', newline='\n')
        for t, L in ST.items():   # <town>-calles.json: {street: [numbers of the quarters it is in]}
            S = collections.defaultdict(list)
            for n, st in sorted(L):
                for v in st: S[v].append(n)
            (ROOT / 'pack' / t[:2] / (t + '-calles.json')).write_text(json.dumps(S, ensure_ascii=False, separators=(',', ':'), sort_keys=True), encoding='utf8', newline='\n')
        print(len(G), 'cities', sum(len(L) for L in G.values()), 'quarters', tot, 'houses', '%.0f MB' % (size / 1e6), 'cut', sum(r.get('cut', False) for r in R.values()), 'lost', len(lost), lost[:8]); sys.exit(len(lost) > .01 * len(Q))
    Q = read(a[2:]); k, n = int(a[0]), int(a[1]); S = pack.compact(Q, 40); T = [t for s in S[k * len(S) // n:(k + 1) * len(S) // n] for t in s]
    pack.run(T, ROOT / f'rows/part-{k:03d}.jsonl', {q['id']: dict(lat=q['lat'], lon=q['lon'], r=q['r'], note='') for q in Q}, rule(Q))
