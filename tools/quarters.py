"""The cities whose file shows only their middle: where the files of their quarters go.    python tools/quarters.py <part> <parts>
Every house of the built-up ground around those cities that no file has yet goes to a quarter: round pieces of at most MOST houses, each with the name of the best known quarter near its middle.
Writes quarters/part-<k>.tsv: id (<town>-<n>), name, all the quarters inside it, lat, lon, radius, houses, the city, its region. Fixed once published: an id never changes its place."""
import collections, csv, json, math, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import label
from data import *
from pack import tidy

MOST = 9400; WISH = 6300; RMAX = 2500.; RMIN = 300.; SQ = 100.
THICK = 5           # houses in a square of 100 m: less is countryside
FEW = 150           # houses: a smaller rest gets no file
reach = lambda pop: min(26000., max(2500., 1500. * math.sqrt(max(pop, 9000) / 4500. / math.pi)))
WORTH = dict(macrohood=3., neighborhood=3., borough=2.6, locality=2.4, microhood=1.8, land=1.2)
POOR = r'^(condominio|conjunto|conj|edificio|torres?|privada|priv|cerrada|residencial|residencias|lote|lotes|manzana|mz|etapa|bloque|quintas?|walk|fraccionamiento|supermanzana|sm|s\.?m\.?|unidad|cluster|coto|circuito|zona|sector|jardines|urb|urbanizaci[oó]n|pasaje)\b'
BAD = r'\d{4}|https?:|[^\x00-\u024f\u2018\u2019\u2013º°ª]|\b(parking|estacionamiento|obra|terreno|lote \d|baldio|hotel|motel|resort|club|industrial|bodega|airport|aeropuerto|^casa|hogar|familia|iglesia|cristian[oa]|universidad|terminal|sub-?estaci[oó]n|camposanto|cementerio|pol[ií]gono|desv[ií]o|entrada|complejo|plazoleta|edificio|ed|mall|town park|[aá]rea|brigada|[aá]rea recid\w*|numero \d+|comuna \d+)\b'


def lists():
    """-> the towns with a file (id, name, region, lat, lon, r, pop, cut)"""
    T = []
    for c in SPANISH:
        cut = {r['id'] for r in map(json.loads, open(ROOT / 'rows' / (c + '.jsonl'), encoding='utf8')) if r.get('cut') or r.get('n', 0) > 9300}
        for a in json.load(open(ROOT / 'pack' / (c + '.json'), encoding='utf8'))['t']: T.append(dict(id=a[0], cc=c, name=a[1], region=a[2], lat=a[3], lon=a[4], r=a[7], pop=a[8], cut=a[0] in cut))
    return T


def areas(T):
    """cities whose ground touches, together: each group is one job"""
    C = [t for t in T if t['cut']]; own = list(range(len(C)))
    def top(i):
        while own[i] != i: own[i] = own[own[i]]; i = own[i]
        return i
    for i, a in enumerate(C):
        for j in range(i):
            b = C[j]
            if a['cc'] == b['cc'] and abs(a['lat'] - b['lat']) < .5 and math.hypot((a['lon'] - b['lon']) * kx(a['lat']), (a['lat'] - b['lat']) * KY) < reach(a['pop']) + reach(b['pop']): own[top(i)] = top(j)
    G = collections.defaultdict(list)
    for i, a in enumerate(C): G[top(i)].append(a)
    return sorted(G.values(), key=lambda L: (-sum(reach(t['pop']) ** 2 for t in L), L[0]['id']))


def halves(X, W, k):
    """k groups of nearly the same weight: always across the longer side"""
    if k <= 1 or len(X) < 2: return [np.average(X, axis=0, weights=W)]
    a = 0 if np.ptp(X[:, 0]) > np.ptp(X[:, 1]) else 1; o = np.argsort(X[:, a], kind='stable'); c = np.cumsum(W[o]); m = int(np.searchsorted(c, c[-1] * (k // 2) / k)); m = min(max(m, 1), len(X) - 1)
    return halves(X[o[:m]], W[o[:m]], k // 2) + halves(X[o[m:]], W[o[m:]], k - k // 2)


def middles(X, W, wish):
    """middles of round pieces for the squares X with W houses"""
    C = np.array(halves(X, W, max(1, math.ceil(W.sum() / wish))))
    for _ in range(4):
        i = cKDTree(C).query(X)[1]; w = np.bincount(i, W, len(C)); C = np.stack([np.where(w > 0, np.bincount(i, W * X[:, a], len(C)) / np.maximum(w, 1e-9), C[:, a]) for a in (0, 1)], 1)
    return C


def cover(H, known):
    """H: houses in metres; known: [(x, y, r)] files there are -> [(x, y, r, houses in the circle)], share of the thick ground covered"""
    tree = cKDTree(H); have = np.zeros(len(H), bool)
    for x, y, r in known: have[tree.query_ball_point((x, y), r)] = True
    all_ = len(H); out = []
    for turn in range(4):
        L = H[~have]
        if len(L) < FEW: break
        S = np.floor(L / SQ).astype(np.int64); o = S.min(0); S -= o; grid = np.zeros(S.max(0) + 1, np.int32); np.add.at(grid, (S[:, 0], S[:, 1]), 1)
        lab, n = label(grid >= (THICK if not turn else 2), np.ones((3, 3))); size = np.bincount(lab.ravel(), grid.ravel(), n + 1); size[0] = 0; added = 0
        for g in np.nonzero(size >= FEW * (1 if turn else .5))[0]:
            q = np.argwhere(lab == g) if n < 40 else None
            if q is None: break
            added += one(q, grid, o, out, tree, have)
        else: q = 0
        if q is None:   # many groups: sorted once
            a, b = np.nonzero(lab); v = lab[a, b]; k = np.argsort(v, kind='stable'); a, b, v = a[k], b[k], v[k]; s = np.searchsorted(v, np.arange(1, n + 2))
            for g in np.nonzero(size >= FEW * (1 if turn else .5))[0]: added += one(np.stack([a[s[g - 1]:s[g]], b[s[g - 1]:s[g]]], 1), grid, o, out, tree, have)
        if not added: break
    return out, have.sum() / max(1, all_)


def one(q, grid, o, out, tree, have):
    X = (q + o + .5) * SQ; W = grid[q[:, 0], q[:, 1]].astype(float); C = middles(X, W, WISH); i = cKDTree(C).query(X)[1]; n = 0
    for k, (x, y) in enumerate(C):
        m = i == k
        if not m.any(): continue
        d = np.sort(np.hypot(X[m, 0] - x, X[m, 1] - y)); r = float(min(RMAX, max(RMIN, d[min(len(d) - 1, int(.985 * len(d)))] + 60))); near = np.array(tree.query_ball_point((x, y), r))
        if not len(near): continue
        if len(near) > MOST: e = np.hypot(tree.data[near, 0] - x, tree.data[near, 1] - y); r = float(np.sort(e)[MOST - 1]); near = near[e <= r]
        if (~have[near]).sum() < FEW: continue
        have[near] = True; out.append((float(x), float(y), r, len(near))); n += 1
    return n


def clean(nm):
    nm = tidy(nm); nm = re.sub(r'^(Barrio|Colonia|Col|Bo|Urbanizaci[oó]n|Urb|Poblaci[oó]n|Fraccionamiento|Fracc)\.? (?=\w{3})', '', nm, flags=re.I); nm = re.sub(r'\s*\(.*?\)', '', nm).strip(' -.,'); return nm[:1].upper() + nm[1:]


def names(P, N):
    """P: [(x, y, r, n, city)], N: [(name, kind, x, y)] -> [(name, [the others])], no name twice in a city"""
    use = collections.defaultdict(set); out = [None] * len(P)
    M = [(clean(nm), k, x, y) for nm, k, x, y in N if not re.search(BAD, nm, re.I)]; M = [m for m in M if 3 <= len(m[0]) <= 34 and re.search('[a-záéíóúñ]{2}', m[0], re.I)]; tree = cKDTree(np.array([m[2:] for m in M])) if M else None; mids = cKDTree(np.array([p[:2] for p in P]))
    for i in sorted(range(len(P)), key=lambda i: -P[i][3]):
        x, y, r, n, city = P[i]; L = []
        for j in tree.query_ball_point((x, y), r) if tree else []:
            nm, k, a, b = M[j]; d = math.hypot(a - x, b - y) / r; s = WORTH.get(k, 1.) * (.35 if re.search(POOR, nm, re.I) else 1.) - 1.6 * d - .5 * (len(nm) > 24) - .7 * bool(re.search(r'\d', nm)); L.append((s, nm, k, a, b))
        L.sort(key=lambda v: (-v[0], v[1])); seen = {}; mine = []
        for s, nm, k, a, b in L:
            if flat(nm) in seen or flat(nm) == flat(city['name']): continue
            seen[flat(nm)] = 1; mine.append((nm, mids.query((a, b))[1] == i))
        nm = next((v for v, m in mine if m and flat(v) not in use[city['id']]), None) or next((v for v, _ in mine if flat(v) not in use[city['id']]), None)
        if not nm:
            dx, dy = P[i][0] - city['x'], P[i][1] - city['y']; way = 'este norte oeste sur'.split()[int(((math.degrees(math.atan2(dy, dx)) + 45) % 360) // 90)]; nm = '%s de %s' % (way.capitalize(), city['name']); k = 2
            while flat(nm) in use[city['id']]: nm = '%s de %s %d' % (way.capitalize(), city['name'], k); k += 1
        use[city['id']].add(flat(nm)); out[i] = nm, [v for v, _ in mine if v != nm][:60]
    return out


def job(O, L, T):
    la, lo = float(np.mean([t['lat'] for t in L])), float(np.mean([t['lon'] for t in L])); k = kx(la); xy = lambda t: ((t['lon'] - lo) * k, (t['lat'] - la) * KY); t0 = time.time()
    tiles = set()
    for t in L:
        R = reach(t['pop']); a, b = R / KY, R / kx(t['lat'])
        for i in range(math.floor((t['lat'] - a) / .05), math.floor((t['lat'] + a) / .05) + 1):
            for j in range(math.floor((t['lon'] - b) / .05), math.floor((t['lon'] + b) / .05) + 1): tiles.add((i, j))
    w, s, e, n = min(j for _, j in tiles) * .05, min(i for i, _ in tiles) * .05, max(j for _, j in tiles) * .05 + .05, max(i for i, _ in tiles) * .05 + .05
    F = [f[1] for f in O.files if f[0] == 'building' and f[2] < e and f[4] > w and f[3] < n and f[5] > s]
    O.c.execute('CREATE OR REPLACE TEMP TABLE q (i INTEGER, j INTEGER)'); O.c.execute('INSERT INTO q SELECT unnest(?), unnest(?)', [[i for i, _ in tiles], [j for _, j in tiles]])
    for go in range(5):
        try:
            A = O.c.execute(f"""WITH b AS (SELECT (bbox.xmin::DOUBLE + bbox.xmax) / 2 x, (bbox.ymin::DOUBLE + bbox.ymax) / 2 y, (bbox.xmax::DOUBLE - bbox.xmin) * {k} * (bbox.ymax::DOUBLE - bbox.ymin) * {KY} a FROM read_parquet({F})
                WHERE bbox.xmin < {e} AND bbox.xmax > {w} AND bbox.ymin < {n} AND bbox.ymax > {s}) SELECT x, y FROM b JOIN q ON floor(y / .05) = q.i AND floor(x / .05) = q.j WHERE a >= 25""").fetchnumpy(); break
        except Exception as x:
            print('again:', str(x)[:200], flush=True)
            if go == 4: raise
    H = np.stack([(np.asarray(A['x'], float) - lo) * k, (np.asarray(A['y'], float) - la) * KY], 1); ok = np.zeros(len(H), bool); tree = cKDTree(H)
    for t in L: ok[tree.query_ball_point(xy(t), reach(t['pop']))] = True
    H = H[ok]; known = [(*xy(t), t['r']) for t in T if t['cc'] == L[0]['cc'] and s - .05 < t['lat'] < n + .05 and w - .05 < t['lon'] < e + .05]
    if len(H) < FEW: return []
    Q, share = cover(H, known); N = []
    for kd, wh, cols in (('division', "names.primary IS NOT NULL AND subtype IN ('neighborhood', 'macrohood', 'microhood', 'locality', 'borough')", 'b.names.primary, b.subtype, ST_X(b.geometry), ST_Y(b.geometry)'), ('land_use', "names.primary IS NOT NULL AND class = 'residential'", "b.names.primary, 'land', ST_X(ST_Centroid(b.geometry)), ST_Y(ST_Centroid(b.geometry))")):
        N += [(r[1], r[2], (r[3] - lo) * k, (r[4] - la) * KY) for r in O.near(kd, [('all', w, s, e, n)], cols, wh)]
    for t in L: t['x'], t['y'] = xy(t)
    P = [(*p, min(L, key=lambda t: math.hypot(p[0] - t['x'], p[1] - t['y']) / math.sqrt(max(t['pop'], 9000)))) for p in Q]; nm = names(P, N) if P else []
    big = max(L, key=lambda t: t['pop']); print('%s and %d more: %d houses, %d files, %.1f%% covered, %.0f s' % (big['id'] + ' ' + big['name'], len(L) - 1, len(H), len(P), 100 * share, time.time() - t0), flush=True)
    return [(c['id'], a, '|'.join(o), '%.6f' % (la + y / KY), '%.6f' % (lo + x / k), '%d' % r, str(c0), c['name'], c['region']) for (x, y, r, c0, c), (a, o) in zip(P, nm)]


if __name__ == '__main__':
    K, N = int(sys.argv[1]), int(sys.argv[2]); only = sys.argv[3:]; T = lists(); G = [g for g in areas(T) if not only or g[0]['cc'] in only]; load = [0.] * N; mine = []
    for g in G:
        i = load.index(min(load)); load[i] += sum(reach(t['pop']) ** 2 for t in g) / 1e6 + 20
        if i == K: mine.append(g)
    print(len(G), 'groups of cities,', len(mine), 'here', flush=True); O = Overture(); rows = []; bad = 0
    for g in mine:
        try: rows += job(O, g, T)
        except Exception as x: bad += 1; print('ERROR', g[0]['id'], g[0]['name'], type(x).__name__, x, flush=True)
    n = collections.Counter(); out = []
    for r in sorted(rows, key=lambda r: (r[0], -int(r[6]), r[1])): n[r[0]] += 1; out.append((r[0] + '-' + str(n[r[0]]), *r[1:]))
    p = ROOT / 'quarters'; p.mkdir(exist_ok=True); (p / f'part-{K:03d}.tsv').write_text(''.join('\t'.join(r) + '\n' for r in out), encoding='utf8', newline='\n'); print(len(out), 'quarters', bad, 'errors'); sys.exit(bad > 0)
