"""The main square of the towns that do not fit in a file (more than 9,000 houses): where the town hall, the cathedral and the square stand together.
    python tools/squares.py <part> <parts>  -> rows/part-sq-*.tsv        python tools/squares.py join  -> lists/square.tsv, and their middles in frames/
Only for them: a smaller town is shown whole, whatever its middle is."""
import collections, sys, time
import numpy as np
from data import *

FAR_ = 2800.; BIG = 9000
NO = r'evang|cristian|pentec|adventis|(iglesia|templo|misi[oó]n)( \w+)? bautista|metodis|mormon|\bfe\b|milagro|gloria|avivam|restaura|poder (de|judicial)|bendici|catedral de la familia|adoraci|museo|polic|delegaci|secretar|direcci|oficina|\bex\b|^antigu|estaciona|parking|hotel|restauran|caf[eé]|tienda|farmacia|sub ?alcald|comisar|juzgado|registro|deport|infantil|biblioteca|juegos|dif\b'
HALL = r'^(el |la |h\.? ?)?(palacio (municipal|de gobierno|de la municipalidad|consistorial|del ayuntamiento)|presidencia municipal|gobierno municipal|(honorable |ilustre |i\. )?(ayuntamiento|municipalidad|municipio)|alcald[ií]a|intendencia|casa consistorial|cabildo)'
CATH = r'^(la |santa |s\.? ?)?(iglesia )?(bas[ií]lica )?(catedral|iglesia matriz|iglesia catedral|bas[ií]lica menor|bas[ií]lica)\b|\bcatedral (de|del|metropolitana|bas)'
PARISH = r'^(la )?(parroquia|templo parroquial|iglesia parroquial|santuario|convento|iglesia (de )?(san|santa|santo|la|el|nuestra|inmaculada))\b'
MAIN = r'^(la |el )?(z[oó]calo|(plaza|parque|jard[ií]n|plazuela)( p[uú]blic[oa])?( de| del| de la| la)? ?(armas|principal|central|mayor|constituci|bol[ií]var|san mart[ií]n|independencia|25 de mayo|hidalgo|libertad|matriz|municipal|ju[aá]rez|santander|moraz[aá]n|rep[uú]blica|centro|h[eé]roes|catedral|los m[aá]rtires|vicente guerrero|benito|mart[ií]))'
SQUARE = r'^(la |el )?(plaza|plazuela)\b'
RX = [(k, re.compile(p, re.I), w, cap) for k, p, w, cap in (('hall', HALL, 2., 3.), ('cathedral', CATH, 2.5, 3.), ('square', MAIN, 2., 3.), ('church', PARISH, 1., 1.5), ('plaza', SQUARE, .5, 1.))]; NO = re.compile(NO, re.I); CAP = dict([(k, c) for k, _, _, c in RX] + [('name', 1.5)])


ONLY = re.compile(r'(la |el )?(plaza (simon )?bolivar|plaza (de armas|principal|mayor)|parque (central|principal)|zocalo)( de| del)?$')   # there is one in a town
HERS = re.compile(r'armas|principal|central|mayor', re.I); COMMON = {'centro', 'central', 'independencia', 'constitucion', 'libertad', 'libertador', 'hidalgo', 'juarez', 'benito juarez', 'bolivar', 'morelos', 'la merced', 'la catedral', 'el centro'}


def hers(k, nm, names):
    """a town hall, a cathedral or a main square with the name of a town that is beside this one"""
    return (k in ('hall', 'cathedral') or k == 'square' and HERS.search(nm)) and any(re.search(r'\b' + re.escape(u) + r'\b', flat(nm)) for u in names)


def frames():
    F = {}
    for c in SPANISH:
        for r in csv.DictReader(open(ROOT / 'frames' / (c + '.tsv'), encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE): F[r['id']] = r
    return F


def best(t, P, others=(), names=()):
    """P: [(name, x, y, sure)] metres from the middle of now, and ('', x, y, 1) the point of its name -> x, y, how much, what is there
    others: [(x, y, name)] towns around that are not five times smaller. A square that is nearer to one of them is theirs, unless something there has the name of this town."""
    own = [(0., 0.)] + [(x, y) for nm, x, y, _ in P if nm == '']; me = flat(t['name'])
    L = []; seen = set()
    for nm, x, y, s in P:
        if math.hypot(x, y) > FAR_: continue
        u = min(others, key=lambda o: math.hypot(x - o[0], y - o[1]), default=None)
        if nm and u and math.hypot(x - u[0], y - u[1]) < min(math.hypot(x - a, y - b) for a, b in own) and not (me in flat(nm) and (flat(u[2]) not in flat(nm) or flat(u[2]) in me)): continue
        if nm == '': L.append(('name', x, y, 1.5, 'point of the name')); continue
        if NO.search(nm): continue
        k = next(((k, w) for k, rx, w, _ in RX if rx.search(nm)), None)
        if k and me not in flat(nm) and hers(k[0], nm, names): continue
        if not k or (k[0], round(x / 40), round(y / 40)) in seen: continue
        seen.add((k[0], round(x / 40), round(y / 40))); L.append((k[0], x, y, k[1] * s * (1.3 if k[0] == 'hall' and me in flat(nm) else 1), nm))
    if not L: return None
    X = np.array([[l[1], l[2]] for l in L]); W = np.array([l[3] for l in L]); top = None
    for i in range(len(L)):
        g = np.exp(-((X - X[i]) ** 2).sum(1) / 160 ** 2); by = collections.defaultdict(float)
        for j in range(len(L)): by[L[j][0]] += W[j] * g[j]
        v = sum(min(CAP[k], q) for k, q in by.items()) - .5 * math.hypot(*X[i]) / 1000
        if top is None or v > top[0]: near = g > .3; top = v, (X[near] * (W * g)[near, None]).sum(0) / (W * g)[near].sum(), [L[j][4] for j in np.argsort(-W * g)[:4] if g[j] > .3], [k for k, q in by.items() if q > .5]
    return top


def run(k, n):
    F = frames(); A = [(t, float(F[t['id']]['lat']), float(F[t['id']]['lon'])) for t in towns(SPANISH) if t['id'] in F and not (F[t['id']]['note'] or '').startswith('left')]
    p = ROOT / 'lists/square.tsv'; Q = {v[0]: (float(v[1]), float(v[2])) for v in (l.split('\t') for l in p.read_text('utf8').splitlines()[1:]) if good(v) and flat(v[6]) in flat(v[7])} if p.exists() else {}   # what an earlier run found: where the towns around really are
    A = [(t, *Q.get(t['id'], (a, b))) for t, a, b in A]
    two = {l.split('\t')[0] for f in ('same', 'near') for l in (ROOT / f'lists/{f}.tsv').read_text('utf8').splitlines()[1:]}; A = [a for a in A if a[0]['id'] not in two]; la, lo = np.array([a[1] for a in A]), np.array([a[2] for a in A])
    def around(t):
        x, y = (lo - t['lo']) * kx(t['la']), (la - t['la']) * KY
        near = [(x[i], y[i], A[i][0]) for i in np.nonzero(np.hypot(x, y) < 2 * FAR_)[0] if A[i][0]['id'] != t['id']]
        return [(a, b, u['name']) for a, b, u in near if u['pop'] * 5 > t['pop']], {flat(u['name']) for _, _, u in near if len(flat(u['name'])) > 4} - COMMON - {flat(v) for v in [t['name'], *t['other'].split('|')]}
    T = [t for t in towns(SPANISH) if t['id'] in F and int(F[t['id']]['pieces']) > BIG and not (F[t['id']]['note'] or '').startswith('left')]; S = compact(T, 40); T = [t for s in S[k * len(S) // n:(k + 1) * len(S) // n] for t in s]; O = Overture(); t0 = time.time(); out = []
    for B in compact(T, 40):
        for t in B: t['la'], t['lo'] = float(F[t['id']]['lat']), float(F[t['id']]['lon'])
        box_ = [box(t['id'], t['la'], t['lo'], FAR_) for t in B]; by = {t['id']: t for t in B}; P = collections.defaultdict(list); m = lambda id, x, y: ((x - by[id]['lo']) * kx(by[id]['la']), (y - by[id]['la']) * KY)
        for id, nm, s, x, y, st in O.near('place', box_, 'b.names.primary, b.confidence, ST_X(b.geometry), ST_Y(b.geometry), b.operating_status', "names.primary IS NOT NULL AND confidence > 0.3"):
            if (st or 'open') == 'open': P[id].append((nm, *m(id, x, y), .5 + .5 * s))
        for id, nm, x, y in O.near('land_use', box_, 'b.names.primary, ST_X(ST_Centroid(b.geometry)), ST_Y(ST_Centroid(b.geometry))', "names.primary IS NOT NULL AND subtype IN ('park', 'pedestrian', 'recreation')"): P[id].append((nm, *m(id, x, y), 1.))
        for id, nm, x, y, land, sub in O.near('division', box_, 'b.names.primary, ST_X(b.geometry), ST_Y(b.geometry), b.country, b.subtype', "names.primary IS NOT NULL AND subtype IN ('locality', 'localadmin', 'borough', 'macrohood', 'neighborhood')"):
            t = by[id]
            if land == id[:2].upper() and flat(nm) in {flat(v) for v in [t['name'], *t['other'].split('|')] if v}: P[id].append(('', *m(id, x, y), 1.))
        for t in B:
            b = best(t, P[t['id']], *around(t))
            if b: v, (x, y), what, kinds = b; out.append('%s\t%.6f\t%.6f\t%.1f\t%d\t%s\t%s\t%s' % (t['id'], t['la'] + y / KY, t['lo'] + x / kx(t['la']), v, math.hypot(x, y), '+'.join(kinds), t['name'], ' | '.join(what).replace('\t', ' ')))
        print(len(out), 'of', len(T), '%.0f s' % (time.time() - t0), flush=True)
    (ROOT / 'rows').mkdir(exist_ok=True); (ROOT / f'rows/part-sq-{k:03d}.tsv').write_text('\n'.join(out) + '\n', encoding='utf8', newline='\n')


def good(v):
    """v: a row of lists/square.tsv. Two strong things together, or one that cannot be anything else"""
    s = float(v[3]); K = set(v[5].split('+')); me = flat(v[6]); W = [(w, flat(w)) for w in v[7].split(' | ')]; mine = re.compile(r'\b' + re.escape(me) + r'\b')
    if s >= 4 and len(K - {'name', 'plaza'}) >= 2 or s >= 3.2 and 'name' in K and len(K) > 1: return True
    if s >= 2.4 and len(K) > 1 and any(k in K and dict((a, b) for a, b, *_ in RX)[k].search(w) and mine.search(f) for k in ('hall', 'cathedral') for w, f in W): return True
    if s >= 2.5 and 'square' in K and K & {'hall', 'cathedral'} or s >= 3.4 and {'square', 'church'} <= K: return True
    return s >= 1.8 and 'square' in K and any(ONLY.match(mine.sub('', f).strip()) for _, f in W)


def apply():
    """the middle of these towns is their square"""
    p = ROOT / 'lists/square.tsv'; h = ROOT / 'lists/square-by-hand.tsv'; done = []; Q = {}
    if p.exists(): Q = {v[0]: v for v in (l.split('\t') for l in p.read_text('utf8').splitlines()[1:]) if good(v)}
    if h.exists(): Q.update({v[0]: v for v in (l.split('\t') for l in h.read_text('utf8').splitlines()[1:])})
    if (ROOT / 'PUBLISHED').exists(): return []
    for c in SPANISH:
        f = ROOT / 'frames' / (c + '.tsv'); L = f.read_text('utf8').splitlines()
        for i, l in enumerate(L):
            r = l.split('\t')
            if r[0] in Q and int(r[4]) > BIG and r[1:3] != Q[r[0]][1:3]: r[1:3] = Q[r[0]][1:3]; r[6] = (r[6] + '; ' if r[6] and 'its square' not in r[6] else '') + 'its square'; L[i] = '\t'.join(r); done.append(r[0])
        f.write_text('\n'.join(L) + '\n', encoding='utf8', newline='\n')
    return done


if __name__ == '__main__':
    if sys.argv[1] == 'join':
        R = [l for p in sorted((ROOT / 'rows').glob('part-sq-*.tsv')) for l in p.read_text('utf8').splitlines() if l]
        if R: (ROOT / 'lists/square.tsv').write_text('id\tlat\tlon\thow sure\tmetres from the middle of before\tkinds\tname\twhat stands there\n' + '\n'.join(sorted(R)) + '\n', encoding='utf8', newline='\n')
        for p in (ROOT / 'rows').glob('part-sq-*.tsv'): p.unlink()
        done = apply(); todo = ROOT / 'frames/changed.txt'; todo.write_text('\n'.join(sorted({*done, *(todo.read_text().split() if todo.exists() else [])})) + '\n'); print(len(R), 'squares', len(done), 'middles moved')
    else: run(int(sys.argv[1]), int(sys.argv[2]))
