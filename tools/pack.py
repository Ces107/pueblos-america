"""One small file for each town: pack/<cc>/<id>.bin. The same shape as the files of cesio.es/pueblos ('T3'), so the same programs read them.
    python tools/pack.py <part> <parts> [country ... | changed]        python tools/pack.py ids mx-123 gt-45 ...
Reads frames/<cc>.tsv (the middle and the radius of each town: fixed).

The .bin, gzipped: 'T3', length of the head (4 bytes, small end first), head (JSON), then columns one after another, every number a varint of 7 bits a byte:
  year (0, not known) - use (0, not known) - homes (1: this house can be lit; 0: it stands in the file of a nearer town too, and is lit there) - floors * 2 + 1 (a guess) - top (0) -
  reference: number of the house (difference with the one before, zigzag) - sheet (0: head.sheets is the id of the town) -
  rings: number of polygons, for each polygon the number of rings, for each ring the number of points - x of all points, then y of all, zigzag, in units of 20 cm, from the point before
  x to the east, y to the north, from the middle in the head; metres = degrees * 111320 * cos(lat) and degrees * 110574
Head: id, name, lat, lon, r (metres), n (houses), mon {house: [name, 0, 0, kind]}, marks [[kind, name, x, y]], streets [[name, width, [x, y, x, y, ...]]], water [[name, [x, y, ...]]], the edge of an area; metres.
Kinds: c church, s school, a town hall, h hospital, m market, p square or park, k cemetery, d sports ground."""
import collections, json, math, os, re, sys, time, zlib
import numpy as np, shapely
from data import *
from houses import houses

NMAX = 9500; EDGE = 40.


def varint(a):
    a = np.asarray(a, np.uint64); n = np.ones(len(a), np.int64)
    for k in (7, 14, 21, 28): n += a >= (1 << k)
    o = np.zeros(int(n.sum()), np.uint8); p = np.concatenate([[0], n.cumsum()[:-1]]).astype(np.int64)
    for k in range(5):
        m = n > k; o[p[m] + k] = ((a[m] >> np.uint64(7 * k)) & np.uint64(127)).astype(np.uint8) | np.where(n[m] > k + 1, 128, 0).astype(np.uint8)
    return o.tobytes()


zig = lambda a: np.where(a >= 0, a * 2, -a * 2 - 1)


def outline(g):
    """polygons -> rings of whole units of 20 cm, closed, without points that lie on a line; courtyards under 8 m2 are left out"""
    P = []
    for q in shapely.get_parts(g):
        L = []
        for i in range(-1, shapely.get_num_interior_rings(q)):
            r = shapely.get_exterior_ring(q) if i < 0 else shapely.get_interior_ring(q, i)
            if i >= 0 and shapely.area(shapely.polygons(r)) < 8: continue
            c = np.rint(shapely.get_coordinates(shapely.simplify(r, .25)) * 5).astype(np.int64); c = c[np.r_[True, (np.diff(c, axis=0) != 0).any(1)]]
            if len(c) < 4:
                if i < 0: break
                continue
            L.append(c)
        if L: P.append(L)
    return P


def write(path, head, P, homes=None):
    n = len(P); rings = []; Q = []
    for polys in P:
        rings.append(len(polys))
        for L in polys: rings.append(len(L)); rings += [len(c) for c in L]; Q += L
    D = np.diff(np.concatenate(Q), axis=0, prepend=[[0, 0]]); one = np.ones(n, np.int64); can = one if homes is None else homes.astype(np.int64); no = np.zeros(n, np.int64); d = one.copy(); d[0] = 0
    head['sheets'] = head['id']; head['odd'] = {}
    h = json.dumps(head, ensure_ascii=False, separators=(',', ':')).encode(); raw = b''.join((b'T3', len(h).to_bytes(4, 'little'), h, varint(no), varint(no), varint(can), varint(one * 3), varint(no), varint(zig(d)), varint(no), varint(rings), varint(zig(D[:, 0])), varint(zig(D[:, 1]))))
    c = zlib.compressobj(9, zlib.DEFLATED, 31, 9); b = c.compress(raw) + c.flush(); path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b); return len(b)


# ---------- what helps to find a house
SHORT = r'[IVXLC]+|[^AEIOU]+|COBA\w*|CONALEP|CE[CB]\w*|CBT\w*|IMSS|ISSSTE\w*|SENA|INE\w|INTECAP|CESFAM|EPJA|IES?|ESBA\w*|EST|UMF|ESE|EAP'
SMALL = set('de del la las los el y e a en para con da do das dos'.split())


def tidy(s):
    s = re.sub(r'\s+', ' ', re.sub('[\"“”„‟″«»`´]|\'\'', '', s or '')).strip(' .,-|'); w = s.split()
    if s.isupper() and len(s) > 5: s = ' '.join(v.lower() if i and v.lower() in SMALL else v if len(v) < 3 or re.fullmatch(SHORT, v) else v.capitalize() for i, v in enumerate(w))
    s = ' '.join(v.lower() if i and v.lower() in SMALL else v.capitalize() if len(v) > 3 and v.isupper() and v.isalpha() and not re.fullmatch(SHORT, v) and ' ' in s else v for i, v in enumerate(s.split()))
    if ' ' in s and s[1:] == s[1:].lower(): s = ' '.join(v if i and v in SMALL else v[:1].upper() + v[1:] for i, v in enumerate(s.split()))
    s = re.sub(r'^(Esc|Col|Inst|Parr|Hosp|Secc?|Prim)\. ?', lambda m: {'Esc': 'Escuela', 'Col': 'Colegio', 'Inst': 'Instituto', 'Parr': 'Parroquia', 'Hosp': 'Hospital', 'Sec': 'Secundaria', 'Secc': 'Sección', 'Prim': 'Primaria'}[m[1]] + ' ', s)
    return s[:1].upper() + s[1:]


SAYS = dict(c=r'iglesia|parroquia|templo|capilla|catedral|bas[ií]lica|santuario|convento|ermita|igreja|matriz|par[óo]quia',
            s=r'escuela|colegio|liceo|instituto|primaria|secundaria|jard[ií]n de (ni|inf)|preparatoria|bachiller|universidad|unidad educativa|centro educativo|preescolar|kinder|cobae|conalep|cecyt|telesecundaria|escola|col[ée]gio|n[uú]cleo educativo',
            a=r'^(ilustre |honorable |h\. ?|gobierno )?(municipalidad|municipio de|alcald[ií]a|ayuntamiento|palacio municipal|presidencia municipal|intendencia|gobierno municipal|gobierno parroquial|prefeitura|c[âa]mara municipal)',
            h=r'hospital|cl[ií]nica|centro de salud|puesto de salud|sanatorio', m=r'mercado|plaza de mercado', p=r'parque|plaza|z[óo]calo|alameda|jard[ií]n|pra[çc]a', k=r'cementerio|pante[óo]n|camposanto|cemit[ée]rio', d=r'estadio|cancha|coliseo|gimnasio|deportiv|est[áa]dio')
NOT = r'super ?mercado|hiper ?mercado|mini ?m[ae]r|auto ?escuela|escuela de (manejo|f[uú]t|danza|baile|m[uú]sica|belleza|conduc)|veterinari|dental|parqueadero|parque industrial|cerrad[oa]|farmacia|zapater|agencia'
PLAIN = set('iglesia escuela colegio instituto primaria secundaria jardin ninos templo capilla parroquia catedral hospital clinica centro salud publica general urbana rural federal estatal municipal educativa unidad cristiana catolica parque plaza principal'.split())
MOST = dict(c=4, s=5, a=1, h=2, m=1, p=4, k=1, d=2)
FIRST = r'parroquia|catedral|bas[ií]lica|santuario|templo de|convento|matriz|san |santa |santo |nuestra se|virgen|inmaculada|asunci'


def kind(cat):
    cat = cat or ''
    return 'c' if 'christian' in cat or 'catholic' in cat or cat in ('place_of_worship', 'church', 'cathedral') else 's' if cat in ('place_of_learning', 'school', 'elementary_school', 'middle_school', 'high_school', 'preschool', 'education', 'college_university', 'public_school', 'private_school', 'kindergarten', 'college', 'university') \
        else 'a' if cat in ('government_office', 'community_and_government', 'city_hall', 'town_hall', 'local_and_state_government_offices') else 'h' if cat in ('hospital', 'clinic', 'medical_center') else 'm' if cat in ('market', 'public_market', 'farmers_market', 'marketplace') else 'p' if cat in ('park', 'plaza', 'public_plaza') else 'k' if cat == 'cemetery' else 'd' if cat in ('stadium', 'pitch', 'sports_complex', 'stadium_arena', 'sports_centre') else ''


def landmarks(L, r, town):
    """L: [(kind, name, x, y, how sure)] -> the ones worth a word, each once"""
    G = collections.defaultdict(list)
    for k, nm, x, y, sure in L:
        nm = tidy(nm); d = math.hypot(x, y)
        if not k or d > r or not (3 < len(nm) <= 48) or not re.search(SAYS[k], nm, re.I) or re.search(NOT, nm, re.I) or re.search(r'https?:|www\.|@|\d{5}|[^\x00-\u024f\u2018\u2019\u2013º°ª]', nm): continue
        if k == 'c': sure += .5 * bool(re.search(FIRST, nm, re.I)) + .4 * ('catedral' in nm.lower())
        if flat(nm) in (flat(w) for w in ('Iglesia', 'Escuela', 'Colegio', 'Parque', 'Plaza', 'Templo', 'Capilla', 'Hospital', 'Clínica', 'Cancha', 'Jardín', 'Instituto')): sure -= .45   # it says what it is, not which
        G[k].append((sure - .25 * d / r, nm, x, y))
    out = []
    for k, v in G.items():
        have = []
        for s, nm, x, y in sorted(v, key=lambda a: (-a[0], a[1])):
            f = set(flat(nm).split()) - SMALL - PLAIN - set(flat(town).split())
            if len(have) >= MOST[k] or any(math.hypot(x - a, y - b) < 60 or f == g and (f or math.hypot(x - a, y - b) < 400) for _, a, b, g in have): continue
            have.append((nm, x, y, f))
        out += [(k, nm, x, y) for nm, x, y, _ in have]
    return out


WIDTH = dict(motorway=7, trunk=7, primary=7, secondary=7, tertiary=5, residential=5, unclassified=5, living_street=5, pedestrian=5, unknown=5, service=2, track=2, path=2, footway=2, steps=2, cycleway=2, bridleway=2)


def lines(L, circle, eps, least=0):
    """L: [(name, width, line in metres)] -> pieces with one name and one width joined end to end, cut to the circle, in whole metres, longest first"""
    G = collections.defaultdict(list)
    for nm, w, g in L: G[nm, w].append(g)
    out = []
    for (nm, w), v in sorted(G.items()):
        g = shapely.intersection(shapely.union_all(shapely.set_precision(np.array(v, object), .05)), circle)
        if g.geom_type != 'LineString': g = shapely.line_merge(shapely.multilinestrings([q for q in shapely.get_parts(g) if q.geom_type == 'LineString'] or [shapely.linestrings([[0, 0], [0, 0]])]))
        for q in shapely.get_parts(shapely.simplify(g, eps)):
            if q.length < max(1, least if not nm else 1): continue
            c = np.rint(shapely.get_coordinates(q)).astype(int); c = c[np.r_[True, (np.diff(c, axis=0) != 0).any(1)]]
            if len(c) > 1: out.append((q.length, nm, w, c.ravel().tolist()))
    return [[nm, w, c] for _, nm, w, c in sorted(out, key=lambda a: (-a[0], a[1]))]


STREET = [(r'^(cl|cll|c)\.? (?=\w)', 'Calle '), (r'^(cra|kr|cr|carr?)\.? (?=\w)', 'Carrera '), (r'^av(da|e)?\.? (?=\w)', 'Avenida ')]


def street(nm):
    nm = tidy(nm)
    for a, b in STREET: nm = re.sub(a, b, nm, flags=re.I)
    return nm if len(nm) <= 40 else ''


# ---------- a town
def town(t, f, got, whose=None):
    """whose(x, y) -> which houses can be lit in this file; without it, all"""
    lat, lon, r = f['lat'], f['lon'], f['r']; k = kx(lat); m = lambda a: (a - [lon, lat]) * [k, KY]; geo = lambda b: shapely.transform(shapely.from_wkb(b), m)
    B = sorted(got['building'], key=lambda b: b[0]); R = houses([geo(b[1]) for b in B])
    if not R: return None
    c = np.array([(g.centroid.x, g.centroid.y) for g, _ in R]); d = np.hypot(c[:, 0], c[:, 1]); cut = False
    if (d <= r).sum() > NMAX: r = int(np.sort(d)[NMAX - 1]); cut = True
    sel = np.nonzero(d <= r)[0]; P = [outline(R[i][0]) for i in sel]; ok = [i for i, p in enumerate(P) if p]; sel = sel[ok]; P = [P[i] for i in ok]
    if not P: return None
    q = np.array([p[0][0][0] for p in P]); g = ((q + 13000) // 150).clip(0, 255); z = np.zeros(len(P), np.int64)
    for b in range(8): z |= ((g[:, 0] >> b) & 1) << (2 * b) | ((g[:, 1] >> b) & 1) << (2 * b + 1)
    o = np.lexsort((q[:, 1], q[:, 0], z)); P = [P[i] for i in o]; sel = sel[o]; G = np.array([R[i][0] for i in sel], object)
    # landmarks: on a building of the file, or beside it
    L = []
    for nm, cat, prim, sure, x, y, state in got['place']:
        if state in ('permanently_closed', 'closed') or not nm or (sure or 0) < .45: continue
        L.append((kind(cat) or kind(prim), nm, (x - lon) * k, (y - lat) * KY, float(sure)))
    for nm, sub, cl, wkb in got['land_use']:
        g_ = geo(wkb).representative_point(); kd = 'p' if cl in ('park', 'plaza', 'garden', 'recreation_ground') or sub == 'park' and re.search(SAYS['p'], nm or '', re.I) else 'k' if cl in ('cemetery', 'grave_yard') else 's' if sub == 'education' else 'h' if cl == 'hospital' else 'd' if cl in ('stadium', 'pitch', 'sports_centre') else ''
        if kd and kd in 'pd' and re.search(SAYS['m'], nm or '', re.I): kd = 'm'
        if kd and kd in 'pm' and re.search(SAYS['d'], nm or '', re.I): kd = 'd'
        if kd: L.append((kd, nm or ('Cemitério' if t['cc'] in ('br', 'pt') else 'Cementerio' if kd == 'k' else ''), g_.x, g_.y, .95))
    for b in B:
        if b[2]:
            g_ = geo(b[1]).representative_point(); s = (b[3] or '') + ' ' + (b[4] or ''); kd = 'c' if re.search('church|chapel|cathedral|religious|mosque|temple', s) else 's' if re.search('school|education|university|college|kindergarten', s) else 'a' if re.search('townhall|town_hall|civic|government', s) else 'h' if 'hospital' in s else next((v for v in 'cahsm' if re.search(SAYS[v], b[2], re.I)), '')
            L.append((kd, b[2], g_.x, g_.y, 1.))
    mon, marks = {}, []; tree = shapely.STRtree(G); big = shapely.area(G)
    for kd, nm, x, y in landmarks(L, r, t['name']):
        i = tree.query(shapely.points(x, y), 'dwithin', 12.) if kd in 'csah' else []
        i = sorted((v for v in i if big[v] >= (90 if kd == 'c' else 60) and str(v) not in mon), key=lambda v: (round(shapely.distance(G[v], shapely.points(x, y))), -big[v]))
        if len(i): mon[str(i[0])] = [nm, 0, 0, kd]
        else: marks.append([kd, nm, round(x), round(y)])
    circle = shapely.buffer(shapely.points(0, 0), r, quad_segs=12)
    streets = lines([(street(nm), WIDTH[cl or 'unknown'], geo(w)) for nm, cl, sub, w in got['segment'] if (cl or 'unknown') in WIDTH and sub not in ('sidewalk', 'crosswalk', 'driveway', 'parking_aisle')], circle, 1.2, 40)
    W = collections.defaultdict(list)
    for nm, sub, cl, w in got['water']:   # rivers drawn as a line get a width, so that all water is an area
        if sub in ('river', 'stream', 'canal', 'lake', 'reservoir', 'ocean', 'pond', 'water') and cl not in ('swimming_pool', 'ditch', 'drain', 'fountain'):
            g_ = geo(w)
            if 'Line' in g_.geom_type: g_ = shapely.buffer(shapely.simplify(shapely.intersection(g_, shapely.buffer(circle, 60)), 1.5), 5. if sub == 'river' else 3. if sub == 'canal' else 1.8, quad_segs=1, cap_style='flat', join_style='mitre', mitre_limit=2.)
            elif 'Polygon' not in g_.geom_type: continue
            W[tidy(nm)].append(shapely.make_valid(g_))
    water = []; named = shapely.union_all(np.array([g_ for nm, v in W.items() if nm for g_ in v], object), grid_size=.05) if any(W) else None
    for nm, v in sorted(W.items(), key=lambda a: (a[0] == '', a[0])):
        g_ = shapely.intersection(shapely.union_all(np.array(v, object), grid_size=.05), circle)
        if not nm and named is not None: g_ = shapely.difference(g_, named, grid_size=.05)
        for q in shapely.get_parts(shapely.simplify(g_, 1.5)):
            if q.geom_type != 'Polygon' or q.area < 250: continue
            c = np.rint(shapely.get_coordinates(shapely.get_exterior_ring(q))).astype(int); water.append((q.area, nm, c.ravel().tolist()))
    water = [[nm, c] for _, nm, c in sorted(water, key=lambda a: (-a[0], a[1]))]
    if whose:   # the streets of a quarter: for the search of its city, and its name when nobody has one for it
        LEN = collections.Counter()
        for nm, w, c_ in streets:
            if nm: LEN[nm] += sum(math.hypot(c_[i + 2] - c_[i], c_[i + 3] - c_[i + 1]) for i in range(0, len(c_) - 2, 2))
        if t.get('auto') and LEN: t = dict(t, name=LEN.most_common(1)[0][0])
    head = dict(id=t['id'], name=t['name'], lat=lat, lon=lon, r=int(r), n=len(P), mon=mon, marks=marks, streets=streets, water=water)
    can = None
    if whose: a = [np.concatenate([L[0] for L in p]) for p in P]; can = whose(np.array([(v[:, 0].min() + v[:, 0].max()) / 10 for v in a]), np.array([(v[:, 1].min() + v[:, 1].max()) / 10 for v in a]))
    b = write(ROOT / 'pack' / t['cc'] / (t['id'] + '.bin'), head, P, can); src = collections.Counter(v[5] for v in B)
    return dict(id=t['id'], **(dict(name=t['name'], st=[v for v, _ in LEN.most_common()]) if whose else {}), n=len(P), can=len(P) if can is None else int(can.sum()), r=int(r), cut=cut, bytes=b, raw=len(B), names=len({s[0] for s in streets if s[0]}), marks=len(mon) + len(marks), water=len(head['water']), src=dict(src), med=round(float(np.median(big))), big=int((big > 2500).sum()))


def frames(countries):
    F = {}
    for c in countries:
        p = ROOT / 'frames' / (c + '.tsv')
        if p.exists():
            for r in csv.DictReader(open(p, encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE): F[r['id']] = dict(lat=float(r['lat']), lon=float(r['lon']), r=int(r['radius']), note=r['note'] or '')
    return F


def run(T, out, F=None, whose=None):
    O = Overture(); F = F or frames(sorted({t['cc'] for t in T})); T = [t for t in T if t['id'] in F and not F[t['id']]['note'].startswith('left out')]; t0 = time.time(); n = 0; out.parent.mkdir(exist_ok=True)
    ASK = dict(building=("b.id, ST_AsWKB(b.geometry), b.names.primary, b.subtype, b.class, b.sources[1].dataset", 'true'), place=('b.names.primary, b.basic_category, b.taxonomy.primary, b.confidence, ST_X(b.geometry), ST_Y(b.geometry), b.operating_status, b.sources[1].dataset', 'true'),
               segment=('b.names.primary, b.class, b.subclass, ST_AsWKB(b.geometry), b.sources[1].dataset', "subtype = 'road'"), water=('b.names.primary, b.subtype, b.class, ST_AsWKB(b.geometry)', 'true'), land_use=('b.names.primary, b.subtype, b.class, ST_AsWKB(b.geometry)', "(names.primary IS NOT NULL AND subtype IN ('park', 'education', 'medical', 'recreation', 'pedestrian') OR class IN ('cemetery', 'grave_yard'))"))
    with open(out, 'w', encoding='utf8', newline='\n') as o:
        for B in compact(T, 40):
            got = {t['id']: collections.defaultdict(list) for t in B}; FROM = collections.defaultdict(collections.Counter); P = [box(t['id'], F[t['id']]['lat'], F[t['id']]['lon'], F[t['id']]['r'] + EDGE) for t in B]
            for kd, (cols, wh) in ASK.items():
                for row in O.near(kd, P, cols, wh):
                    if kd in ('place', 'segment'): FROM[row[0]][kd + ' ' + str(row[-1])] += 1; row = row[:-1]
                    got[row[0]][kd].append(row[1:])
            for t in B:
                try: s = town(t, F[t['id']], got.pop(t['id']), whose and whose(t['id']))
                except Exception as x: s = dict(id=t['id'], error='%s: %s' % (type(x).__name__, x)); print(t['id'], t['name'], s['error'], flush=True)
                s = {**(s or dict(id=t['id'], n=0)), 'from': FROM[t['id']]}; o.write(json.dumps(s, ensure_ascii=False) + '\n'); n += 1
            o.flush(); print(n, 'of', len(T), '%.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]; ALL = towns(SPANISH)
    if a[0] == 'ids': run([t for t in ALL if t['id'] in set(a[1:])], ROOT / 'rows/part-ids.jsonl')
    else: k, n = int(a[0]), int(a[1]); only = set((ROOT / 'frames/changed.txt').read_text().split()) if a[2:] == ['changed'] else None; T = [t for t in ALL if t['id'] in only] if only is not None else [t for t in ALL if not a[2:] or t['cc'] in a[2:]]; S = compact(T, 40); run([t for s in S[k * len(S) // n:(k + 1) * len(S) // n] for t in s], ROOT / f'rows/part-{k:03d}.jsonl')
