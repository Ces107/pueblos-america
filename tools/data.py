"""Reading Overture Maps (one fixed release, lists/overture.json) for many towns at once."""
import csv, json, math, pathlib, re, unicodedata
import duckdb

ROOT = pathlib.Path(__file__).resolve().parent.parent
KY = 110574.
SPANISH = 'mx gt sv co ar ec pe hn ni cr pa ve bo py uy cl cu do pr'.split()
CREDIT = '© OpenStreetMap contributors, Microsoft, Google Open Buildings, Esri Community Maps contributors, TomTom · Overture Maps Foundation · ODbL'
kx = lambda lat: 111320 * math.cos(math.radians(lat))


def towns(countries):
    T = []
    for c in countries:
        for r in csv.DictReader(open(ROOT / 'lists' / (c + '.tsv'), encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE):
            T.append(dict(id=r['id'], cc=c, name=r['name'], region=r['region'], lat=float(r['lat']), lon=float(r['lon']), pop=int(r['people']), other=r['other names']))
    p = ROOT / 'lists/same.tsv'; by = {t['id']: t for t in T}   # two rows of the list that are one town: the one that stays gets the people of the other
    if p.exists():
        for r in csv.DictReader(open(p, encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE):
            a, b = by.get(r['id']), by.get(r['the same town as'])
            if a and b: b['pop'] = max(a['pop'], b['pop'])
    return T


def compact(T, size):
    """groups of at most `size` towns that lie close together"""
    if not T: return []
    a = max(t['lat'] for t in T) - min(t['lat'] for t in T); b = max(t['lon'] for t in T) - min(t['lon'] for t in T); k = 'lat' if a > b else 'lon'
    if len(T) <= size and max(a, b) < 4 or len(T) == 1: return [T]
    T = sorted(T, key=lambda t: (t[k], t['id'])); m = (len(T) // size + 1) // 2 * size if len(T) > 2 * size else (len(T) + 1) // 2
    return compact(T[:m], size) + compact(T[m:], size)


class Overture:
    def __init__(self):
        j = json.load(open(ROOT / 'lists/overture.json')); self.files = j['files']; self.release = j['release']
        self.c = duckdb.connect(); self.c.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET http_retries=8; SET http_timeout=120; SET preserve_insertion_order=false")

    def near(self, kind, boxes, cols, where='true'):
        """boxes: [(id, west, south, east, north)] -> rows (id, *cols) of everything whose box touches one of them"""
        w, s, e, n = min(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes), max(b[4] for b in boxes)
        F = [f[1] for f in self.files if f[0] == kind and f[2] < e and f[4] > w and f[3] < n and f[5] > s and any(f[2] < b[3] and f[4] > b[1] and f[3] < b[4] and f[5] > b[2] for b in boxes)]
        if not F: return []
        self.c.execute('CREATE OR REPLACE TEMP TABLE t (tid VARCHAR, x0 DOUBLE, y0 DOUBLE, x1 DOUBLE, y1 DOUBLE)'); self.c.executemany('INSERT INTO t VALUES (?, ?, ?, ?, ?)', [list(b) for b in boxes])
        for k in range(4):
            try:
                return self.c.execute(f"WITH b AS MATERIALIZED (SELECT * FROM read_parquet({F}) WHERE bbox.xmin < {e} AND bbox.xmax > {w} AND bbox.ymin < {n} AND bbox.ymax > {s} AND {where}) "
                                      f"SELECT t.tid, {cols} FROM b JOIN t ON b.bbox.xmin < t.x1 AND b.bbox.xmax > t.x0 AND b.bbox.ymin < t.y1 AND b.bbox.ymax > t.y0").fetchall()
            except duckdb.Error as x:
                print('again:', str(x)[:200], flush=True)
                if k == 3: raise


def box(id, lat, lon, r):
    return id, lon - r / kx(lat), lat - r / KY, lon + r / kx(lat), lat + r / KY


def flat(s):
    return re.sub('[^a-z0-9]+', ' ', unicodedata.normalize('NFD', s.lower()).encode('ascii', 'ignore').decode()).strip()
