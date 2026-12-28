"""Where the middle of each town is and how wide its file: frames/<part>.tsv. Computed once; after publication never again.
    python tools/frames.py <part> <parts> [country ...]        python tools/frames.py ids mx-123 gt-45 ...
The point of the list is kept when there are houses around it. If there are far fewer than its people need, the point of the same name in Overture is tried, then
the nearest group of houses that is not another town's. What moved and what stays doubtful is said in the last column."""
import math, sys, time, collections
import numpy as np
from data import *

LOOK = 4200.   # metres around the point of the list
FAR = 16000.   # as far as this a point of the same name is believed
RMIN, RMAX = 300., 2500.
CELL = 45.


def groups(x, y, link=2):
    """houses that nearly touch: squares of 45 m with houses, joined when two squares apart -> number of the group of each house"""
    c = np.stack([np.floor(x / CELL), np.floor(y / CELL)], 1).astype(np.int64); u, inv = np.unique(c, axis=0, return_inverse=True); inv = inv.ravel(); at = {(int(a), int(b)): i for i, (a, b) in enumerate(u)}
    lab = np.full(len(u), -1); near = [(a, b) for a in range(-link, link + 1) for b in range(-link, link + 1) if (a or b) and a * a + b * b <= link * link + 1]; n = 0
    for s in range(len(u)):
        if lab[s] >= 0: continue
        lab[s] = n; q = [s]
        while q:
            a, b = u[q.pop()]
            for dx, dy in near:
                k = at.get((int(a) + dx, int(b) + dy))
                if k is not None and lab[k] < 0: lab[k] = n; q.append(k)
        n += 1
    return lab[inv]


def widest(pop):
    """a town of 4,500 people a km2, with room to spare"""
    return min(RMAX, max(800., 1700. * math.sqrt(pop / 4500. / math.pi))) if pop else 900.


def pick(x, y, lab, px, py):
    """the group with most houses close to the point"""
    d = np.hypot(x - px, y - py)
    if not len(d) or d.min() > 1200: return None
    w = np.bincount(lab, np.exp(-(d / 180.) ** 2)); return lab == (w.argmax() if w.max() >= .5 else lab[d.argmin()])


def frame(t, x, y, same, others, again=False):
    """x, y: houses in metres from the point of the list; same: points of the same name [(x, y)]; others: points of other towns -> x, y, r, houses, note; or only (x, y): look again around that point"""
    px = py = 0.; pop = t['pop']; need = min(2500, max(40, pop / 4)) if pop else 40
    far = [v for v in same if math.hypot(*v) >= LOOK - 700]
    if len(x) < 5: return min(far, key=lambda v: math.hypot(*v)) if far and not again else (px, py, RMIN, len(x), 'left out: no houses')
    lab = groups(x, y); size = np.bincount(lab)

    def worth(p):
        m = pick(x, y, lab, *p); return 0 if m is None else int((np.hypot(x[m] - p[0], y[m] - p[1]) < 1500).sum())
    have = worth((px, py)); low = have < .25 * need or have < 25; best = have, (px, py), ''
    for a, b in same:   # the point of the same name in Overture
        d = math.hypot(a, b); h = worth((a, b)) if d < LOOK - 700 else 0
        if h >= 25 and h > best[0] * (2 if low else 3) and (low or have < .5 * need and d > 700): best = h, (a, b), 'moved to its name, %d m' % d
    far = [v for v in same if math.hypot(*v) >= LOOK - 700]
    if low and not best[2] and far and not again: return min(far, key=lambda v: math.hypot(*v))   # look there
    if low and not best[2] and not (again and have >= 25):   # a good group of houses nearby that is nearer to this town than to any other
        good = 0
        for g in np.nonzero(size >= max(25, 3 * have))[0]:
            m = lab == g; dd = float(np.hypot(x[m], y[m]).min()); cx, cy = float(np.median(x[m])), float(np.median(y[m])); v = min(size[g], need) * math.exp(-dd / 700.)
            if dd > 1500 or math.hypot(cx, cy) > 2200 or v < max(good, 8) or any(math.hypot(cx - a, cy - b) < math.hypot(cx, cy) for a, b in others): continue
            good = v; best = int(size[g]), (cx, cy), 'moved to the houses, %d m' % math.hypot(cx, cy)
    (px, py), note = best[1], best[2]
    square = again
    if not note and not again:   # the point of the same name is often in the square, the one of the list in the middle of the council: the one with more houses around it
        thick = lambda a, b: int((np.hypot(x - a, y - b) < 450).sum())
        for a, b in sorted((v for v in same if 150 < math.hypot(*v) < 2500), key=lambda v: math.hypot(*v)):
            if thick(a, b) > (.5 if pop > 20000 else 1.15) * thick(px, py): px, py = a, b; square = True; break
    m = pick(x, y, lab, px, py)
    if m is None: return px, py, RMIN, 0, 'left out: no houses at the point'
    if pop > 5000 and m.sum() < .5 * need:   # a town cut in two by a wide road or a river: every house around counts
        e = np.hypot(x - px, y - py) < widest(pop)
        if e.sum() > 1.5 * m.sum(): m = e
    X, Y = x[m], y[m]; n = len(X); most = widest(pop); room = 1.35 * most if pop else 2200.; bx, by = [(np.quantile(v, .015) + np.quantile(v, .985)) / 2 for v in (X, Y)]; r = float(np.quantile(np.hypot(X - bx, Y - by), .985)) + 60; dens = n / (math.pi * (r / 100) ** 2)
    hx, hy = px, py   # the heart: from the point to where the houses are thickest
    for s in (350., 300., 300.) if square else (.4 * most, .3 * most, 450., 400., 350., 350.):   # the point of a place in Overture is its square: hardly moved
        g = np.exp(-((X - hx) ** 2 + (Y - hy) ** 2) / s ** 2)
        if g.sum() < 1e-6: break
        a, b = float((X * g).sum() / g.sum()), float((Y * g).sum() / g.sum())
        if any(math.hypot(a - u, b - v) < math.hypot(a - px, b - py) for u, v in others): break   # towards another town: no
        hx, hy = a, b
    off = math.hypot(bx - hx, by - hy)
    if r <= room and r <= RMAX and (dens > 2.5 or r < 450) and n < 13000 and (off < .36 * r or r < 400): cx, cy = float(bx), float(by)   # the whole town fits: it is shown whole
    else:                                                                  # a part of it around the heart, moved a little towards the rest
        whole = r <= room and n < 13000; k = min(1., .25 * min(r, most) / max(1., off)) if whole else 0.; cx, cy = hx + (bx - hx) * k, hy + (by - hy) * k; r = max(most, min(r, RMAX)) if whole else most
        near = np.sort(np.hypot(X - cx, Y - cy)); near = near[near <= r]
        if len(near) > 20: r = min(r, float(np.quantile(near, .97)) + 60)
    r = max(RMIN, min(RMAX, r)); d = np.hypot(x - cx, y - cy); k = int((d <= r).sum())
    if k < 60: r = max(r, min(700., float(np.sort(d)[min(59, len(d) - 1)]) + 25)); k = int((d <= r).sum())   # farms far apart: a wider piece
    known = again or any(math.hypot(a - cx, b - cy) < max(r, 1000) for a, b in same)
    if k < 25 or k < .03 * need or not known and pop > 1000 and k < min(600, pop / 30): note = 'left out: %d houses' % k   # the people of a council are often written beside its small main town, so only where the name is not in Overture
    elif k < 120 and not known and max(int((np.hypot(x - a, y - b) < 200).sum()) for a, b in zip(x[d <= r], y[d <= r])) < 15: note = 'left out: %d houses far apart, and nobody else has this name here' % k
    elif k < .12 * need or k < 40: note = (note + '; ' if note else '') + 'few houses'
    return cx, cy, r, k, note


def run(T, out, ALL):
    O = Overture(); rows = []; t0 = time.time(); G = collections.defaultdict(list); later = []
    for t in ALL: G[int(t['lat'] / .1), int(t['lon'] / .1)].append(t)

    def batch(B, again):
        P = [box(t['id'], t['lat'], t['lon'], LOOK) for t in B]; H = collections.defaultdict(list); N = collections.defaultdict(list)
        for id, a, b, c, d in O.near('building', P, 'b.bbox.xmin, b.bbox.ymin, b.bbox.xmax, b.bbox.ymax'): H[id].append((a, b, c, d))
        for id, nm, x, y, land, kind in O.near('division', [box(t['id'], t['lat'], t['lon'], FAR) for t in B], 'names.primary, ST_X(geometry), ST_Y(geometry), b.country, b.subtype', "subtype IN ('locality', 'localadmin', 'borough', 'neighborhood') AND names.primary IS NOT NULL"): N[id].append((nm, x, y, kind)) if land == id[:2].upper() else None
        for t in B:
            k = kx(t['lat']); names = {flat(v) for v in [t['name'], *t['other'].split('|')] if v}; near = [((u['lon'] - t['lon']) * k, (u['lat'] - t['lat']) * KY, u) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2) for u in G.get((int(t['lat'] / .1) + i, int(t['lon'] / .1) + j), ()) if u['id'] != t['id']]
            same = [((x - t['lon']) * k, (y - t['lat']) * KY, kind) for nm, x, y, kind in N[t['id']] if flat(nm) in names]; same = [v[:2] for v in same if v[2] in ('locality', 'localadmin') or math.hypot(*v[:2]) < 2500]; twins = [(a, b) for a, b, u in near if flat(u['name']) in names]   # a quarter of another town may have the name of a village far away
            same = [v for v in same if math.hypot(*v) < FAR and not any(math.hypot(v[0] - a, v[1] - b) < min(1500., math.hypot(*v)) for a, b in twins)]   # the point of another town of the list with this name is not ours
            h = np.array(H[t['id']], float).reshape(-1, 4); q = (h[:, 2] - h[:, 0]) * k * (h[:, 3] - h[:, 1]) * KY >= 25; h = h[q]; x, y = ((h[:, 0] + h[:, 2]) / 2 - t['lon']) * k, ((h[:, 1] + h[:, 3]) / 2 - t['lat']) * KY
            f = frame(t, x, y, same, [(a, b) for a, b, _ in near], again)
            if len(f) == 2: later.append(dict(t, lat=t['lat'] + f[1] / KY, lon=t['lon'] + f[0] / k, was=math.hypot(*f))); continue
            cx, cy, r, n, note = f; far = math.hypot(cx, cy)
            if again: far = t['was']; note = 'moved to its name, %d m' % far + ('; ' + note if note else '') if not note.startswith('left') else note
            rows.append((t['id'], '%.6f' % (t['lat'] + cy / KY), '%.6f' % (t['lon'] + cx / k), '%d' % round(r), str(n), '%d' % far, note))
    p = ROOT / 'lists/better.tsv'; better = {r['id']: r for r in csv.DictReader(open(p, encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE)} if p.exists() else {}   # points put right after looking at the first round
    for t in T:
        if t['id'] in better: r = better[t['id']]; la, lo = float(r['lat']), float(r['lon']); later.append(dict(t, lat=la, lon=lo, was=math.hypot((la - t['lat']) * KY, (lo - t['lon']) * kx(t['lat']))))
    T = [t for t in T if t['id'] not in better]
    for B in compact(T, 60): batch(B, False); print(len(rows), 'of', len(T), '%.0f s' % (time.time() - t0), flush=True)
    L, later = later, []; print(len(L), 'to look for at their name', flush=True)
    for B in compact(L, 60): batch(B, True)
    out.parent.mkdir(exist_ok=True); out.write_text('id\tlat\tlon\tradius\tpieces\tmoved\tnote\n' + ''.join('\t'.join(r) + '\n' for r in rows), encoding='utf8', newline='\n')


if __name__ == '__main__':
    a = sys.argv[1:]; ALL = towns(SPANISH)
    if a[0] == 'ids': run([t for t in ALL if t['id'] in set(a[1:])], ROOT / 'frames/part-ids.tsv', ALL)
    else: k, n = int(a[0]), int(a[1]); T = [t for t in ALL if not a[2:] or t['cc'] in a[2:]]; S = compact(T, 60); run([t for s in S[k * len(S) // n:(k + 1) * len(S) // n] for t in s], ROOT / f'frames/part-{k:03d}.tsv', ALL)
