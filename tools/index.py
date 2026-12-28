"""Which town each house belongs to, and the list of each country.    python tools/index.py
A house that stands in the circles of several towns can be lit in one of them only: the one whose middle is nearest, measured in radii. In the files of the others its `homes` is 0.
Two rows of the list that are the same town become one: `same` in the list says which file to open.
Writes pack/<cc>.json: {release, at, t: [[id, name, region, lat, lon, houses that can be lit, houses in the file, radius, people, other names if it has them: 'a|b']], same: {id: [the id to open, its name, its region]}, look: [ids with few houses whose point may be wrong: not to be offered], left: {id: why}}, most people first."""
import collections, gzip, json, math, os, sys, time, zlib
import numpy as np
from data import *


def nums(b, k):
    a = np.frombuffer(b, np.uint8); end = np.nonzero(a < 128)[0][:k]; a = a[:end[-1] + 1] if len(end) else a[:0]; s = np.concatenate([[0], end[:-1] + 1]).astype(np.int64)
    return np.add.reduceat((a & 127).astype(np.int64) << (7 * (np.arange(len(a)) - np.repeat(s, end - s + 1))), s)


def open_(p):
    b = bytearray(gzip.decompress(p.read_bytes())); assert b[:2] == b'T3', p; hl = int.from_bytes(b[2:6], 'little'); return b, json.loads(b[6:6 + hl]), 6 + hl


def middles(b, h, at):
    """the middle of the box of each house, metres"""
    n = h['n']; a = np.frombuffer(bytes(b[at:]), np.uint8); k = int((a < 128).sum()); v = nums(bytes(b[at:]), k); p = 7 * n; owner = []; size = []
    v_ = v.tolist()
    for i in range(n):
        q = v_[p]; p += 1
        for _ in range(q):
            m = v_[p]; p += 1; size += v_[p:p + m]; owner += [i] * m; p += m
    size = np.array(size); N = int(size.sum()); z = lambda c: np.cumsum(np.where(c % 2, -(c + 1) // 2, c // 2)) / 5.; x, y = z(v[p:p + N]), z(v[p + N:p + 2 * N]); o = np.repeat(np.array(owner), size); s = np.nonzero(np.r_[True, np.diff(o) > 0])[0]
    return tuple((np.minimum.reduceat(c, s) + np.maximum.reduceat(c, s)) / 2 for c in (x, y))


def main():
    T = {t['id']: t for t in towns(SPANISH)}; F = {}; notes = {}; at_ = {}
    for c in SPANISH:
        p = ROOT / 'frames' / (c + '.tsv')
        if p.exists():
            for r in csv.DictReader(open(p, encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE): notes[r['id']] = r['note'] or ''; at_[r['id']] = float(r['lat']), float(r['lon']), int(r['radius'])
        p = ROOT / 'rows' / (c + '.jsonl')
        if p.exists():
            for r in map(json.loads, p.read_text('utf8').splitlines()): F[r['id']] = r
    p = ROOT / 'lists/not-towns.tsv'; nott = {l.split('\t')[0]: l.split('\t')[2] for l in p.read_text('utf8').splitlines()[1:]} if p.exists() else {}   # prisons and companies that the census counts as places
    P = {}; old = []
    for id, r in F.items():
        f = ROOT / 'pack' / id[:2] / (id + '.bin')
        if id in nott: notes[id] = nott[id]
        if id in nott or notes.get(id, '').startswith('left out'): f.unlink(missing_ok=True); continue
        if r.get('n') and f.exists():
            b, h, at = open_(f); a = at_.get(id)
            if a and (abs(h['lat'] - a[0]) > 2e-5 or abs(h['lon'] - a[1]) > 2e-5 or h['r'] - a[2] > 1 or a[2] - h['r'] > 1 and h['n'] < 9000): old   # a file with too many houses has a smaller radius.append(id)
            P[id] = [f, h['lat'], h['lon'], h['r'], h['n'], T[id]['pop'], bytes(b[at + 2 * h['n']:at + 3 * h['n']])]
    print(len(old), 'files made with another middle than the one in frames/', old[:20])
    G = collections.defaultdict(list)
    for id, v in P.items(): G[int(v[1] / .06), int(v[2] / .06)].append(id)

    def beside(id):
        f, la, lo, r, *_ = P[id]; k = kx(la); o = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for u in G[int(la / .06) + i, int(lo / .06) + j]:
                    if u != id:
                        x, y = (P[u][2] - lo) * k, (P[u][1] - la) * KY; d = math.hypot(x, y)
                        if d < r + P[u][3]: o.append((u, x, y, P[u][3], d))
        return o
    p = ROOT / 'lists/same.tsv'; told = {r['id']: r['the same town as'] for r in csv.DictReader(open(p, encoding='utf8'), delimiter='\t', quoting=csv.QUOTE_NONE)} if p.exists() else {}   # a second point of a town, in the wrong place
    NEAR = ROOT / 'lists/near.tsv'; before = {l.split('\t')[0]: l.split('\t')[1] for l in NEAR.read_text('utf8').splitlines()[1:]} if NEAR.exists() else {}   # found here in an earlier run: their files are gone, so they would not be found again
    told = {**{a: b for a, b in before.items() if a not in P}, **told}
    same = {a: b for a, b in told.items() if b in P}; key = lambda u: (-P[u][5], -P[u][4], int(u[3:]))   # the one with most people stays
    for id in sorted(P, key=key):
        if id in same: continue
        for u, x, y, r, d in beside(id):
            if u not in same and key(u) > key(id) and (d < 250 or d < .22 * max(r, P[id][3]) and min(r, P[id][3]) > .75 * max(r, P[id][3])): same[u] = id
    can = {}; changed = 0; t0 = time.time()
    for id, (f, la, lo, r, n, pop, was) in P.items():
        if id in same: continue
        near = [v for v in beside(id) if v[0] not in same]
        if near or 0 in was:
            b, h, at = open_(f); x, y = middles(b, h, at); mine = np.hypot(x, y) / r; ok = np.ones(n, bool)
            for u, a, c, q, _ in near:
                d = np.hypot(x - a, y - c); ok &= ~((d < q - 1) & ((d / q < mine) | (d / q == mine) & (u < id)))
            now = ok.astype(np.uint8).tobytes()
            if now != was:
                b[at + 2 * n:at + 3 * n] = now; c = zlib.compressobj(9, zlib.DEFLATED, 31, 9); f.write_bytes(c.compress(bytes(b)) + c.flush()); changed += 1
            can[id] = int(ok.sum())
        else: can[id] = n
    for u in list(same):
        while same[u] in same: same[u] = same[same[u]]
        if u in P: P[u][0].unlink()
    p = ROOT / 'lists/same.tsv'; hand = {l.split('\t')[0] for l in p.read_text('utf8').splitlines()} if p.exists() else set(); NEAR.write_text('id\tthe same town as\tname\n' + ''.join('%s\t%s\t%s\n' % (u, same[u], T[u]['name']) for u in sorted(same) if u not in hand), encoding='utf8', newline='\n')
    p = ROOT / 'lists/doubt.tsv'; doubt = {l.split('\t')[0] for l in p.read_text('utf8').splitlines()[1:]} if p.exists() else set()   # few houses and no place of this name around in Overture: perhaps a wrong point
    # a town that has nearly no house of its own is told apart, but its file stays
    for c in SPANISH:
        L = [i for i in T if i[:2] == c and (i in F or i in notes)]
        if not L: continue
        t = [[i, T[i]['name'], T[i]['region'], round(P[i][1], 5), round(P[i][2], 5), can[i], P[i][4], P[i][3], T[i]['pop'], *([T[i]['other']] if T[i]['other'] else [])] for i in L if i in can and can[i] > 0]; t.sort(key=lambda a: (-a[8], -a[5], a[0]))
        left = {i: F.get(i, {}).get('error') or notes.get(i) or 'no houses' for i in L if i not in can and i not in same}; left.update({i: 'every house belongs to a nearer town' for i in can if i[:2] == c and not can[i]})
        left = {i: n for i, n in left.items() if i not in same}
        (ROOT / 'pack' / (c + '.json')).write_text(json.dumps(dict(release='Overture Maps 2026-12-16.0', licence='ODbL 1.0', credit=CREDIT, t=t, same={i: [same[i], T[i]['name'], T[i]['region']] for i in L if i in same}, look=[a[0] for a in t if a[5] < 200 and a[0] in doubt], left=left), ensure_ascii=False, separators=(',', ':')), encoding='utf8', newline='\n')
        print(c, len(t), 'towns', sum(a[5] for a in t), 'houses', len([i for i in L if i in same]), 'the same as another', len(left), 'left out', '%.1f MB' % (sum(P[i][0].stat().st_size for i in L if i in can) / 1e6), 'own under 60:', sum(a[5] < 60 for a in t))
    print('files with houses of a neighbour changed', changed, '%.0f s' % (time.time() - t0))


if __name__ == '__main__': main()
