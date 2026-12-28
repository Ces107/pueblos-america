"""A sheet of towns to look at.    python tools/see.py out.jpg id id ...      id@x,y,half = a piece, metres"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from data import *
from index import open_, nums


def rings(b, h, at):
    n = h['n']; v = nums(bytes(b[at:]), int((np.frombuffer(bytes(b[at:]), np.uint8) < 128).sum())).tolist(); can = v[2 * n:3 * n]; p = 7 * n; S = []
    for i in range(n):
        P = []
        for _ in range(v[p]): m = v[p + 1]; P.append(v[p + 2:p + 2 + m]); p += m + 1
        p += 1; S.append(P)
    N = sum(c for P in S for L in P for c in L); z = lambda c: np.cumsum(np.where(c % 2, -(c + 1) // 2, c // 2)) / 5.; x, y = z(np.array(v[p:p + N])), z(np.array(v[p + N:p + 2 * N])); assert p + 2 * N == len(v); k = 0; out = []
    for P in S:
        o = []
        for L in P:
            for j, c in enumerate(L): o.append((j, np.stack([x[k:k + c], y[k:k + c]], 1))); k += c
        out.append(o)
    return out, can


def draw(a, W=int(os.environ.get("W", 560))):
    id, _, at_ = a.partition('@'); b, h, at = open_(pathlib.Path(os.environ.get('PACK', ROOT / 'pack')) / id[:2] / (id + '.bin')); S, can = rings(b, h, at); cx, cy, r = map(float, at_.split(',')) if at_ else (0, 0, h['r'] * 1.02); K = 2; w = W * K; q = w / 2 / r
    im = Image.new('RGB', (w, w), '#0b0d0f'); d = ImageDraw.Draw(im); T = lambda c: [(w / 2 + (x - cx) * q, w / 2 - (y - cy) * q) for x, y in c]; f = ImageFont.truetype('arial.ttf', 13 * K); g = ImageFont.truetype('arial.ttf', 9 * K)
    for nm, c in h['water']: d.polygon(T(np.reshape(c, (-1, 2))), fill='#1d4a70')
    for nm, wd, c in h['streets']: d.line(T(np.reshape(c, (-1, 2))), fill='#30363c' if nm else '#23272b', width=max(1, round(wd * q * .8)))
    for i, o in enumerate(S):
        for j, c in o: d.polygon(T(c), fill='#0b0d0f' if j else ('#ffc67d' if i % 6 == 0 else '#8a6a42') if can[i] else '#5b4a78')
    for i, m in h['mon'].items(): x, y = T([S[int(i)][0][1].mean(0)])[0]; d.polygon(T(S[int(i)][0][1]), fill='#e33'); d.text((x, y), m[3] + ' ' + m[0], font=g, fill='#fff')
    for kd, nm, x, y in h['marks']: x, y = T([(x, y)])[0]; d.ellipse([x - 5, y - 5, x + 5, y + 5], fill='#3d6'); d.text((x + 7, y), kd + ' ' + nm, font=g, fill='#9f9')
    d.text((8, 4), '%s %s  n %d  can %d  r %d  %d/%d names' % (id, h['name'], h['n'], sum(can), h['r'], len({s[0] for s in h['streets'] if s[0]}), len(h['streets'])), font=f, fill='#fff', stroke_width=3, stroke_fill='#000'); return im.resize((W, W), Image.LANCZOS)


if __name__ == '__main__':
    I = [draw(a) for a in sys.argv[2:]]; n = min(int(os.environ.get("COLS", 3)), len(I)); W = I[0].width; o = Image.new('RGB', (n * (W + 6), -(-len(I) // n) * (W + 6)), '#555')
    for i, im in enumerate(I): o.paste(im, (i % n * (W + 6), i // n * (W + 6)))
    o.save(sys.argv[1], quality=86)
