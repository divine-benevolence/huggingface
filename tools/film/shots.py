"""Blender shots for the film of Hugging Face. Run: see bl.py."""
from bl import *
KR, KD, TP = "#C98A3C", "#9A6526", "#F6E7C2"
def parcel(loc, s, label=True, rot=0., col=KR):
    a, b, h = s; g = bpy.data.objects.new("g", None); bpy.context.collection.objects.link(g); m = mat(col, .75); t = mat(TP, .35)
    for o in [box((0, 0, h / 2), s, m, bevel=.02), box((0, 0, h / 2), (a * .16, b * 1.004, h * 1.006), t, bevel=.0), box((a * .29, -b / 2 - .002, h * .55), (a * .3, .006, h * .4), mat("#FFFDF4", .6), bevel=0)] + ([box((a * .29, -b / 2 - .007, h * (.62 - i * .07)), (a * .22 * (1 - .25 * (i % 2)), .004, h * .02), mat("#2A2119", .7), bevel=0) for i in range(4)] if label else []): o.parent = g
    g.location = loc; g.rotation_euler = (0, 0, rot); return g
def shelf():
    new(bg="#2B2118", strength=.55); R = random.Random(3); st = mat("#3D4A57", .4, .7); up_ = mat("#E8902A", .45, .3)
    box((0, 0, -.05), (60, 60, .1), mat("#6E675C", .35), bevel=0)
    for side in (-1, 1):
        for k in range(9):
            y = k * 2.3
            for z in (.1, 1.35, 2.6, 3.85): box((side * 2.6, y, z), (1.5, 2.24, .07), st, bevel=.01)
            for dx in (-.72, .72): box((side * 2.6 + dx, y - 1.13, 2.4), (.09, .09, 4.9), up_, bevel=.01)
            for z in (.135, 1.385, 2.635):
                y0 = y - 1.
                while y0 < y + .75: w, h, d = R.choice((.42, .55, .7)), R.choice((.4, .6, .9)), R.choice((.8, 1.1)); parcel((side * (2.6 - .05), y0 + w / 2, z), (w, d, h), True, pi / 2 * side, R.choice((KR, "#B97B31", "#D49A4C", "#C08238"))); y0 += w + R.uniform(.03, .14)
    for k in range(5): area((0, 1 + k * 4., 6.4), (0, 1 + k * 4, 0), 1.6, 330, "#FFE9C4")
    hero = parcel((-1.72, 6.9, 1.42), (.5, .5, .42), True, pi / 2, "#F2B52E"); c = Cam(32, 2.5)
    def up(t): e = ease(t); c.at((.7 - .5 * e, -3.6 + 7.4 * e, 1.9 - .1 * e), (-.2 - .75 * e, 4 + 4.2 * e, 1.7), (-1.7, 6.9, 1.6))
    return up
def openbox():
    new(bg="#241A10", strength=.45); m, inn, t = mat(KR, .75), mat("#E2B878", .8), mat(TP, .4); box((0, 0, -.05), (20, 20, .1), mat("#4A3B2B", .5), bevel=0); w, h, th = 2., 1.25, .04
    for x, y, a, b in ((-w / 2, 0, th, w), (w / 2, 0, th, w), (0, -w / 2, w, th), (0, w / 2, w, th)): box((x, y, h / 2), (a, b, h), m, bevel=.005)
    F = []
    for x, y, ax, sg in ((-w / 2, 0, 1, -1), (w / 2, 0, 1, 1), (0, -w / 2, 0, 1), (0, w / 2, 0, -1)):
        e = bpy.data.objects.new("h", None); bpy.context.collection.objects.link(e); e.location = (x, y, h); s = (w / 2, w, th) if ax else (w, w / 2, th); o = box((-math.copysign(w / 4, x) if ax else 0, 0 if ax else -math.copysign(w / 4, y), 0), s, m, bevel=.005); o.parent = e; F.append((e, ax, sg))
    glow = ball((0, 0, .35), .3, mat("#FFC247", emit=26.)); cols = ("#1F5FA8", "#F2B52E", "#0E7268", "#B23A1E", "#7A4699", "#5A6E0B"); names = ("config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja", "generation_config.json", "README.md"); S = []
    for i, (col, n) in enumerate(zip(cols, names)):
        g = bpy.data.objects.new("s", None); bpy.context.collection.objects.link(g); tk = .5 if i == 1 else .05
        for o in (box((0, 0, 0), (1.5, tk if i != 1 else .3, .95), mat("#FFFDF7", .55), bevel=.02), box((0, -(.3 if i == 1 else tk) / 2 - .004, .38), (1.5, .01, .16), mat(col, .5), bevel=0), text((0, -(.3 if i == 1 else tk) / 2 - .012, .0), n, .15, mat("#211A10", .6), ext=.002)): o.parent = g
        S.append((g, i))
    area((-4, -4, 5), (0, 0, 1), 3, 420, "#FFF0D8"); area((4, -2, 3), (0, 0, 1), 2, 160, "#FFC27A"); c = Cam(33, 5)
    def up(t):
        o = ease(t / .3) * rad(205)
        for e, ax, sg in F: e.rotation_euler = (0, sg * o, 0) if ax else (sg * o, 0, 0)
        for g, i in S: s = ease((t - .2 - i * .07) / .42); a = (i - 2.5) * .5; g.location = (a * 2.75 * s, .25 - .5 * s + (.6 - abs(a) * .5) * -s, .6 + (1.55 + (i % 2) * 1.02) * s); g.rotation_euler = (rad(-6) * s, 0, -a * .14 * s); g.hide_render = s <= 0; k = .55 + .45 * s; g.scale = (k, k, k)
        c.at((.9 - 1.2 * t, -8.4 + .3 * t, 3.3), (0, 0, 1.75 + .25 * t))
    return up
def belt():
    new(bg="#1E2024", strength=.5); R = random.Random(5); box((0, 0, -1.05), (60, 60, .1), mat("#50504E", .4), bevel=0); box((0, 0, -.05), (40, 1.5, .1), mat("#17181A", .55), bevel=.02); [box((0, s * .84, -.06), (40, .12, .22), mat("#F2B52E", .4, .2), bevel=.02) for s in (-1, 1)]; [cyl((x * .5, 0, -.18), .09, 1.6, mat("#8C929A", .25, 1.), (pi / 2, 0, 0)) for x in range(-24, 25)]
    for x in range(-5, 6): [box((x * 2, s * .8, -.6), (.1, .1, .9), mat("#3D4A57", .4, .7), bevel=.01) for s in (-1, 1)]
    P = [(parcel((0, 0, 0), (R.uniform(.7, 1.1), R.uniform(.7, 1.), R.uniform(.45, .95)), True, R.uniform(-.14, .14), "#F2B52E" if i == 5 else R.choice((KR, "#B97B31", "#D49A4C"))), i) for i in range(11)]; box((1.3, 0, 1.75), (.5, 2.2, .4), mat("#2F343B", .35, .7)); [box((1.3 + s * 0, s * 1.02, .75), (.3, .12, 1.7), mat("#2F343B", .35, .7)) for s in (-1, 1)]; beam = [box((1.3, 0, z), (.012, 1.5, .012), mat("#FF4A36", emit=14.), bevel=0) for z in (.25, .5, .75, 1., 1.25)]
    area((-3, -4, 5), (0, 0, 0), 2.5, 420, "#FFF0D8"); area((3, 4, 3), (0, 0, 0), 2, 200, "#9FC4FF"); c = Cam(40, 2.8)
    def up(t):
        for g, i in P: g.location = ((i - 6.2) * 1.6 + t * 3.2, 0, 0)
        c.at((-2.4 + 1.8 * t, -4.6, 1.7 - .2 * t), (.5, 0, .45), (.3, -.3, .4))
    return up
def scale():
    new(bg="#1F1B24", strength=.5); box((0, 0, -.05), (20, 20, .1), mat("#3F3A46", .45), bevel=0); st = mat("#C9CDD3", .22, 1.); box((0, 0, .22), (3., 2.1, .4), mat("#2E3238", .35, .5), bevel=.08); box((0, 0, .52), (2.6, 1.8, .07), st, bevel=.03); d = cyl((0, -1.1, .24), .33, .06, mat("#FFFDF4", .4), (pi / 2, 0, 0)); ring((0, -1.13, .24), .33, .025, st, (pi / 2, 0, 0))
    for i in range(11): a = rad(210 - i * 24); box((.26 * math.cos(a), -1.14, .24 + .26 * math.sin(a)), (.035, .01, .012), mat("#211A10", .6), (0, -a, 0), 0)
    e = bpy.data.objects.new("n", None); bpy.context.collection.objects.link(e); e.location = (0, -1.145, .24); n = box((.1, 0, 0), (.24, .012, .018), mat("#B23A1E", .4), bevel=0); n.parent = e; N = 6; R = random.Random(2); C = []
    for x in range(N):
        for y in range(N):
            for z in range(N): C.append((box((0, 0, 0), (.235, .235, .235), mat(R.choice(("#F2B52E", "#D8941A", "#FFD36B", "#E3A426")), .4, .1), bevel=.02), x, y, z, R.random()))
    area((-4, -4, 5), (0, 0, 1), 3, 450, "#FFF0D8"); area((4, 0, 3), (0, 0, 1), 2, 180, "#9FC4FF"); c = Cam(48, 4)
    def up(t):
        k = 6 - 3.4 * ease((t - .12) / .7); full = k / 6
        for o, x, y, z, r in C:
            inside = max(abs(x - 2.5), abs(y - 2.5)) <= k / 2 and z < k; s = 0 if inside else ease((t - .12 - .5 * (1 - (max(abs(x - 2.5), abs(y - 2.5), z - 2.5 + .0)) / 3.) - r * .08) / .25)
            o.location = ((x - 2.5) * .24 + (x - 2.5) * 1.2 * s, (y - 2.5) * .24 + (y - 2.5) * 1.0 * s, .68 + z * .24 + 1.6 * s * (.4 + r)); o.rotation_euler = (s * 3 * r, s * 2, s * 4 * (r - .5)); q = 1 - s; o.scale = (q, q, q); o.hide_render = q < .03
        e.rotation_euler = (0, -rad(210 - 215 * full ** 2 * .9) , 0); c.at((-1.6 + 1.8 * t, -6., 2.7 - .5 * t), (0, 0, .95))
    return up
def eight():
    new(bg="#14201D", strength=.5); box((0, .3, -.05), (30, 30, .1), mat("#24423B", .5), bevel=0); G, X = mat("#38C08A", .25, emit=.5, coat=1.), mat("#C8553D", .35, coat=1.); W_ = mat("#EFE6D2", .3, coat=1.); st = mat("#C9CDD3", .25, 1.); ok = (0, 2, 5); P = []
    for i in range(8): x = (i - 3.5) * .95; cyl((x, 0, 1.4), .035, 2.8, st); cyl((x, 0, .04), .3, .08, mat("#1A2B27", .4), bevel=.02); P.append((ball((x, 0, 1.4), .3, W_), ball((x, 0, 1.4), .301, G if i in ok else X), i, x))
    line = box((0, 0, 1.4), (8.4, .02, .02), mat("#F2B52E", emit=3.), bevel=0); area((-4, -5, 5), (0, 0, 1), 3, 520, "#F2FFF8"); area((4, -1, 4), (0, 0, 1), 2, 190, "#FFD9A8"); c = Cam(42, 5)
    def up(t):
        r = t > .32; s = ease((t - .42) / .4)
        for a, b, i, x in P: z = 1.4 + (.95 if i in ok else -.62) * s + .06 * math.sin(t * 22 + i) * (1 - ease(t / .32)); a.location = b.location = (x, 0, z); a.hide_render = r; b.hide_render = not r
        c.at((-2.2 + 2.4 * t, -8.2 + .4 * t, 2.3), (0, 0, 1.35))
    return up
SHOTS = dict(shelf=shelf, openbox=openbox, belt=belt, scale=scale, eight=eight)
if __name__ == "__main__": main(SHOTS)
