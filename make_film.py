import sys, math, os, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage

SCRIPT, SRC, OUT = sys.argv[1:4]
DRY = '--check' in sys.argv
W, H, FPS, SR = 1280, 720, 30, 48000
rng = np.random.default_rng(7)

# ---------- read film.txt ----------
def parse(path):
    scenes = []
    for num, line in enumerate(open(path, encoding='utf-8'), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            head, *cards = [x.strip() for x in line.split('|')]
            cmd, *a = head.split()
            if cmd == 'SCENE':
                scenes.append((a[0], [])); continue
            it = {'cmd': cmd, 'line': num, 'opt': {}}
            if cmd in ('CLIP', 'JETPASS'):
                it.update(name=a[0], s=float(a[1]), e=float(a[2])); rest = a[3:]
                if cmd == 'CLIP':
                    it['kind'], rest = rest[0], rest[1:]
                    assert it['kind'] in ('talk', 'action', 'jet', 'quiet', 'mute'), 'unknown type'
            elif cmd == 'MUSIC':
                it['name'] = a[0]; rest = a[1:]
            elif cmd in ('CARD', 'LOGO'):
                it['dur'] = float(a[0]); rest = a[1:]
                it['lines'] = [tuple(x.strip() for x in c.split(':', 1)) for c in cards]
            else:
                raise ValueError('unknown command ' + cmd)
            for o in rest:
                k, _, v = o.partition('=')
                it['opt'][k] = v or True
            scenes[-1][1].append(it)
        except Exception as ex:
            sys.exit(f'{path} line {num}: {ex}: {line}')
    return scenes

scenes = parse(SCRIPT)
if DRY:
    print(len(scenes), 'scenes,', sum(len(i) for _, i in scenes), 'lines OK'); sys.exit()

def p(name):
    path = os.path.join(SRC, name)
    if not os.path.exists(path):
        sys.exit(f'Missing file in release: {name}')
    return path

def run(cmd):
    return subprocess.run(cmd, capture_output=True, check=True).stdout

# ---------- picture ----------
yy, xx = np.mgrid[0:H, 0:W]
VIG = (1 - 0.28*np.clip((((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2) - 0.35, 0, 1)).astype(np.float32)[..., None]
LUMA = np.array([.2126, .7152, .0722], np.float32)

def grade(f, expo=1.0):
    c = f.astype(np.float32)/255*expo
    l = (c @ LUMA)[..., None]
    r, b = c[..., 0:1], c[..., 2:3]
    fire = np.clip((r-b-0.12)*3.5, 0, 1)*np.clip((r-0.35)*3, 0, 1)
    c = l + (c-l)*(0.68 + 0.47*fire)
    sh, mid = (1-l)**2, 4*l*(1-l)
    c = c + (1-fire)*(sh*np.array([-.018, .014, .028], np.float32) + mid*np.array([-.025, .008, .02], np.float32))
    c = c + fire*np.array([.035, .008, -.02], np.float32)
    c = np.clip(c, 0, 1); c = c*0.7 + c*c*(3-2*c)*0.3
    return (np.clip(c*VIG, 0, 1)*255).astype(np.uint8)

def crop(f, x, y, w):
    h = w*H/W
    x = min(max(x, 0), W-w); y = min(max(y, 0), H-h)
    return np.asarray(Image.fromarray(f).resize((W, H), Image.LANCZOS, box=(x, y, x+w, y+h)))

def frames(name, s, e, speed=1.0):
    n = round((e-s)/speed*FPS)
    vf = f'fps={FPS},scale={W}:{H}' if speed == 1 else f'setpts=(PTS-STARTPTS)/{speed},minterpolate=fps={FPS}:mi_mode=blend,scale={W}:{H}'
    raw = run(['ffmpeg', '-v', 'error', '-ss', str(s), '-i', p(name+'.mp4'), '-vf', vf, '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    if len(a) < n:
        a = np.concatenate([a, np.repeat(a[-1:], n-len(a), 0)])
    return a

def audio(name, s=0, d=None, speed=1.0):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(s)] + (['-t', str(d*speed)] if d else []) + ['-i', p(name), '-vn']
    if speed != 1:
        cmd += ['-af', f'atempo={speed}']
    a = np.frombuffer(run(cmd + ['-ac', '2', '-ar', str(SR), '-f', 'f32le', '-']), np.float32).reshape(-1, 2).copy()
    if d:
        n = round(d*SR); a = np.pad(a, ((0, max(0, n-len(a))), (0, 0)))[:n]
    return a

def track_flag():
    # follows the shoulder flag in Enemy-pilot so it can be blurred
    cap = cv2.VideoCapture(p('Enemy-pilot.mp4')); fr = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (W, H)))
    first = fr[7][532:608, 890:955]
    pos, tmpl, out = (890, 532), first, []
    for f in fr:
        best = None
        for src in (tmpl, first):
            for sc in (0.9, 1.0, 1.1):
                T = cv2.resize(src, None, fx=sc, fy=sc)
                x0, y0 = max(0, pos[0]-90), max(0, pos[1]-90)
                r = cv2.matchTemplate(f[y0:pos[1]+180, x0:pos[0]+180], T, cv2.TM_CCOEFF_NORMED)
                _, v, _, l = cv2.minMaxLoc(r)
                if best is None or v > best[0]:
                    best = (v, (l[0]+x0, l[1]+y0), T.shape)
        v, q, sh = best
        if v > 0.5:
            pos = q
        if v > 0.75:
            tmpl = f[q[1]:q[1]+sh[0], q[0]:q[0]+sh[1]]
        out.append((pos[0]+sh[1]//2, pos[1]+sh[0]//2))
    return out, fps

def blur_at(f, x, y):
    x0, y0 = min(max(x-60, 0), W-120), min(max(y-66, 0), H-132)
    im = Image.fromarray(f[y0:y0+132, x0:x0+120])
    soft = im.filter(ImageFilter.GaussianBlur(13))
    m = Image.new('L', im.size, 0); ImageDraw.Draw(m).ellipse((14, 12, 106, 120), fill=255)
    im.paste(soft, (0, 0), m.filter(ImageFilter.GaussianBlur(5)))
    f = f.copy(); f[y0:y0+132, x0:x0+120] = np.asarray(im)
    return f

def clip(it):
    o = it['opt']; speed = float(o.get('speed', 1)); shake = float(o.get('shake', 0))
    bright = float(o.get('bright', 1)); fadein = int(o.get('fadein', 0))
    z = [float(v) for v in o['zoom'].split(',')] if 'zoom' in o else None
    if z and len(z) == 2:
        z += [0.5, 0.5]
    src = frames(it['name'], it['s'], it['e'], speed); n = len(src)
    flag = track_flag() if 'blurflag' in o else None
    def gen():
        for i, f in enumerate(src):
            if flag:
                k = min(len(flag[0])-1, int((it['s'] + i/FPS*speed)*flag[1]))
                f = blur_at(f, *flag[0][k])
            if z:
                w = W/(z[0] + (z[1]-z[0])*i/max(1, n-1))
                f = crop(f, z[2]*W-w/2, z[3]*H-w*H/W/2, w)
            if shake:
                amp = shake*(1-i/n); w = W/1.04
                f = crop(f, (W-w)/2 + rng.normal(0, amp), (H-w*H/W)/2 + rng.normal(0, amp), w)
            g = grade(f, bright)
            yield (g*(i/fadein)).astype(np.uint8) if i < fadein else g
    return gen(), audio(it['name']+'.mp4', it['s'], n/FPS, speed), n

def jetpass(it):
    src = frames(it['name'], it['s'], it['e']); n = len(src)
    def gen():
        for i, f in enumerate(src):
            k = i/(n-1); w = 520 - 200*math.sin(k*math.pi/2)
            cx = 640 - 560*k + rng.normal(0, 7); cy = 285 + rng.normal(0, 7); h = w*H/W
            x0 = min(max(cx-w/2, 0), W-w)
            yield grade(np.asarray(Image.fromarray(f).resize((W, H), Image.LANCZOS, box=(x0, cy-h/2, x0+w, cy+h/2))), 0.95)
    return gen(), audio(it['name']+'.mp4', it['s'], n/FPS), n

# ---------- titles and logo ----------
STYLE = {'huge': (88, 800, (235, 240, 242), 26, .12), 'big': (52, 700, (235, 240, 242), 14, .1),
         'name': (38, 700, (235, 240, 242), 4, .1), 'small': (30, 500, (235, 240, 242), 16, .02),
         'gold': (32, 600, (236, 190, 70), 22, .08)}

def font(size, weight):
    f = ImageFont.truetype('font.ttf', size); f.set_variation_by_axes([weight]); return f

def text_layer(lines):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    total = sum(STYLE[s][0] + STYLE[s][3] for s, _ in lines)
    k = min(1.0, 660/total)
    y = (H - total*k)/2
    for style, txt in lines:
        size, weight, col, gap, track = STYLE[style]
        f = font(max(12, int(size*k)), weight); sp = size*k*track
        width = sum(d.textlength(c, font=f) for c in txt) + sp*(len(txt)-1)
        if width > W*0.9:
            sp = max(0, sp - (width-W*0.9)/max(1, len(txt)-1)); width = W*0.9
        x = (W-width)/2
        for c in txt:
            d.text((x, y), c, font=f, fill=col+(255,)); x += d.textlength(c, font=f) + sp
        y += (size+gap)*k
    return im

def over(bg, layer, alpha, scale=1.0):
    if scale != 1.0:
        big = layer.resize((round(W*scale), round(H*scale)), Image.BICUBIC)
        l, t = (big.width-W)//2, (big.height-H)//2
        layer = big.crop((l, t, l+W, t+H))
    a = np.asarray(layer).astype(np.float32)
    m = a[..., 3:]/255*alpha
    return (bg*(1-m) + a[..., :3]*m).astype(np.uint8)

def card(it):
    o = it['opt']; dur = it['dur']; n = round(dur*FPS); lay = text_layer(it['lines'])
    bg = None
    if 'bg' in o:
        bg = [grade(f) for f in frames(o['bg'], 0, 4)]; bg += bg[::-1]
    def gen():
        for i in range(n):
            t = i/FPS
            al = max(0, min(1, t/(0.12 if 'title' in o else 0.4), (dur-t)/0.4))
            base = np.zeros((H, W, 3), np.uint8) if bg is None else bg[i % len(bg)]*0.35
            yield over(base, lay, al, 1 + 0.05*i/n)
    return gen(), np.zeros((round(n/FPS*SR), 2), np.float32), n

def logo(it):
    dur = it['dur']; n = round(dur*FPS)
    im = Image.open(p('Logo.png')).convert('RGB'); arr = np.asarray(im).astype(int)
    white = (arr.min(2) > 232) & ((arr.max(2)-arr.min(2)) < 18)
    lab, _ = ndimage.label(white); sizes = np.bincount(lab.ravel())
    bgm = (sizes[lab] > 1500) & white
    alpha = Image.fromarray((~bgm*255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    lg = im.convert('RGBA'); lg.putalpha(alpha); lg = lg.crop(alpha.getbbox())
    lg = lg.resize((round(lg.width*520/lg.height), 520), Image.LANCZOS)
    base = np.asarray(lg).astype(np.float32)
    gx = np.arange(lg.width)[None, :] + np.arange(lg.height)[:, None]*0.5
    def gen():
        for i in range(n):
            t = i/FPS; ease = 1-(1-min(1, t/1.1))**3
            s = 0.55 + 0.45*ease + 0.03*max(0, t-1.1)/dur
            a = base.copy()
            if 1.2 < t < 2.4:
                pos = (t-1.2)/1.2*(lg.width + lg.height*0.5 + 200) - 100
                a[..., :3] = np.clip(a[..., :3] + 150*np.exp(-((gx-pos)/45)**2)[..., None], 0, 255)
            x = Image.fromarray(a.astype(np.uint8), 'RGBA').resize((round(lg.width*s), round(lg.height*s)), Image.BICUBIC)
            lay = Image.new('RGBA', (W, H)); lay.paste(x, ((W-x.width)//2, (H-x.height)//2), x)
            yield over(np.zeros((H, W, 3), np.uint8), lay, max(0, min(1, t/0.6, (dur-t)/0.4)))
    return gen(), np.zeros((round(n/FPS*SR), 2), np.float32), n

# ---------- render each scene to its own file ----------
os.makedirs('scenes', exist_ok=True)
shots, music, files, pos = [], [], [], 0
MAKE = {'CLIP': clip, 'JETPASS': jetpass, 'CARD': card, 'LOGO': logo}
for num, (scene, items) in enumerate(scenes):
    path = f'scenes/{num:02d}_{scene}.mp4'
    print('Rendering', scene, flush=True)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for it in items:
        if it['cmd'] == 'MUSIC':
            music.append((pos/FPS, it['name'], float(it['opt'].get('from', 0)))); continue
        gen, au, n = MAKE[it['cmd']](it)
        for f in gen:
            enc.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
        kind = it.get('kind', 'roar' if it['cmd'] == 'JETPASS' else 'card')
        shots.append({'au': au, 'kind': kind, 'start': pos/FPS, 'n': n, 'opt': it['opt'], 'cmd': it['cmd'], 'scene': scene})
        pos += n
    enc.stdin.close()
    assert enc.wait() == 0, 'encode failed: ' + scene
    files.append(path)

# ---------- sound ----------
total = pos/FPS; N = round(total*SR)
def rms(a): return float(np.sqrt(np.mean(a**2)) + 1e-9)
def db(x): return 10**(x/20)
def loudpart(a):
    w = SR//10
    return float(np.percentile([rms(a[i:i+w]) for i in range(0, max(1, len(a)-w+1), w)], 80))
def fade(a, fi=0.02, fo=0.02):
    ni, no = min(len(a), int(fi*SR)), min(len(a), int(fo*SR))
    if ni: a[:ni] *= np.linspace(0, 1, ni)[:, None]
    if no: a[-no:] *= np.linspace(1, 0, no)[:, None]
    return a
def place(bus, a, t):
    i = round(t*SR); n = min(len(a), len(bus)-i)
    if n > 0: bus[i:i+n] += a[:n]
def noise(d, lo, hi):
    n = round(d*SR); F = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1/SR)
    F[(f < lo) | (f > hi)] = 0; F /= np.sqrt(np.maximum(f, 40))
    x = np.fft.irfft(F, n); return (x/np.abs(x).max()).astype(np.float32)
def boom(d=2.2):
    t = np.arange(int(d*SR))/SR
    x = np.sin(2*np.pi*(38*t + 6*(1-np.exp(-3*t))))*np.exp(-2.2*t) + noise(d, 30, 900)[:len(t)]*np.exp(-6*t)*0.7
    return np.repeat((x*0.55).astype(np.float32)[:, None], 2, 1)

dlg = np.zeros((N, 2), np.float32); fx = dlg.copy(); mus = dlg.copy()
lvl = np.full(N, -19.0, np.float32)
for s in shots:
    a, t, kind, o = s['au'], s['start'], s['kind'], s['opt']
    i, j = round(t*SR), round((t + s['n']/FPS)*SR)
    if kind == 'talk':
        place(dlg, fade(a*min(db(-17)/loudpart(a), 12), 0.04, 0.06), t); lvl[i:j] = -33
    elif kind in ('action', 'jet', 'roar', 'quiet'):
        level = {'action': -19, 'jet': -17, 'roar': -18, 'quiet': -30}[kind]
        place(fx, fade(a*min(db(level)/rms(a), 6)), t)
    if kind != 'talk' and s['scene'] in ('sea', 'land', 'air'):
        lvl[i:j] = -28 if kind == 'roar' else -17
    if 'title' in o:
        lvl[i:j] = -13
    if 'boom' in o:
        place(fx, boom(), t + (0.1 if t < 1 else 0))
    if 'slam' in o:
        d = 0.6; x = np.arange(int(d*SR))/SR
        hit = (np.sin(2*np.pi*85*x)*np.exp(-16*x) + noise(d, 150, 3500)[:len(x)]*np.exp(-38*x)*0.9).astype(np.float32)
        place(fx, np.repeat((hit*0.75)[:, None], 2, 1), t + float(o['slam']))
    if kind == 'roar':
        d = 3.0; x = np.arange(int(d*SR))/SR
        env = np.exp(-((x-1.1)/0.65)**2)
        ro = (noise(d, 35, 2500)[:len(x)]*0.9 + 0.3*np.sin(2*np.pi*np.cumsum(95 - 35/(1+np.exp(-(x-1.1)*6)))/SR))*env*(1+0.2*np.sin(2*np.pi*23*x))
        ro = ro.astype(np.float32); ro *= db(-9)/rms(ro[int(0.7*SR):int(1.5*SR)])
        pan = np.clip(x/2.2, 0, 1)
        place(fx, np.stack([ro*(0.6+0.4*pan), ro*(1-0.4*pan)], 1).astype(np.float32), t)

for k, (t0, name, src_s) in enumerate(music):
    t1 = music[k+1][0] + 0.8 if k+1 < len(music) else total
    a = audio(name, src_s)
    need = round((t1-t0)*SR)
    while len(a) < need:   # loop a short track
        a = np.concatenate([a, audio(name)])
    a = a[:need]; a /= rms(a)
    place(mus, fade(a, 0.8, 2.0 if k+1 == len(music) else 0.8), t0)
mus *= ndimage.uniform_filter1d(10**(lvl/20), int(0.3*SR))[:, None]

mix = (dlg + fx + mus)*db(3)
peak = ndimage.maximum_filter1d(np.abs(mix).max(1), int(0.01*SR))
lim = np.minimum(1, db(-1.5)/(peak+1e-9))
lim = ndimage.uniform_filter1d(ndimage.minimum_filter1d(lim, int(0.02*SR)), int(0.01*SR))
fade(mix*lim[:, None], 0.05, 1.0).astype(np.float32).tofile('mix.f32')

# ---------- join ----------
with open('list.txt', 'w') as f:
    f.writelines(f"file '{x}'\n" for x in files)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', 'list.txt', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', 'mix.f32',
                '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', OUT], check=True)
print('Done:', OUT, round(total, 1), 'seconds')
