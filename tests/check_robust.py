"""Round trips at many sizes and damaged files, with an address + undefined behaviour sanitizer build.
check_robust.py [number of damaged files]. Needs g++ or clang++ (set CXX), numpy and Pillow."""
import os, subprocess, random, tempfile, time, sys, numpy as np
from PIL import Image
B = os.path.dirname(os.path.abspath(__file__)); t = tempfile.mkdtemp(); X = t + '/k'
subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O1', '-g', '-DTUNE', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-o', X, B + '/../src/krymp.cpp'], check=True, stderr=subprocess.DEVNULL)
def load(n): return np.asarray(Image.open(f'{B}/images/{n}.png').convert('RGB'))
def save(f, a): open(f, 'wb').write(b'P6\n%d %d\n255\n' % (a.shape[1], a.shape[0]) + a.tobytes())
P, U = load('coffee'), load('interface'); rnd = random.Random(1); n = 0; files = []
sizes = [(w, h) for w in range(1, 10) for h in range(1, 10)] + [(1, 64), (64, 1), (1, 200), (200, 1), (63, 65), (65, 63), (64, 64), (127, 129), (33, 95), (130, 66), (257, 100), (15, 17), (17, 15), (31, 33), (100, 7)]
for w, h in sizes:
    for im, scr in ((P, 0), (U, 1), (P, 1)):
        y, x = rnd.randrange(im.shape[0] - h), rnd.randrange(im.shape[1] - w); save(t + '/a.ppm', im[y:y + h, x:x + w])
        q, e = rnd.choice([0, 5, 30, 50, 80, 127]), rnd.randrange(5); g = rnd.choice([0, 0, .8]); env = dict(os.environ, KRYMP_SCREEN=str(scr)); k = f'{t}/{n}.k'
        subprocess.run([X, 'enc', t + '/a.ppm', k, '-q', str(q), '-e', str(e), '-g', str(g), '-r', t + '/r.ppm'], check=True, env=env); subprocess.run([X, 'dec', k, t + '/d.ppm'], check=True)
        assert open(t + '/r.ppm', 'rb').read() == open(t + '/d.ppm', 'rb').read(), (w, h, q, e, scr); files.append(k); n += 1
noise = np.random.default_rng(1).integers(0, 256, (90, 110, 3), dtype=np.uint8)
for a in (noise, noise * 0, noise * 0 + 255, (noise > 127).astype(np.uint8) * 255):
    for scr in (0, 1):
        for q in (0, 40, 127):
            save(t + '/a.ppm', a); k = f'{t}/{n}.k'; subprocess.run([X, 'enc', t + '/a.ppm', k, '-q', str(q), '-g', '1', '-r', t + '/r.ppm'], check=True, env=dict(os.environ, KRYMP_SCREEN=str(scr))); subprocess.run([X, 'dec', k, t + '/d.ppm'], check=True)
            assert open(t + '/r.ppm', 'rb').read() == open(t + '/d.ppm', 'rb').read(); files.append(k); n += 1
print(n, 'round trips agree', flush=True)
save(t + '/coffee.ppm', P); save(t + '/interface.ppm', U); big = []
for f, q in ((t + '/coffee.ppm', 20), (t + '/coffee.ppm', 50), (t + '/interface.ppm', 30), (t + '/interface.ppm', 60), (t + '/coffee.ppm', 40)):
    for g in (0, .8): k = f'{t}/b{len(big)}.k'; subprocess.run([X, 'enc', f, k, '-q', str(q), '-g', str(g), '-e', '1'], check=True); big.append(k)
res = {}; slow = 0; N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
for i in range(N):
    d = bytearray(open(rnd.choice(big if i % 3 else files), 'rb').read()); m = i % 5
    if m == 0: d = d[:rnd.randrange(len(d))]
    elif m == 1: d[rnd.randrange(min(12, len(d)))] = rnd.randrange(256)
    elif m == 2:
        for _ in range(rnd.randrange(1, 20)): d[rnd.randrange(8, len(d)) if len(d) > 9 else 0] = rnd.randrange(256)
    elif m == 3: j = rnd.randrange(len(d)); d[j:] = bytes(rnd.randrange(256) for _ in range(len(d) - j))
    else: d[3] = rnd.choice([1, 2, 3, 4, 5, 7, 0]); j = rnd.randrange(4, len(d)); d[j] ^= 1 << rnd.randrange(8)
    open(t + '/c.k', 'wb').write(d); t0 = time.time()
    try: r = subprocess.run([X, 'dec', t + '/c.k', t + '/d.ppm'], capture_output=True, timeout=120)
    except subprocess.TimeoutExpired: print('TIMEOUT', i); open(f'{t}/hang{i}.k', 'wb').write(d); continue
    slow = max(slow, time.time() - t0); err = r.stderr.decode(errors='replace')
    if r.returncode not in (0, 1) or 'runtime error' in err or 'Sanitizer' in err: print('FAIL', i, r.returncode, err[:1500]); open(f'{t}/fail{i}.k', 'wb').write(d); print(t); sys.exit(1)
    s = 'decoded' if r.returncode == 0 else err.strip()[:40]; res[s] = res.get(s, 0) + 1
print(N, 'damaged files:', res, 'slowest %.1f s' % slow)
