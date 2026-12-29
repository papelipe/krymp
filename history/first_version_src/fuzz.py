"""Corrupt/truncated input must not crash the decoder (ASan/UBSan build)."""
import subprocess, random, sys
B, T = sys.argv[1], sys.argv[2]
subprocess.run([B + '/krymp', 'enc', B + '/data/ppm/chelsea.ppm', T + '/s.krymp', '-q', '60'], check=True)
b = bytearray(open(T + '/s.krymp', 'rb').read()); random.seed(2); bad = slow = 0
for i in range(80):
    c = bytearray(b)
    if i % 3 == 0: c = c[:random.randrange(7, len(c))]
    else:
        for _ in range(5): c[random.randrange(6, len(c))] = random.randrange(256)
    open(T + '/f.krymp', 'wb').write(c)
    try: r = subprocess.run([B + '/krymp_asan', 'dec', T + '/f.krymp', T + '/d.ppm'], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired: slow += 1; continue
    if 'Sanitizer' in r.stderr or 'runtime error' in r.stderr: bad += 1; print(r.stderr[:300])
print('sanitizer errors', bad, 'timeouts', slow)
