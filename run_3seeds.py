"""Run main_qat.py and main_noise_injection.py for 3 seeds each, serially."""
import subprocess
import sys
import time

JOBS = [
    ('main_qat.py', [0, 1, 2]),
    ('main_noise_injection.py', [0, 1, 2]),
]

for exp, seeds in JOBS:
    for seed in seeds:
        tag = f'{exp} --seed {seed}'
        t0 = time.time()
        print(f'===== START {tag} =====', flush=True)
        r = subprocess.run([sys.executable, exp, '--seed', str(seed)])
        print(f'===== END {tag} rc={r.returncode} ({time.time() - t0:.0f}s) =====', flush=True)

print('ALL DONE', flush=True)
