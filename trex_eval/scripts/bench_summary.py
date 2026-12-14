#!/usr/bin/env python3
"""bench_summary.py: one table for all replayed bags + the verdict (Project 2, steps 6e, 7, 8).
Reads ~/trex_bags/<prefix>_<N>[_bias]_<est>/analysis.txt (written by replay_bag.sh).

S1 (nominal, heading-first, agreed 2026-12-10), every bag:
    EKF heading RMS < wheels heading RMS  AND  EKF end position <= wheels end position + 1.0 cm
S2 (ice, agreed 2026-12-08), every bag:
    EKF heading RMS <= 0.5 x wheels  AND  EKF end position <= 0.5 x wheels
S3 (gyro bias 0.01, agreed 2026-12-08): bias estimate within +-0.002 rad/s after 10 s on every biased bag,
    AND S1 still holds (run the S1 table on the nominal bags with the same --est).
    In s3 mode the S1 rule is also shown for the biased bags (column "S1 rule"), for information.

Usage: python3 bench_summary.py 1 2 3 4                         (S1, v6 results, as in step 6e)
       python3 bench_summary.py --est v7 1 2 3 4                (S1 with the v7 filter)
       python3 bench_summary.py --est v7 --mode s3 1 2 3 4      (S3: reads testA_<N>_bias_v7)
       python3 bench_summary.py --prefix split --mode s2 1 2 3 4
"""
import argparse
import os
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument('bags', nargs='*', default=['1', '2', '3', '4'])
ap.add_argument('--prefix', default='testA')
ap.add_argument('--est', default='v6', help='EKF label used by replay_bag.sh (EST=...)')
ap.add_argument('--mode', choices=['s1', 's2', 's3'], default='s1')
a = ap.parse_args()

E, G = f'ekf_{a.est}', f'ekf_{a.est}nogyro'
suffix = f'_bias_{a.est}' if a.mode == 's3' else f'_{a.est}'
rows = []
for n in a.bags:
    path = os.path.expanduser(f'~/trex_bags/{a.prefix}_{n}{suffix}/analysis.txt')
    if not os.path.exists(path):
        hint = f'EST={a.est} ' + ('BIAS=0.01 ' if a.mode == 's3' else '') + f'PREFIX={a.prefix} ./replay_bag.sh {n}'
        print(f'bag {n}: no {path} (run: {hint})')
        continue
    q1, in_q1, bias = {}, False, None
    for line in open(path):
        if line.startswith('=== Q1 '):
            in_q1 = True
        elif line.startswith('==='):
            in_q1 = False   # Q1b and later tables have the same row names: ignore them
        parts = line.split()
        if in_q1 and len(parts) == 6 and parts[0] in ('wheels', E, G):
            q1[parts[0]] = [float(x) for x in parts[1:]]   # end hdg, RMS hdg, max hdg, end pos, max pos
        if line.startswith(f'bias_{a.est}:'):
            bias = (float(parts[2]), float(parts[-3]), parts[-1] == 'PASS')   # b@10s, err@10s, pass
    if not {'wheels', E, G} <= q1.keys():
        print(f'bag {n}: Q1 table incomplete'); continue
    w, e, g = q1['wheels'], q1[E], q1[G]
    s1 = e[1] < w[1] and e[3] <= w[3] + 1.0
    if a.mode == 's1':
        ok = s1
    elif a.mode == 's2':
        ok = e[1] <= 0.5 * w[1] and e[3] <= 0.5 * w[3]
    else:
        ok = bias is not None and bias[2]
    rows.append((n, w, e, g, ok, s1, bias))

name = a.mode.upper()
tag = a.est
print(f'\n{a.prefix} bags{" (gyro bias injected)" if a.mode == "s3" else ""}, {name}, EKF = {a.est}')
extra = f' | {"b@10s":>8} {"err":>8} | {"S1 rule":>7}' if a.mode == 's3' else ''
print(f'{"bag":>3} | {"wheels hdgRMS":>13} {"end hdg":>8} {"pos cm":>7} | {tag + " hdgRMS":>9} {"end hdg":>8} {"pos cm":>7} | '
      f'{"nogyro pos":>10} | {"RMS ratio":>9} {"pos ratio":>9}{extra} | {name}')
for n, w, e, g, ok, s1, bias in rows:
    ex = ''
    if a.mode == 's3':
        ex = (f' | {bias[0]:8.5f} {bias[1]:+8.5f}' if bias else f' | {"n/a":>8} {"":>8}') + f' | {"ok" if s1 else "no":>7}'
    print(f'{n:>3} | {w[1]:13.3f} {w[0]:8.3f} {w[3]:7.2f} | {e[1]:9.3f} {e[0]:8.3f} {e[3]:7.2f} | {g[3]:10.2f} | '
          f'{e[1]/w[1]:9.2f} {e[3]/max(w[3], 1e-9):9.2f}{ex} | {"PASS" if ok else "FAIL"}')
if rows:
    m = lambda i, k: st.mean(r[i][k] for r in rows)
    print(f'mean| {m(1,1):13.3f} {m(1,0):8.3f} {m(1,3):7.2f} | {m(2,1):9.3f} {m(2,0):8.3f} {m(2,3):7.2f} | {m(3,3):10.2f} | '
          f'{m(2,1)/m(1,1):9.2f} {m(2,3)/max(m(1,3), 1e-9):9.2f} |')
    if a.mode == 's2':
        print('ratios = EKF / wheels; S2 needs BOTH ratios <= 0.50 on every bag')
    if a.mode == 's3':
        print('S3 here = bias within +-0.002 at 10 s on every bag. S3 also needs S1 on the NOMINAL bags:')
        print(f'  python3 bench_summary.py --est {a.est} {" ".join(a.bags)}')
    print(f'\n{name} over {len(rows)} bags: {"PASS (every bag)" if all(r[4] for r in rows) else "FAIL (see rows)"}')
