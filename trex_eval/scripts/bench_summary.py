#!/usr/bin/env python3
"""bench_summary.py: one table for all replayed bags + the verdict (Project 2, steps 6e + 7).
Reads ~/trex_bags/<prefix>_<N>_v6/analysis.txt (written by replay_bag.sh).

S1 (nominal, heading-first, agreed 2026-12-10), every bag:
    v6 heading RMS < wheels heading RMS  AND  v6 end position <= wheels end position + 1.0 cm
S2 (ice patch, agreed 2026-12-08), every bag:
    v6 heading RMS <= 0.5 x wheels heading RMS  AND  v6 end position error <= 0.5 x wheels end position error

Usage: python3 bench_summary.py 1 2 3 4                          (S1 on testA_1..4, as in step 6e)
       python3 bench_summary.py --prefix ice --mode s2 1 2 3 4   (S2 on ice_1..4)
"""
import argparse
import os
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument('bags', nargs='*', default=['1', '2', '3', '4'])
ap.add_argument('--prefix', default='testA')
ap.add_argument('--mode', choices=['s1', 's2'], default='s1')
a = ap.parse_args()

rows = []
for n in a.bags:
    path = os.path.expanduser(f'~/trex_bags/{a.prefix}_{n}_v6/analysis.txt')
    if not os.path.exists(path):
        print(f'bag {n}: no {path} (run: PREFIX={a.prefix} ./replay_bag.sh {n})')
        continue
    q1, in_q1 = {}, False
    for line in open(path):
        if line.startswith('=== Q1 '):
            in_q1 = True
        elif line.startswith('==='):
            in_q1 = False   # Q1b and later tables have the same row names: ignore them
        parts = line.split()
        if in_q1 and len(parts) == 6 and parts[0] in ('wheels', 'ekf_v6', 'ekf_v6nogyro'):
            q1[parts[0]] = [float(x) for x in parts[1:]]   # end hdg, RMS hdg, max hdg, end pos, max pos
    if not {'wheels', 'ekf_v6', 'ekf_v6nogyro'} <= q1.keys():
        print(f'bag {n}: Q1 table incomplete'); continue
    w, e, g = q1['wheels'], q1['ekf_v6'], q1['ekf_v6nogyro']
    if a.mode == 's1':
        ok = e[1] < w[1] and e[3] <= w[3] + 1.0
    else:
        ok = e[1] <= 0.5 * w[1] and e[3] <= 0.5 * w[3]
    rows.append((n, w, e, g, ok))

name = a.mode.upper()
print(f'\n{a.prefix} bags, {name}')
print(f'{"bag":>3} | {"wheels hdgRMS":>13} {"end hdg":>8} {"pos cm":>7} | {"v6 hdgRMS":>9} {"end hdg":>8} {"pos cm":>7} | '
      f'{"nogyro pos":>10} | {"RMS ratio":>9} {"pos ratio":>9} | {name}')
for n, w, e, g, ok in rows:
    print(f'{n:>3} | {w[1]:13.3f} {w[0]:8.3f} {w[3]:7.2f} | {e[1]:9.3f} {e[0]:8.3f} {e[3]:7.2f} | {g[3]:10.2f} | '
          f'{e[1]/w[1]:9.2f} {e[3]/max(w[3], 1e-9):9.2f} | {"PASS" if ok else "FAIL"}')
if rows:
    m = lambda i, k: st.mean(r[i][k] for r in rows)
    print(f'mean| {m(1,1):13.3f} {m(1,0):8.3f} {m(1,3):7.2f} | {m(2,1):9.3f} {m(2,0):8.3f} {m(2,3):7.2f} | {m(3,3):10.2f} | '
          f'{m(2,1)/m(1,1):9.2f} {m(2,3)/max(m(1,3), 1e-9):9.2f} |')
    worst = max(rows, key=lambda r: r[2][3] / max(r[1][3], 1e-9))
    print(f'worst bag (pos ratio): {worst[0]}')
    if a.mode == 's2':
        print('ratios = v6 / wheels; S2 needs BOTH ratios <= 0.50 on every bag')
    print(f'\n{name} over {len(rows)} bags: {"PASS (every bag)" if all(r[4] for r in rows) else "FAIL (see rows)"}')
