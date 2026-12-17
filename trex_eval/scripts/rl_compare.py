#!/usr/bin/env python3
"""rl_compare.py: is my EKF (v8.3) at least as good as robot_localization? (Project 2, step 12)

    Both filters ran in the SAME playback of each bag (replay_bag.sh with RL=1), so they saw exactly the
    same messages: the replay jitter (~4 mm on split_1 in step 10) hits both, not just one.
    analyze_bag.py already wrote the S1/S2 metrics for both into analysis.txt (table "=== Q1 "):
        rows 'wheels', 'ekf_<est>', 'ekf_<est>nogyro', 'ekf_rl'
        columns: end hdg, RMS hdg, max |hdg| (deg), end pos, max pos (cm)

    d_pos = end pos(v8.3) - end pos(r_l)      cm,  negative = v8.3 better
    d_hdg = RMS hdg(v8.3) - RMS hdg(r_l)      deg, negative = v8.3 better
    Each cell (scenario x metric) is 'better' (d <= -tie), 'tie' (|d| < tie) or 'worse' (d >= +tie).

Rule (agreed 2026-12-15, before any run; headline agreed earlier:
    "tie or better on S1/S2, tie = < 2 mm position and < 0.1 deg heading"):
    S1 = testA_1..4, S2 = split_1..4, one fresh RL=1 replay per bag, run once.
    Graded on the 4-bag MEAN of d_pos and d_hdg per scenario (GRADE = 'mean').
    PASS if none of the 4 cells (S1 pos, S1 hdg, S2 pos, S2 hdg) is 'worse'.
    (GRADE = 'every' is the stricter reading: no single bag may be 'worse' in any cell.)
    Reported, not judged: per-bag rows, max pos, the wheels, r_l + accel x ('ekf_rlax', if RL_AX=1 was used),
    the S3 gyro-bias bags (testA_<N>_bias_<est>rl, if replayed with BIAS=0.01), r_l's NEES (optional).

Reads  ~/trex_bags/<prefix>_<N>_<est>rl/analysis.txt   (written by: EST=v83 RL=1 [PREFIX=split] ./replay_bag.sh N)
Usage  python3 rl_compare.py --est v83                 both scenarios, bags 1..4 (the graded run)
       python3 rl_compare.py --est v83 --bags 1        one bag, as a sanity check first
Writes nothing (the table is the result; paste it into the thread).
"""
import argparse
import os
import statistics as st

TIE_POS = 0.20     # cm  (2 mm)
TIE_HDG = 0.10     # deg
GRADE = 'mean'     # agreed 2026-12-15 ('every' = stricter per-bag reading, not chosen)
SCENARIOS = [('S1', 'testA', ''), ('S2', 'split', '')]                  # graded: (label, prefix, suffix)
REPORTED = [('S3 bias (reported)', 'testA', '_bias')]                  # same table, never in the verdict


# ---------------------------------------------------------------------------- reading
def load(prefix, n, est, suffix=''):
    """Return {'wheels': [5 floats], 'ekf_<est>': [...], 'ekf_rl': [...]} from the Q1 table, or None if missing.
    The 5 floats are: end hdg, RMS hdg, max hdg (deg), end pos, max pos (cm)."""
    path = os.path.expanduser(f'~/trex_bags/{prefix}_{n}{suffix}_{est}rl/analysis.txt')
    if not os.path.exists(path):
        bias = 'BIAS=0.01 ' if suffix == '_bias' else ''
        print(f'{prefix}_{n}{suffix}: no {path}  (run: EST={est} RL=1 {bias}PREFIX={prefix} ./replay_bag.sh {n})')
        return None
    want = ('wheels', f'ekf_{est}', 'ekf_rl', 'ekf_rlax')   # ekf_rlax is optional (reported only)
    q1, in_q1 = {}, False
    for line in open(path):
        if line.startswith('=== Q1 '):
            in_q1 = True
        elif line.startswith('==='):
            in_q1 = False   # Q1b and later tables have the same row names: ignore them
        parts = line.split()
        if in_q1 and len(parts) == 6 and parts[0] in want:
            q1[parts[0]] = [float(x) for x in parts[1:]]   # end hdg, RMS hdg, max hdg, end pos, max pos
    missing = [w for w in want[:3] if w not in q1]
    if missing:
        print(f'{prefix}_{n}: Q1 table has no {missing}  (did robot_localization publish? see logs/replay_{prefix}_{n}_rl.log)')
        return None
    return q1


# ---------------------------------------------------------------------------- judging
def cell(d, tie):
    """'better', 'tie' or 'worse' for one difference d = v8.3 - r_l (lower is better for both metrics)."""
    if d >= tie:
        return 'worse'
    if d <= -tie:
        return 'better'
    return 'tie'        # |d| < tie, strictly


def check(label, prefix, bags, est, suffix=''):
    """One scenario: per-bag rows, the 4-bag mean, and the two cells. Returns dict r."""
    rows = []
    for n in bags:
        q1 = load(prefix, n, est, suffix)
        if q1 is None:
            continue
        e, rl, w = q1[f'ekf_{est}'], q1['ekf_rl'], q1['wheels']
        d_pos = e[3] - rl[3]     # end pos (cm), column 3
        d_hdg = e[1] - rl[1]     # RMS hdg (deg), column 1
        rows.append(dict(n=n, e=e, rl=rl, w=w, d_pos=d_pos, d_hdg=d_hdg, ax=q1.get('ekf_rlax')))
    r = dict(label=label, prefix=prefix, rows=rows)
    if not rows:
        r['ok'] = False
        return r
    r['d_pos'] = st.mean(x['d_pos'] for x in rows)
    r['d_hdg'] = st.mean(x['d_hdg'] for x in rows)
    if GRADE == 'mean':
        dp, dh = r['d_pos'], r['d_hdg']
    else:   # 'every': the worst bag decides
        dp, dh = max(x['d_pos'] for x in rows), max(x['d_hdg'] for x in rows)
    r['cell_pos'], r['cell_hdg'] = cell(dp, TIE_POS), cell(dh, TIE_HDG)
    r['ok'] = 'worse' not in (r['cell_pos'], r['cell_hdg'])
    return r


# ---------------------------------------------------------------------------- output
def report(r, est):
    print(f'\n=== {r["label"]}  {r["prefix"]} bags: v8.3 ({est}) vs robot_localization (rl) ===')
    print(f'{"bag":>4} | {"wheels pos":>10} {"hdgRMS":>7} | {est + " pos":>8} {"hdgRMS":>7} | {"rl pos":>7} {"hdgRMS":>7} | '
          f'{"d_pos cm":>8} {"d_hdg deg":>9} | {est + " max":>8} {"rl max":>7}')
    for x in r['rows']:
        e, rl, w = x['e'], x['rl'], x['w']
        print(f'{x["n"]:>4} | {w[3]:10.2f} {w[1]:7.3f} | {e[3]:8.2f} {e[1]:7.3f} | {rl[3]:7.2f} {rl[1]:7.3f} | '
              f'{x["d_pos"]:+8.2f} {x["d_hdg"]:+9.3f} | {e[4]:8.2f} {rl[4]:7.2f}')
    if r['rows']:
        print(f'mean | {"":>10} {"":>7} | {"":>8} {"":>7} | {"":>7} {"":>7} | {r["d_pos"]:+8.2f} {r["d_hdg"]:+9.3f} |')
        print(f'rule: tie = |d_pos| < {TIE_POS} cm and |d_hdg| < {TIE_HDG} deg, graded on: {GRADE}; '
              f'position {r["cell_pos"]}, heading {r["cell_hdg"]}')
    ax = [x for x in r['rows'] if x['ax']]
    if ax:   # reported only: r_l with accel x fused, same playback
        print('  r_l + accel x (reported): ' + ', '.join(f'bag {x["n"]} pos {x["ax"][3]:.2f} hdgRMS {x["ax"][1]:.3f}' for x in ax))
    if not r.get('graded', True):
        print(f'{r["label"]}: reported, not judged')
        return
    print(f'{r["label"]}: {"PASS" if r["ok"] else "FAIL"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--est', default='v83', help='EKF label used by replay_bag.sh (EST=...)')
    ap.add_argument('--bags', nargs='*', default=['1', '2', '3', '4'])
    a = ap.parse_args()
    results = [check(label, prefix, a.bags, a.est, sfx) for label, prefix, sfx in SCENARIOS]
    for r in results:
        report(r, a.est)
    print('\n--- reported, not judged ---')
    for label, prefix, sfx in REPORTED:
        r = check(label, prefix, a.bags, a.est, sfx)
        r['graded'] = False
        if r['rows']:
            report(r, a.est)
    print('max pos columns above; for r_l NEES: python3 nees_check.py --est rl ... (needs the bag folder name, see handout 5d)')
    n = sum(len(r['rows']) for r in results)
    print(f'\nstep 12 overall ({n} runs): {"PASS" if all(r["ok"] for r in results) else "FAIL"}')


if __name__ == '__main__':
    main()
