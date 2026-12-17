#!/usr/bin/env python3
"""ukf_compare.py: does my UKF give a different answer from my EKF (v8.3) on trex's drives? (Project 2, step 13)

    Both filters ran in the SAME playback of each bag (replay_bag.sh with UKF=1), with the same parameters, so the
    only difference between them is the predict step: linearise (EKF) vs sigma points (UKF).
    analyze_bag.py already wrote the S1/S2 metrics for both into analysis.txt (table "=== Q1 "):
        rows 'wheels', 'ekf_<est>', 'ekf_<est>nogyro', 'ekf_<est>ukf'
        columns: end hdg, RMS hdg, max |hdg| (deg), end pos, max pos (cm)

    d_pos = end pos(UKF) - end pos(v8.3)      cm,  negative = UKF better
    d_hdg = RMS hdg(UKF) - RMS hdg(v8.3)      deg, negative = UKF better
    Each cell (scenario x metric) is 'better' (d <= -tie), 'tie' (|d| < tie) or 'worse' (d >= +tie).

Rule (agreed 2026-12-17, before any run; same tie lines as step 12):
    Gate: test_ekf (16) and test_ukf (8) all pass.
    S1 = testA_1..4, S2 = split_1..4, one fresh EST=v83 UKF=1 replay per bag, run once, ukf.cpp frozen, kappa = -3.
    Graded on the 4-bag MEAN of d_pos and d_hdg per scenario.
    Hypothesis: "on trex, the EKF's linearisation costs nothing measurable".
    PASS if all 4 cells (S1 pos, S1 hdg, S2 pos, S2 hdg) are 'tie' AND the UKF logged 0 Cholesky fallbacks.
    A 'better' or 'worse' cell is a FAIL of the hypothesis: recorded and explained, never re-tuned.
    Reported, not judged: per-bag rows, max pos, the S3 gyro-bias bags (testA_<N>_bias_<est>ukf, BIAS=0.01 UKF=1),
    the UKF's NEES (python3 nees_check.py --est <est>ukf 1 2 3 4; v8.3 was 5.93 in step 11a).

Reads  ~/trex_bags/<prefix>_<N>_<est>ukf/analysis.txt   (written by: EST=v83 UKF=1 [PREFIX=split] ./replay_bag.sh N)
Usage  python3 ukf_compare.py --est v83                 both scenarios, bags 1..4 (the graded run)
       python3 ukf_compare.py --est v83 --bags 1        one bag, the smoke test
Writes nothing (the table is the result; paste it into the thread).
"""
import argparse
import os
import statistics as st

TIE_POS = 0.20     # cm  (2 mm), same as step 12
TIE_HDG = 0.10     # deg, same as step 12
SCENARIOS = [('S1', 'testA', ''), ('S2', 'split', '')]                  # graded: (label, prefix, suffix)
REPORTED = [('S3 bias (reported)', 'testA', '_bias')]                  # same table, never in the verdict


# ---------------------------------------------------------------------------- reading
def load(prefix, n, est, suffix=''):
    """Return {'wheels': [5 floats], 'ekf_<est>': [...], 'ekf_<est>ukf': [...]} from the Q1 table, or None if missing.
    The 5 floats are: end hdg, RMS hdg, max hdg (deg), end pos, max pos (cm)."""
    # TODO 1 (checked): replay_bag.sh with UKF=1 appends 'ukf' to its OUT folder: testA_2_v83 -> testA_2_v83ukf,
    # and with BIAS=0.01: testA_2_bias_v83ukf (the suffix sits before the label, as OUT= builds it).
    path = os.path.expanduser(f'~/trex_bags/{prefix}_{n}{suffix}_{est}ukf/analysis.txt')
    if not os.path.exists(path):
        bias = 'BIAS=0.01 ' if suffix == '_bias' else ''
        print(f'{prefix}_{n}{suffix}: no {path}  (run: EST={est} UKF=1 {bias}PREFIX={prefix} ./replay_bag.sh {n})')
        return None
    # TODO 1 (checked): analyze_bag names every /trex_est/odom_<name> topic 'ekf_<name>'. The UKF publishes on
    # /trex_est/odom_<est>ukf (replay_bag.sh), so its row is 'ekf_<est>ukf', e.g. 'ekf_v83ukf'.
    want = ('wheels', f'ekf_{est}', f'ekf_{est}ukf')
    q1, in_q1 = {}, False
    for line in open(path):
        if line.startswith('=== Q1 '):
            in_q1 = True
        elif line.startswith('==='):
            in_q1 = False   # Q1b and later tables have the same row names: ignore them
        parts = line.split()
        if in_q1 and len(parts) == 6 and parts[0] in want:
            q1[parts[0]] = [float(x) for x in parts[1:]]   # end hdg, RMS hdg, max hdg, end pos, max pos
    missing = [w for w in want if w not in q1]
    if missing:
        print(f'{prefix}_{n}: Q1 table has no {missing}  (did the UKF publish? see logs/replay_{prefix}_{n}_ukf.log)')
        return None
    return q1


# ---------------------------------------------------------------------------- judging
def cell(d, tie):
    """'better', 'tie' or 'worse' for one difference d = UKF - v8.3 (lower is better for both metrics)."""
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
        e, u, w = q1[f'ekf_{est}'], q1[f'ekf_{est}ukf'], q1['wheels']
        # TODO 2 (checked): UKF minus v8.3, so NEGATIVE = UKF better (step 12 was v8.3 - r_l: negative = mine better).
        # The 5 numbers per row are [end hdg, RMS hdg, max hdg, end pos, max pos]: index 3 = end pos, index 1 = RMS hdg.
        d_pos = u[3] - e[3]     # end pos (cm), column 3; negative = UKF better
        d_hdg = u[1] - e[1]     # RMS hdg (deg), column 1
        rows.append(dict(n=n, e=e, u=u, w=w, d_pos=d_pos, d_hdg=d_hdg))
    r = dict(label=label, prefix=prefix, rows=rows)
    if not rows:
        r['ok'] = False
        return r
    r['d_pos'] = st.mean(x['d_pos'] for x in rows)
    r['d_hdg'] = st.mean(x['d_hdg'] for x in rows)
    r['cell_pos'], r['cell_hdg'] = cell(r['d_pos'], TIE_POS), cell(r['d_hdg'], TIE_HDG)
    # TODO 3 (checked): the rule AGREED 2026-12-17. Step 12 asked "is mine at least as good?", so 'better' was welcome.
    # Step 13 tests a claim: "linearising costs nothing on trex". A clear UKF win would prove that claim WRONG
    # (linearising DID cost something), so only 'tie' in both cells passes. The 0-fallback condition is checked from
    # replay_bag.sh's log lines, not here.
    r['ok'] = r['cell_pos'] == 'tie' and r['cell_hdg'] == 'tie'   # the hypothesis is "no difference"
    return r


# ---------------------------------------------------------------------------- output
def report(r, est):
    print(f'\n=== {r["label"]}  {r["prefix"]} bags: UKF ({est}ukf) vs EKF v8.3 ({est}) ===')
    print(f'{"bag":>4} | {"wheels pos":>10} {"hdgRMS":>7} | {est + " pos":>8} {"hdgRMS":>7} | {"ukf pos":>7} {"hdgRMS":>7} | '
          f'{"d_pos cm":>8} {"d_hdg deg":>9} | {est + " max":>8} {"ukf max":>7}')
    for x in r['rows']:
        e, u, w = x['e'], x['u'], x['w']
        print(f'{x["n"]:>4} | {w[3]:10.2f} {w[1]:7.3f} | {e[3]:8.2f} {e[1]:7.3f} | {u[3]:7.2f} {u[1]:7.3f} | '
              f'{x["d_pos"]:+8.2f} {x["d_hdg"]:+9.3f} | {e[4]:8.2f} {u[4]:7.2f}')
    if r['rows']:
        print(f'mean | {"":>10} {"":>7} | {"":>8} {"":>7} | {"":>7} {"":>7} | {r["d_pos"]:+8.2f} {r["d_hdg"]:+9.3f} |')
        print(f'rule: tie = |d_pos| < {TIE_POS} cm and |d_hdg| < {TIE_HDG} deg, graded on the 4-bag mean, '
              f'all cells must tie; position {r["cell_pos"]}, heading {r["cell_hdg"]}')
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
    print(f'UKF NEES: python3 nees_check.py --est {a.est}ukf 1 2 3 4   (v8.3: 5.93 in step 11a)')
    print('Cholesky fallbacks: replay_bag.sh prints the last count per bag; the rule needs 0 on every graded bag.')
    n = sum(len(r['rows']) for r in results)
    print(f'\nstep 13 overall ({n} runs, fallbacks checked separately): {"PASS" if all(r["ok"] for r in results) else "FAIL"}')


if __name__ == '__main__':
    main()
