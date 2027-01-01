"""
sizeaware_posthoc.py -- every number of docs/results/sizeaware_results.md that the frozen sizeaware_stats.py does not write.
Exploratory, computed after the results were seen. Input: the unpacked results zips of the new-split run and of the size-aware run.

  python sizeaware_posthoc.py --newsplit <dir> --sizeaware <dir> > docs/results/sizeaware/posthoc.md
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")]
import newsplit_stats as ns  # noqa: E402
import sizeaware_stats as ss  # noqa: E402

WRONG_MASKS = {371, 454, 3006, 3264}         # test images whose mask covers the scan area (found Dec 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--newsplit", required=True)
    ap.add_argument("--sizeaware", required=True)
    a = ap.parse_args()
    md5 = {}
    for n, d in (("old", a.newsplit), ("new", a.sizeaware)):
        with open(os.path.join(d, "stats", "ckpt_manifest.json")) as fh:
            md5[n] = json.load(fh)
    S, runs = ns.load_split(ns.SPLIT), {}
    for arms, d, m in ((ss.BASE, a.newsplit, md5["old"]), (ss.NEW, a.sizeaware, md5["new"])):
        for s in arms:
            for k in ns.SEEDS:
                bad, runs[(s, k)] = ns.check_run(f"{s}_rs{k}", os.path.join(d, "runs", f"{s}_rs{k}"), S, os.path.join(d, "eval", "per_image"), m)
                if bad or len(runs[(s, k)]) != len(ns.BUDGETS):
                    raise SystemExit(f"{s}_rs{k} is not complete and valid: {bad[:2]}")
    less = {key: {b: {**v, "rows": [r for r in v["rows"] if int(r["id"]) not in WRONG_MASKS]} for b, v in d.items()} for key, d in runs.items()}
    R, G = ns.per_run(runs, S, 50), ns.per_run(less, S, 50)
    ci = lambda c: f"{c['mean']:+.4f} [{c['t_ci95'][0]:+.4f}, {c['t_ci95'][1]:+.4f}], {c['wins']}/12 seeds higher"
    print("# Size-aware selection: exploratory checks\n\nWritten by `experiments/kaggle_benchmark/sizeaware_posthoc.py` after the results were seen. No decision. 95 % paired-t intervals.\n")
    for name, x, y in ss.PRIMARY:
        d = ss.diff(R, x, y, "small_f1")
        p = [ns.wilcoxon_p(np.delete(d, i), "greater") for i in range(len(d))]
        g, h = (ss.guard(ss.diff(q, x, y, "iou_aulc")) for q in (R, G))
        print(f"## {name}: `{x}` - `{y}`\n")
        print(f"* Small F1, one seed left out: one-sided p from {min(p):.3f} to {max(p):.3f}, above .05 for {sum(v > .05 for v in p)} of 12 seeds.")
        print(f"* Large F1, mean over budgets: {ci(ns.compare(ss.diff(R, x, y, 'large_f1')))}.")
        for t, v in (("all test images", g), ("without the 4 known wrong masks", h)):
            print(f"* IoU guard, {t}: {v['mean']:+.4f}, 90 % CI [{v['ci90'][0]:+.4f}, {v['ci90'][1]:+.4f}], {'met' if v['ok'] else 'not met'}.")
        print()
    print(f"## Other\n\n* `sizesmile` - `sizequota`, small F1: {ci(ns.compare(ss.diff(R, 'sizesmile', 'sizequota', 'small_f1')))}.")
    same = sum(md5["new"][f"entropy_rs{k}_r00"] == md5["old"][f"random_rs{k}_r00"] for k in ns.SEEDS)
    print(f"* `entropy` and `random` at 4 labels (same label set and training seed): {same} of 12 checkpoint pairs have the same md5.")


if __name__ == "__main__":
    main()
