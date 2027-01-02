"""CPU tests for the K-Center fix and the last / best weights run. Run: python -m pytest tests/test_ckpt_kcenter.py -q"""
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB = os.path.join(REPO, "experiments", "kaggle_benchmark")
sys.path[:0] = [KB, os.path.join(REPO, "src"), os.path.join(REPO, "baselines")]
import ckpt_kcenter as ck  # noqa: E402
import make_labelsets as ml  # noqa: E402
import model_vs_selection as mv  # noqa: E402
import newsplit_stats as ns  # noqa: E402
import smile_core as sc  # noqa: E402


# ------------------------------------------------------------------ K-Center: Algorithm 1 of Sener & Savarese (2018)
def steps(feats, seed, n_steps, k=4):
    lab = []
    for s in range(n_steps):
        un = np.setdiff1d(np.arange(len(feats)), lab)
        lab += un[sc.run_kcenter_greedy(feats[un], k, seed + s, feats[lab])[0]].tolist()
    return lab


def test_kcenter_takes_the_point_farthest_from_the_labelled_ones():
    un, lab = np.array([[1., 0.], [5., 0.], [10., 0.]]), np.array([[0., 0.]])
    assert {int(sc.run_kcenter_greedy(un, 1, s, lab)[0][0]) for s in range(20)} == {2}              # no seed can change it
    assert len({int(sc.run_kcenter_greedy(un, 1, s)[0][0]) for s in range(20)}) > 1                 # nothing labelled: random start


@pytest.mark.parametrize("seed", range(3))
def test_kcenter_in_steps_equals_one_call_and_a_slow_reference(seed):
    feats = np.random.default_rng(seed).normal(size=(300, 8)).astype(np.float32)
    got = steps(feats, seed, 6)
    assert got == sc.run_kcenter_greedy(feats, 24, seed)[0].tolist()
    Z = (feats - feats.mean(0)) / feats.std(0)
    ref = got[:1]                                                                                  # the random first image
    while len(ref) < 24:
        ref.append(int(np.argmax([min(np.sum((z - Z[c]) ** 2) for c in ref) for z in Z])))
    assert got == ref


def test_kcenter_never_repeats_with_duplicate_points():
    feats = np.repeat(np.random.default_rng(0).normal(size=(5, 4)), 6, 0).astype(np.float32)
    assert len(set(steps(feats, 1, 6))) == 24


def test_select_batch_passes_the_labelled_images():
    f = np.random.default_rng(3).normal(size=(50, 4)).astype(np.float32)
    a = sc.select_batch("kcenter", f[10:], 4, 0, labeled_features=f[:10])[0]
    assert a.tolist() == sc.run_kcenter_greedy(f[10:], 4, 0, f[:10])[0].tolist() != sc.select_batch("kcenter", f[10:], 4, 0)[0].tolist()


def test_frozen_label_sets_and_replay():
    S, L = ns.load_split(ns.SPLIT), ck.load_labels()
    pool, test = (sorted(i for i, r in S.items() if r["split"] == s) for s in ("pool", "test"))
    assert set(L) == {(s, k) for s in ck.SOURCES for k in range(10, 22)}
    assert all(set(a + b) <= set(pool) and (len(a), len(b)) == ml.split_counts(100) for a, b in L.values())
    assert ck.replay("random", 10, pool, test) == L[("random", 10)]
    assert len(ck.jobs(ck.SEEDS, ck.BUDGETS)) == 108
    assert ck.overlap(L, 100)["kcenter"] > 80 > 30 > ck.overlap(L, 100)["smile"]


def test_large_validation_set_is_shared_and_never_labelled():
    S, L, v = ns.load_split(ns.SPLIT), ck.load_labels(), ck.load_large_val()
    assert v == ck.pick_large_val(S, L) and len(set(v)) == len(v) == 300 and all(S[i]["split"] == "pool" for i in v)
    assert not set(v) & set().union(*(set(a + b) for a, b in L.values()))
    classes = [ck.size_class(S[i]["gt_px_crop"]) for i in v]
    pool = [ck.size_class(r["gt_px_crop"]) for r in S.values() if r["split"] == "pool"]
    assert all(abs(classes.count(c) / 300 - pool.count(c) / len(pool)) < .003 for c in set(pool))


# ------------------------------------------------------------------ training: tiny images, real label ids
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """64 px images and a split file that fits them: real pool ids, 30 real test ids."""
    d = tmp_path_factory.mktemp("data")
    X, Y = np.random.default_rng(0).normal(130, 5, (4591, 64, 64)).clip(0, 255).astype(np.uint8), np.zeros((4591, 64, 64), np.uint8)
    for i in range(4591):
        r = 2 + i % 9
        Y[i, 30 - r:30 + r, 30 - r:30 + r] = 1
    X[Y > 0] = 30
    np.save(d / "images_u8.npy", X); np.save(d / "masks_u8.npy", Y)
    test = [i for i, r in ns.load_split(ns.SPLIT).items() if r["split"] == "test"][:30]
    with open(d / "split.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("id split gt_px gt_px_crop grey_over10 max_pool_sim".split())
        for i, r in ns.load_split(ns.SPLIT).items():
            w.writerow([i, "pool" if r["split"] == "pool" else "test" if i in test else "unused", int(Y[i].sum()), int(Y[i].sum()), 0, ""])
    return d


def run(*a, code=0):
    r = subprocess.run([sys.executable, f"{KB}/ckpt_kcenter.py", *map(str, a)], capture_output=True, text=True)
    assert (r.returncode == 0) == (code == 0), r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout + r.stderr


SIZE = ["--arch", "builtin", "--epochs", "3", "--lr_decay", "1", "--max_samples_per_epoch", "96", "--num_workers", "0",
        "--seeds", "10", "--budgets", "24"]


@pytest.fixture(scope="module")
def trained(tiny, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    log = run("train", "--data", tiny, "--split_csv", tiny / "split.csv", "--out_root", out, *SIZE)
    assert "F1" not in log and "f1" not in log                                                      # no score in the log
    return out


def test_train_check_and_resume(tiny, trained, tmp_path):
    common = ["--split_csv", tiny / "split.csv", *SIZE]
    assert "3 of 3 models valid" in run("check", "--out_root", trained, *common)
    assert not any(f.endswith(".tmp") for _, _, fs in os.walk(trained) for f in fs)
    # copy with one damaged model: the two good ones are carried over, only the third is trained again, with the same result
    src, dst = tmp_path / "src", tmp_path / "dst"
    shutil.copytree(trained, src)
    p = src / "per_image" / "kcenter_rs10_b024_best.csv"
    p.write_text(p.read_text().replace("24,", "25,", 1))
    log = run("resume", "--source_root", src, "--out_root", dst, *common)
    assert "2 finished models carried over" in log and "kcenter_rs10_b024 is not carried over" in log
    assert "1 not trained yet" in run("check", "--out_root", dst, *common)
    log = run("train", "--data", tiny, "--out_root", dst, *common)
    assert log.count("===") == 1 and "=== [3/3] kcenter_rs10_b024" in log
    J = [json.load(open(d / "per_image" / "kcenter_rs10_b024.json")) for d in (trained, dst)]
    assert J[0]["pred_md5"] == J[1]["pred_md5"] and J[0]["loss_curve"] == J[1]["loss_curve"]
    assert "stats" not in run("stats", "--out_root", dst, "--newsplit", tmp_path, *common, code=1).split("no summary")[0][-20:]
    assert os.listdir(dst / "stats") == ["check.json"]
    # damaged or missing weights are not carried over; an invalid model in the output folder stops the run instead of being skipped
    shutil.copy(trained / "per_image" / p.name, p)
    (src / "ckpt" / "kcenter_rs10_b024_best.pth").write_bytes(b"")
    (src / "ckpt" / "smile_rs10_b024_last.pth").unlink()
    log = run("resume", "--source_root", src, "--out_root", tmp_path / "new", *common)
    assert "1 finished models carried over" in log and log.count("weights are missing or damaged") == 2
    (dst / "per_image" / p.name).unlink()
    for cmd in (["train", "--data", tiny], ["resume", "--source_root", trained]):
        assert "a file is missing" in run(*cmd, "--out_root", dst, *common, code=1)
    other = [*common[:2], *(x if x != "3" else "2" for x in SIZE)]
    assert "wrong training recipe" in run("train", "--data", tiny, "--out_root", trained, *other, code=1)


def test_check_refuses_changed_records(tiny, trained, tmp_path):
    S, L = ns.load_split(tiny / "split.csv"), ck.load_labels()
    want = dict(arch="builtin", epochs=3, lr_decay="1", patches_per_epoch=96)
    shutil.copytree(trained, tmp_path / "o")
    p = tmp_path / "o" / "per_image" / "smile_rs10_b024.json"
    J = json.loads(p.read_text())

    def why(want=want, **kw):
        p.write_text(json.dumps(dict(J, **kw)))
        return ck.problem(str(tmp_path / "o"), "smile", 10, 24, S, L, want)[0]
    assert why() is None
    assert "recipe" in why(want=ck.REAL) and "label ids" in why(train_ids=J["val_ids"]) and "another model" in why(seed=11)
    assert "extra validation" in why(large_val_md5="x") and "loss" in why(large_curve=[.1, .1, float("nan")])
    assert "best epoch" in why(large_epoch=J["large_epoch"] % 3 + 1)
    assert "loss" in why(loss_curve=[[.1, float("nan")]] * 3) and "best epoch" in why(best_epoch=J["best_epoch"] % 3 + 1)
    assert "changed" in why(csv_md5=dict.fromkeys(ck.WEIGHTS, "x")) and "changed" in why(pred_md5=dict.fromkeys(ck.WEIGHTS, "x"))
    c = tmp_path / "o" / "per_image" / "smile_rs10_b024_best.csv"
    P = list(csv.DictReader(open(c, newline=""))); P[3]["tp_a50"] = int(P[3]["tp_a50"]) + 1          # wrong score, right checksum
    with open(c, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    assert "stored predictions" in why(csv_md5=dict(J["csv_md5"], best=mv.file_md5(c)))
    c.unlink()
    assert why() == "missing"


def test_unpack_both_layouts_and_sizes():
    m = np.random.default_rng(0).random((4, 5, 7)) > .5                     # 35 pixels per image: not a multiple of 8
    rows, flat = np.packbits(m.reshape(4, -1), axis=1), np.packbits(m)
    assert rows.size != flat.size and (ck.unpack(rows, m.shape) == m).all() and (ck.unpack(flat, m.shape) == m).all()
    extra = np.concatenate([rows, np.zeros((4, 1), np.uint8)], axis=1)
    assert ck.unpack(extra, m.shape) is None and ck.unpack(rows[:, :-1], m.shape) is None and ck.unpack(flat[:-1], m.shape) is None
    for shape in ((0, 5, 7), (4, 0, 7), (4, 5, 0), (4, -5, -7), (4, 35)):
        assert ck.unpack(rows, shape) is None and ck.unpack(np.empty((4, 0), np.uint8), shape) is None


def test_check_refuses_predictions_of_another_shape(tiny, trained, tmp_path):
    """The checksums are written again, so only the shape check can find these."""
    S, L = ns.load_split(tiny / "split.csv"), ck.load_labels()
    want = dict(arch="builtin", epochs=3, lr_decay="1", patches_per_epoch=96)
    out = tmp_path / "o"
    shutil.copytree(trained, out)
    z, p = out / "preds" / "smile_rs10_b024.npz", out / "per_image" / "smile_rs10_b024.json"
    with np.load(z) as Z:
        D = dict(Z)
    J = json.loads(p.read_text())

    def why(**kw):
        E = dict(D, **kw)
        np.savez(z, **E)
        p.write_text(json.dumps(dict(J, pred_md5={w: mv.pack_md5(E[w]) for w in ck.WEIGHTS})))
        return ck.problem(str(out), "smile", 10, 24, S, L, want)[0]
    n, h, w = map(int, D["shape"])
    assert why() is None
    assert "stated shape" in why(best=np.concatenate([D["best"], np.zeros((n, 1), np.uint8)], axis=1))
    for shape in ([n, 0, w], [n, h, 0], [n, h * w], [0, h, w]):
        assert "does not match the test images" in why(shape=np.array(shape))


def test_best_out_changes_nothing_and_is_the_best_epoch(tiny):
    """last weights = a training without best_out; best weights = a training with use_best_checkpoint; the extra validation set
    changes neither, and with the patches of the small set it chooses the same epoch."""
    from types import SimpleNamespace
    import torch
    import al_pipeline as alp
    tr, va = mv.label_ids(ck.load_labels(), "random", 10, 24)

    def go(best_out=None, extra_val=None, **kw):
        cfg = alp.Config(arch="builtin", run_seed=10, max_epochs=3, lr_decay_epochs=(1,), patience=99, max_samples_per_epoch=96,
                         num_workers=0, **{"use_best_checkpoint": False, **kw})
        m, info = alp.train_unet(cfg, SimpleNamespace(train_ids=tr, val_ids=va), 5, str(tiny / "images_u8.npy"),
                                 str(tiny / "masks_u8.npy"), torch.device("cpu"), best_out=best_out, extra_val=extra_val)
        return {k: v.clone() for k, v in m.state_dict().items()}, info
    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
    out = {}
    last, info = go(out)
    assert same(last, go()[0]) and same(out["state"], go(use_best_checkpoint=True)[0])
    assert info["best_epoch"] == ck.best_epoch_of([v for _, v in info["loss_curve"]]) and "state" not in info
    ds = alp.PatchDataset(str(tiny / "images_u8.npy"), str(tiny / "masks_u8.npy"), va, 200, 128, False, .5, 42)     # = the small set
    extra = {}
    again, info2 = go(extra, tuple(torch.stack(v) for v in zip(*(ds[i] for i in range(len(ds))))))
    assert same(last, again) and info2["loss_curve"] == info["loss_curve"] and same(extra["state"], out["state"])
    assert np.allclose(extra["extra_curve"], [v for _, v in info["loss_curve"]]) and same(extra["extra_state"], out["state"])
    json.dumps(info)


def test_best_epoch_rule_needs_an_improvement_over_the_tolerance():
    assert ck.best_epoch_of([.5, .49995, .4, .45]) == 3
    assert ck.best_epoch_of([.5, .49995]) == 1


# ------------------------------------------------------------------ analysis by hand
def fake(S, frac):
    """frac = share of the defect that is found, for the small and for the other images; no false pixels."""
    out = []
    for i, r in S.items():
        if r["split"] == "test":
            g = r["gt_px_crop"]; t = round(g * frac[0 if 0 < g <= 300 else 1])
            f = mv.f1(t, 0, g - t)
            out.append(dict(id=i, gt_px=g, pred_px_a0=t, tp_a0=t, f1_a0=f, pred_px_a50=t, tp_a50=t, f1_a50=f))
    return out


def test_analysis_finds_a_reversal_and_leaves_no_change_alone():
    S = ns.load_split(ns.SPLIT)
    share = {(s, "large"): .6 for s in ck.SOURCES} | {("random", "last"): .8, ("random", "best"): .7, ("smile", "last"): .7, ("smile", "best"): .8,
             ("kcenter", "last"): .5, ("kcenter", "best"): .5}
    R = {f: {k: fake(S, (f + k / 1000, .9)) for k in ck.SEEDS} for f in set(share.values())}
    M = {(s, k, b): {w: R[share[(s, w)]][k] for w in ck.WEIGHTS} for s, k, b in ck.jobs(ck.SEEDS, ck.BUDGETS)}
    res = ck.analyse(M, S)
    d = 2 * .8 / 1.8 - 2 * .7 / 1.7                                                                 # F1 = 2t / (1 + t)
    c = res["change"]["small_f1"]
    assert abs(c["mean"]["mean"] - 2 * d) < .01 and c["mean"]["wins"] == 12 and c["holm_p"] < .01
    assert res["conclusion_differs"]["small_f1"] and abs(res["best_minus_last"]["random"]["small_f1"]["mean"]["mean"] + d) < .01
    assert res["best_minus_last"]["kcenter"]["small_f1"]["mean"]["mean"] == 0
    assert res["kcenter"]["kcenter - random"]["small_f1"]["last"]["mean"]["mean"] < -.15
    assert abs(res["change_large"]["small_f1"]["mean"]["mean"] - d) < .01 and "holm_p" not in res["change_large"]["small_f1"]
    M = {k: dict.fromkeys(ck.WEIGHTS, v["last"]) for k, v in M.items()}
    res = ck.analyse(M, S)
    assert not any(res["conclusion_differs"].values()) and res["change"]["iou"]["holm_p"] == 1.0
    assert json.dumps(res).count("wilcoxon_p") == 2                                                 # only the two planned tests


def test_summary_end_to_end(tmp_path):
    S, L = ns.load_split(ns.SPLIT), ck.load_labels()
    R = {k: fake(S, (.7 + k / 1000, .9)) for k in ck.SEEDS}
    other = fake(S, (.8, .9))                                                                       # small F1 about 0.06 higher than seed 10
    M = {(s, k, b): {w: R[k] for w in ck.WEIGHTS} for s, k, b in ck.jobs(ck.SEEDS, ck.BUDGETS)}
    d = tmp_path / "eval" / "per_image"; d.mkdir(parents=True)
    for s in ("smile", "random"):
        for k in ck.SEEDS:
            for b, r in ((24, "05"), (50, "08"), (100, "10")):
                P = [dict(run=f"{s}_rs{k}", budget=b, **x) for x in (R[k] if (s, k, b) != ("smile", 10, 24) else other)]
                with open(d / f"{s}_rs{k}_r{r}.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    repro = ck.reproduction(M, S, str(tmp_path))
    assert len(repro) == 72 and sum(x["identical_images"] == 1000 for x in repro) == 71
    res = {"ign|50 (main)": ck.analyse(M, S), "ign|0 (no 50 px filter)": ck.analyse(M, S, a=0)}
    md = ck.report(res, repro, {str(b): ck.overlap(L, b) for b in ck.BUDGETS}, {str(b): ck.composition(L, S, b) for b in ck.BUDGETS},
                   {"random 24": dict(best=[3, 5], large=[4, 9], mean_distance=2.5)})
    assert "Models off by more than 0.01: smile_rs10_b024." in md
    assert "| small_f1 | best validation |" in md and "differs between the two weights: none." in md
    for block in md.split("\n\n"):                                                                  # every table has equal columns
        t = [x.count("|") for x in block.split("\n") if x.startswith("|")]
        assert len(set(t)) <= 1, block[:300]
    assert "share 19.9 of 24 and 85.0 of 100" in md
    res["ign|0 (no 50 px filter)"]["conclusion_differs"]["small_f1"] = True
    assert "differs between the two weights: small_f1." in ck.report(res, repro, {str(b): ck.overlap(L, b) for b in ck.BUDGETS}, {}, {})
    # a finished score file with an impossible count is refused
    f = d / "smile_rs10_r05.csv"
    P = list(csv.DictReader(open(f, newline=""))); P[0]["tp_a50"] = int(P[0]["gt_px"]) + 1
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    with pytest.raises(ValueError, match="impossible"):
        ck.reproduction(M, S, str(tmp_path))


def test_kcenter_batch_of_zero_is_empty():
    x = np.random.default_rng(0).normal(size=(6, 3))
    for b in (0, -1):
        for lab in (None, x[:2]):
            assert len(sc.run_kcenter_greedy(x, b, 0, lab)[0]) == 0
