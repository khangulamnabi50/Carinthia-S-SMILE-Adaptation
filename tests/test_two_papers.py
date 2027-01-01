"""CPU tests for the Paper 1 / Paper 2 code. Run: python -m pytest tests -q   (needs torch, torchvision, sklearn, smp)"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB = os.path.join(REPO, "experiments", "kaggle_benchmark")
sys.path[:0] = [KB, os.path.join(REPO, "src"), os.path.join(REPO, "baselines")]
import make_labelsets as ml  # noqa: E402
import model_vs_selection as mv  # noqa: E402
import model_vs_selection_stats as mvs  # noqa: E402
import newsplit_stats as ns  # noqa: E402
import sizeaware as sa  # noqa: E402
import sizeaware_stats as ss  # noqa: E402


# ------------------------------------------------------------------ selection
def test_size_estimate_finds_a_central_dark_blob():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(120, 4, (256, 256)), 0, 255).astype(np.uint8)
    assert sa.estimate_size(img) == [0]
    blob = img.copy(); blob[120:132, 120:132] = 20                 # 144 px
    assert 120 <= sa.estimate_size(blob)[0] <= 260
    edge = img.copy(); edge[2:14, 2:14] = 20                       # outside the central half
    assert sa.estimate_size(edge) == [0]


def test_quota_balances_and_respects_empty_bins():
    rng = np.random.default_rng(1)
    un = np.repeat(np.arange(8), [183, 174, 143, 340, 1113, 1188, 353, 97])
    lab = np.empty(0, int)
    for _ in range(12):
        q = sa.quota(un, lab, 4, rng)
        assert q.sum() == 4
        lab = np.concatenate([lab, np.repeat(np.arange(8), q)])
    assert np.bincount(lab, minlength=8).tolist() == [6] * 8
    q = sa.quota(np.array([3, 3, 5, 5, 5]), np.empty(0, int), 4, rng)
    assert q[3] == 2 and q[5] == 2


@pytest.mark.parametrize("arm", sa.SIZE_ARMS)
def test_select_is_deterministic_unique_and_follows_quota(arm):
    rng = np.random.default_rng(2)
    bins, feats = rng.integers(0, 4, 200), rng.normal(size=(200, 16)).astype(np.float32)
    a, ia = sa.select(arm, feats, 6, 77, bins, np.array([0, 1]))
    b, _ = sa.select(arm, feats, 6, 77, bins, np.array([0, 1]))
    assert np.array_equal(a, b) and len(set(a.tolist())) == 6
    assert np.array_equal(np.bincount(bins[a], minlength=8), ia["size_quota"])


def test_entropy_score_is_the_top_pixel_mean():
    import torch
    z = torch.full((2, 32, 32), 40.0); z[1, :5, :10] = 0.0         # 50 undecided pixels
    s = sa.top_mean_entropy(z).numpy()
    assert s[0] < 1e-6 and abs(s[1] - np.log(2)) < 1e-6
    assert sa.top_k_by_score([1, 3, 3, 0], 2).tolist() == [1, 2]


def test_committed_size_file_matches_split():
    b = sa.load_bins(os.path.join(REPO, "docs/results/sizeaware/size_proxy.csv"), 4591)
    pool = [i for i, r in ns.load_split(ns.SPLIT).items() if r["split"] == "pool"]
    assert np.bincount(b[pool]).tolist() == [183, 174, 143, 340, 1113, 1188, 353, 97]


# ------------------------------------------------------------------ label sets
def test_split_counts_replay_the_real_reveal():
    from smile_core import PoolState
    from bench import make_schedule
    st, rng = PoolState(np.arange(500), np.arange(500, 510)), np.random.default_rng(0)
    for _, k in make_schedule(ml.BUDGETS, ml.STEP):
        st.reveal(st.unlabeled[:k], 0.2, rng)
        if st.n_labeled in ml.BUDGETS:
            assert ml.split_counts(st.n_labeled) == (len(st.train_ids), len(st.val_ids))
    assert ml.split_counts(100) == (77, 23)


def test_committed_label_sets_are_pool_images():
    L, S = mv.load_labelsets(mv.LABELS), ns.load_split(ns.SPLIT)
    for tr, va in L.values():
        assert all(S[i]["split"] == "pool" for i in tr + va)


def test_make_labelsets_skips_a_run_with_an_open_budget(tmp_path):
    tr, va = mv.load_labelsets(mv.LABELS)[("random", 10)]
    hist = [dict(n_labeled=b, n_train=ml.split_counts(b)[0], n_val=ml.split_counts(b)[1]) for b in ml.BUDGETS]
    st = dict(train_ids=tr, val_ids=va, pool_ids=tr + va, test_ids=[], history=hist)
    d, out = tmp_path / "random_rs10", tmp_path / "l.csv"
    d.mkdir()
    for h, n in ((hist, 100), (hist[:-1], 0), (hist[:4] + hist[5:], 0)):
        (d / "state.json").write_text(json.dumps(dict(st, history=h)))
        run(f"{KB}/make_labelsets.py", "--runs", str(tmp_path), "--out", str(out))
        assert len(out.read_text().splitlines()) - 1 == n


# ------------------------------------------------------------------ model
def test_two_starts_differ_only_in_the_encoder(monkeypatch):
    torch = pytest.importorskip("torch"); pytest.importorskip("segmentation_models_pytorch")
    import torchvision
    import al_pipeline as alp
    from torchvision.models import ResNet18_Weights
    fake = torchvision.models.resnet18(weights=None).state_dict()      # offline stand-in for the ImageNet file
    monkeypatch.setattr(ResNet18_Weights, "get_state_dict", lambda self, **k: fake)
    sd = {}
    for a in ("resnet18unet_random", "resnet18unet_imagenet"):
        alp.seed_everything(5)
        m = alp.build_unet(alp.Config(arch=a)); sd[a] = {k: v.clone() for k, v in m.state_dict().items()}
        assert m(torch.rand(2, 1, 64, 64)).shape == (2, 1, 64, 64) and not m.prob_head
    r, i = sd.values()
    diff = {k for k in r if not torch.equal(r[k], i[k])}
    assert diff and all(".encoder." in k for k in diff)
    assert all(torch.equal(i["net.net.encoder." + k], v) for k, v in fake.items() if not k.startswith("fc."))


# ------------------------------------------------------------------ statistics on made-up scores with a known answer
def rows(S, name, budget, small, large=0.95):
    out = []
    for i, r in S.items():
        if r["split"] == "test":
            g = r["gt_px_crop"]
            tp = 0 if g == 0 else int(round(g * (small if ns.group(g) == "small" else large)))
            out.append(dict(run=name, budget=budget, id=i, gt_px=g, **{f"{q}_a{a}": tp for q in ("pred_px", "tp") for a in (0, 50)}))
    return out


def test_sizeaware_stats_sequence():
    S = ns.load_split(ns.SPLIT)
    pool = [i for i, r in S.items() if r["split"] == "pool"][:100]
    base = dict(random=.80, smile=.60, sizesmile=.75, sizequota=.80, entropy=.70)

    def make(level):
        return {(s, k): {b: dict(rows=rows(S, s, b, v + .001 * ((k * 7 + len(s)) % 5)), labelled=pool[:b]) for b in ns.BUDGETS}
                for s, v in level.items() for k in ns.SEEDS}
    r = ss.analyse(make(base), S)
    assert r["primary"]["P1"]["significant"] and r["primary"]["P1"]["guard"]["ok"]
    assert r["primary"]["P2"]["tested"] and not r["primary"]["P2"]["significant"]
    assert "shown" in ss.report(r)
    r = ss.analyse(make(dict(base, sizesmile=.55, sizequota=.90)), S)      # P1 fails -> P2 may not be claimed
    assert not r["primary"]["P1"]["significant"] and not r["primary"]["P2"]["tested"] and not r["primary"]["P2"]["significant"]


def test_contrasts_by_hand():
    T = np.zeros((4, 2, 12))                                   # cells: s_bce, s_dice, i_bce, i_dice; sources: random, smile
    T[:, 0] = np.array([.80, .82, .86, .90])[:, None]
    T[:, 1] = np.array([.60, .70, .80, .88])[:, None]
    c = {k: round(float(v[0]), 6) for k, v in mvs.contrasts(T).items()}
    assert c["M1"] == .19 and c["M2"] == .18 and c["start"] == .13 and c["loss"] == .06
    assert c["interaction"] == 0.0 and c["selection"] == .1 and c["model_minus_selection"] == .09


def test_mvs_check_refuses_incomplete_and_wrong_labels(tmp_path):
    S, L = ns.load_split(ns.SPLIT), mv.load_labelsets(mv.LABELS)
    d = tmp_path / "per_image"; d.mkdir()
    n = mv.key("scratch_bce", "random", 10, 24)
    P = rows(S, n, 24, .8)
    with open(d / f"{n}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    tr, va = mv.label_ids(L, "random", 10, 24)
    J = dict(train_ids=tr, val_ids=va, arch="resnet18unet_random", dice_weight=0.0, epochs=24, pred_md5="x",
             csv_md5=mv.file_md5(d / f"{n}.csv"))
    (d / f"{n}.json").write_text(json.dumps(J))
    bad, ok = mvs.check(str(tmp_path), L, S, allow_no_preds=True)
    assert list(ok) == [("scratch_bce", "random", 10, 24)] and len(bad) == 287
    (d / f"{n}.json").write_text(json.dumps(dict(J, train_ids=tr[::-1])))
    assert not mvs.check(str(tmp_path), L, S, allow_no_preds=True)[1]
    # an edited score file is refused
    good = (d / f"{n}.csv").read_bytes()
    (d / f"{n}.json").write_text(json.dumps(J))
    (d / f"{n}.csv").write_bytes(good.replace(b",1816\r\n", b",1810\r\n", 1))
    assert good != (d / f"{n}.csv").read_bytes() and not mvs.check(str(tmp_path), L, S, allow_no_preds=True)[1]
    (d / f"{n}.csv").write_bytes(good)
    # a label file that itself holds a test image is refused too
    t = min(i for i, r in S.items() if r["split"] == "test")
    L2 = {**L, ("random", 10): [[t if i == tr[0] else i for i in part] for part in L[("random", 10)]]}
    J["train_ids"] = [t] + tr[1:]
    assert mv.label_ids(L2, "random", 10, 24)[0] == J["train_ids"]
    (d / f"{n}.json").write_text(json.dumps(J))
    bad, ok = mvs.check(str(tmp_path), L2, S, allow_no_preds=True)
    assert not ok and any("outside the pool" in b for b in bad)


# ------------------------------------------------------------------ end to end on tiny random images (minutes on a CPU)
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    X, Y = rng.normal(130, 5, (4591, 64, 64)).clip(0, 255).astype(np.uint8), np.zeros((4591, 64, 64), np.uint8)
    for i in range(0, 4591):
        r = 2 + i % 9
        Y[i, 30 - r:30 + r, 30 - r:30 + r] = 1
    X[Y > 0] = 30
    np.save(d / "images_u8.npy", X); np.save(d / "masks_u8.npy", Y)
    return d


def run(*a):
    r = subprocess.run([sys.executable, *a], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_bench_new_arms_end_to_end_and_resume(tiny, tmp_path):
    split = tmp_path / "split.csv"
    split.write_text("id,split\n" + "".join(f"{i},{'test' if i >= 4571 else 'pool' if i < 400 else 'pool'}\n" for i in range(4591)))
    cmd = [f"{KB}/bench.py", "--data", str(tiny), "--out_root", str(tmp_path / "o"), "--split_csv", str(split), "--n_test", "20",
           "--proxy_csv", f"{REPO}/docs/results/sizeaware/size_proxy.csv", "--arch", "builtin", "--feature_weights", "none",
           "--epochs", "1", "--lr_decay", "", "--max_samples_per_epoch", "64", "--num_workers", "0", "--seeds", "10"]
    run(*cmd, "--strategies", "random,entropy,sizequota,sizesmile", "--budgets", "4,6")
    R = tmp_path / "o" / "runs"
    st = lambda s: json.load(open(R / f"{s}_rs10" / "state.json"))
    assert st("entropy")["train_ids"][:3] == st("random")["train_ids"][:3]      # first budget: same draw as Random
    z = np.load(R / "entropy_rs10" / "entropy_after_round00.npz")
    first4 = set(np.load(R / "entropy_rs10" / "selection_step000.npz")["selected_abs"].tolist())
    want = [int(i) for i in z["ids"][np.argsort(-z["scores"], kind="stable")] if int(i) not in first4][:2]
    assert np.load(R / "entropy_rs10" / "selection_step001.npz")["selected_abs"].tolist() == want
    out = run(*cmd, "--strategies", "entropy,sizequota", "--budgets", "4,6")
    assert out.count("-> skip") == 2


def test_model_vs_selection_end_to_end_and_resume(tiny, tmp_path):
    pytest.importorskip("segmentation_models_pytorch")
    w = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
    if not os.path.exists(w):
        pytest.skip("ImageNet weights not cached")
    cmd = [f"{KB}/model_vs_selection.py", "--data", str(tiny), "--out_root", str(tmp_path), "--seeds", "10", "--budgets", "24",
           "--epochs", "1", "--lr_decay", "", "--max_samples_per_epoch", "64", "--num_workers", "0"]
    run(*cmd)
    files = sorted(os.listdir(tmp_path / "per_image"))
    # 1 seed x 1 budget x 2 label sources x 4 cells = 8 models, each with one csv and one json
    assert len(files) == 16 and not any(f.endswith(".tmp") for f in files)
    J = json.load(open(tmp_path / "per_image" / f"{mv.key('imagenet_dicebce', 'smile', 10, 24)}.json"))
    assert (len(J["train_ids"]), len(J["val_ids"])) == ml.split_counts(24)
    z = np.load(tmp_path / "preds" / f"{mv.key('imagenet_dicebce', 'smile', 10, 24)}.npz")
    assert mv.pack_md5(z["packed"]) == J["pred_md5"]
    assert "===" not in run(*cmd)                                              # everything done -> nothing trained again


# ------------------------------------------------------------------ full supervision on the new split
def test_fullsup_newsplit_labels_and_anchor():
    import fullsup_newsplit as fs
    S = ns.load_split(ns.SPLIT)
    pool = {i for i, r in S.items() if r["split"] == "pool"}
    tr, va = fs.label_ids("atomai", 10, S)
    assert (len(tr), len(va)) == (2873, 718) and set(tr) | set(va) == pool and not set(tr) & set(va)
    assert fs.label_ids("atomai", 11, S)[0] != tr and fs.label_ids("imagenet_bce", 10, S) == (tr, va)
    a = fs.label_ids("anchor", 10, S)
    assert a == tuple(map(list, mv.label_ids(mv.load_labelsets(mv.LABELS), "random", 10, 100)))
    assert len(fs.jobs(list(fs.ARMS), fs.SEEDS)) == 6 * 3 + 1


def test_fullsup_newsplit_percent_by_hand(tmp_path):
    import fullsup_newsplit as fs
    S = ns.load_split(ns.SPLIT)
    M = {(a, k): rows(S, a, 3591, .9) for a, k in fs.jobs(list(fs.ARMS), fs.SEEDS)}
    d = tmp_path / "eval" / "per_image"; d.mkdir(parents=True)
    for s in ns.STRATS:
        for k in ns.SEEDS:
            for r, b in enumerate(ns.BUDGETS):
                P = rows(S, f"{s}_rs{k}", b, .5)
                with open(d / f"{s}_rs{k}_r{r:02d}.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    res, md = fs.summary(M, S, dict(newsplit=str(tmp_path), sizeaware="", mvs=""))
    p = res["percent"]["ign\\|50 (main)"]["atomai"]["random"][100]
    assert abs(p["small_f1"] - 100 * (1 / 1.5) / (1.8 / 1.9)) < .5 and abs(p["large_f1"] - 100) < 1e-9     # F1 = 2t / (1 + t)
    assert res["anchor"]["identical_images"] == 1000 - 80 + sum(          # small images differ unless rounding gives the same count
        round(r["gt_px_crop"] * .5) == round(r["gt_px_crop"] * .9) for r in S.values()
        if r["split"] == "test" and ns.group(r["gt_px_crop"]) == "small")
    assert "atomai_long4x" in md
    M.update({("atomai", k): rows(S, "atomai", 3591, 0, 0) for k in fs.SEEDS})                             # reference of zero
    res, md = fs.summary(M, S, dict(newsplit=str(tmp_path), sizeaware="", mvs=""))
    assert res["percent"]["ign\\|50 (main)"]["atomai"]["random"][100]["small_f1"] is None and "| n/a |" in md


def test_fullsup_newsplit_check_refuses_changed_files(tmp_path):
    import fullsup_newsplit as fs
    S = ns.load_split(ns.SPLIT)
    tr, va = fs.label_ids("atomai", 10, S)
    test = sorted(i for i, r in S.items() if r["split"] == "test")
    from postproc_eval import remove_small
    gt, pred = np.zeros((1000, 256, 254), bool), np.zeros((1000, 256, 256), bool)
    for n, i in enumerate(test):
        gt[n].reshape(-1)[:S[i]["gt_px_crop"]] = True
    pred[:, :3, :100] = True
    P = mv.score_rows("full_atomai_rs10", 3591, test, pred, gt, remove_small)
    for d in ("per_image", "preds"):
        (tmp_path / d).mkdir()
    p = tmp_path / "per_image" / "full_atomai_rs10"
    with open(f"{p}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    packed = np.packbits(pred.reshape(1000, -1), axis=1)
    np.savez(tmp_path / "preds" / "full_atomai_rs10.npz", packed=packed, shape=pred.shape, ids=test, gt=np.packbits(gt))
    J = dict(lr_decay=[8, 16], arch="atomai", dice_weight=0.0, patches_per_epoch=8192, epochs=24, train_ids=tr, val_ids=va, loss_curve=[[.1, .1]],
             csv_md5=mv.file_md5(f"{p}.csv"), pred_md5=mv.pack_md5(packed))

    def why(**kw):
        (tmp_path / "per_image" / "full_atomai_rs10.json").write_text(json.dumps(dict(J, **kw)))
        return fs.problem(str(tmp_path), "atomai", 10, S, 24, 1.0)[0]
    assert why() is None
    assert "epochs" in why(epochs=2) and "patches" in why(patches_per_epoch=512) and "label ids" in why(train_ids=va, val_ids=tr)
    assert "prediction" in why(pred_md5="x") and "loss" in why(loss_curve=[[float("nan"), .1]]) and "score file" in why(csv_md5="x")
    assert "learning-rate" in why(lr_decay=[1])
    P[3]["tp_a50"] += 1                                              # a wrong score with a correct file checksum
    with open(f"{p}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    assert "stored predictions" in why(csv_md5=mv.file_md5(f"{p}.csv"))
    # a failed check removes an earlier summary
    (tmp_path / "stats").mkdir(); (tmp_path / "stats" / "stats.json").write_text("{}")
    run(f"{KB}/fullsup_newsplit.py", "stats", "--out_root", str(tmp_path))
    assert os.listdir(tmp_path / "stats") == ["check.json"]


# ------------------------------------------------------------------ one-shot 6 x 4 selection, 24 labels
def _o64_models(S, small):
    import oneshot6x4 as o6
    M = {(a, k): rows(S, f"{a}_rs{k}", 24, small[a] + .01 * (k % 3)) for a in small for k in o6.SEEDS}
    M[("anchor", 10)] = M[("old", 10)] = M[("random", 10)]
    return M


def test_oneshot_label_sets():
    import oneshot6x4 as o6
    S, L = ns.load_split(ns.SPLIT), o6.load_labelsets()
    assert set(L) == {(a, k) for a in o6.ARMS for k in o6.SEEDS}
    assert all(S[i]["split"] == "pool" for tr, va in L.values() for i in tr + va)
    clusters = {}
    for r in csv.DictReader(open(o6.LABELS, newline="")):
        clusters.setdefault((r["arm"], r["seed"]), []).append(r["cluster"])
    assert all(sorted(c) == sorted("012345" * 4) for c in clusters.values())            # 6 clusters x 4 images
    assert len({tuple(sorted(tr + va)) for tr, va in L.values()}) == 24
    assert len(o6.jobs(o6.SEEDS)) == 25
    tr, va = o6.label_ids("anchor", 10, L)
    assert (tr, va) == tuple(map(list, mv.label_ids(mv.load_labelsets(mv.LABELS), "random", 10, 24)))


def test_oneshot_image_check():
    import oneshot6x4 as o6
    X = np.random.default_rng(0).integers(0, 256, (6, 256, 256), dtype=np.uint8)
    ref = o6.fingerprint(X)
    assert o6.images_differ(X, ref) is None and np.load(o6.PRINTS).shape == (4592, 16)
    noisy = X.copy(); noisy[0, ::50, ::50] ^= 1                                     # rounding differences are allowed
    assert o6.images_differ(noisy, ref) is None
    assert "order" in o6.images_differ(X[[1, 0, 2, 3, 4, 5]], ref) and "instead of" in o6.images_differ(X[:5], ref)
    edge = X.copy(); edge[:, :, 255] = np.minimum(edge[:, :, 255], 250) + 2
    assert "resizing" in o6.images_differ(edge, ref)


def test_oneshot_pick_maps_shuffled_rows_back(monkeypatch):
    import oneshot6x4 as o6
    x = np.arange(200, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32)
    seen = {}

    class Fake:
        def __init__(self, n_clusters, k, random_state):
            assert (n_clusters, k, random_state) == (6, 4, 7)

        def fit(self, e):
            seen["e"] = e
            return {c: np.arange(4 * c, 4 * c + 4) for c in range(6)}
    monkeypatch.setattr(o6, "embed", lambda arm, v, seed: v)
    got = o6.pick("raw6x4", x, 7, Fake)
    assert [j for j, _ in got] == seen["e"][:24, 0].astype(int).tolist() != list(range(24))
    tr, va = o6.split_roles([j for j, _ in got], 7)
    assert (len(tr), len(va)) == (18, 6) and set(tr) | set(va) == {j for j, _ in got}


def test_oneshot_contrasts_and_holm_by_hand():
    import oneshot6x4 as o6
    S = ns.load_split(ns.SPLIT)
    M = _o64_models(S, dict(raw6x4=.5, resnet6x4=.6, smile=.6, random=.7))
    res, md = o6.summary(M, S, o6.load_labelsets())
    C = res["variants"]["ign|50 (main)"]["contrasts"]
    d = C["raw6x4 - random"]["small_f1"]
    assert d["wins"] == 0 and d["mean"] < 0 and abs(d["wilcoxon_p"] - 2 / 4096) < 1e-12
    assert abs(d["holm_p"] - 6 * 2 / 4096) < 1e-12                                       # smallest of six p-values
    assert C["resnet6x4 - smile"]["small_f1"]["mean"] == 0 and C["resnet6x4 - smile"]["small_f1"]["holm_p"] == 1
    assert res["anchor"]["identical_images"] == 1000 and "raw6x4 - resnet6x4" in md
    assert not res["anchor"]["drift"] and "(!)" not in md
    M[("anchor", 10)] = rows(S, "anchor_rs10", 24, .5)                                    # far from the finished model
    res, md = o6.summary(M, S, o6.load_labelsets())
    assert res["anchor"]["drift"] and "| raw6x4 - random (!) |" in md and "| resnet6x4 - smile (!) |" in md
    assert "Warning" in md and "raw6x4 - resnet6x4 (!)" not in md


def test_oneshot_fixed_settings_are_the_ones_used_for_training():
    import al_pipeline as alp
    import oneshot6x4 as o6
    cfg = alp.Config(seed=42, patience=99, use_best_checkpoint=False)
    assert {k: getattr(cfg, k) for k in o6.FIXED} == o6.FIXED


def test_oneshot_reference_checks_labels_and_recipe(tmp_path):
    import oneshot6x4 as o6
    S, old = ns.load_split(ns.SPLIT), mv.load_labelsets(mv.LABELS)
    (tmp_path / "eval" / "per_image").mkdir(parents=True); (tmp_path / "runs" / "random_rs10").mkdir(parents=True)
    P = rows(S, "random_rs10", 24, .7)
    tr, va = old[("random", 10)]
    good = dict(state=dict(train_ids=list(tr), val_ids=list(va)),
                config=dict(arch="atomai", max_epochs=24, lr_decay_epochs=[8, 16], max_samples_per_epoch=8192, strategy="random", run_seed=10, **o6.FIXED),
                history=[dict(strategy="random", run_seed=10, n_train=18, n_val=6, epochs=24)] * (o6.ROUND + 1))

    def ref(run="random_rs10", **change):
        with open(tmp_path / "eval" / "per_image" / f"random_rs10_r{o6.ROUND:02d}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(dict(x, run=run) for x in P)
        for f, v in {**good, **change}.items():
            (tmp_path / "runs" / "random_rs10" / f"{f}.json").write_text(json.dumps(v))
        return o6.reference(str(tmp_path), "random", 10, S, old)
    assert len(ref()) == 1000
    for bad in (dict(run="random_rs11"), dict(state=dict(train_ids=list(tr)[::-1], val_ids=list(va))),
                dict(config=dict(good["config"], max_epochs=12)), dict(config=dict(good["config"], run_seed=11)),
                dict(config=dict(good["config"], fg_prob=0.0))):
        with pytest.raises(ValueError):
            ref(**bad)
    P[0]["tp_a50"] = P[0]["pred_px_a50"] + 1
    with pytest.raises(ValueError, match="impossible"):
        ref()


def test_oneshot_unpack_both_layouts_and_sizes():
    import oneshot6x4 as o6
    m = np.random.default_rng(0).random((4, 5, 7)) > .5                     # 35 pixels per image: not a multiple of 8
    rows, flat = np.packbits(m.reshape(4, -1), axis=1), np.packbits(m)
    assert rows.size != flat.size and (o6.unpack(rows, m.shape) == m).all() and (o6.unpack(flat, m.shape) == m).all()
    assert o6.unpack(rows[:, :-1], m.shape) is None and o6.unpack(flat[:-1], m.shape) is None
    for shape in ((0, 5, 7), (4, 0, 7), (4, 5, 0), (4, -5, -7)):
        assert o6.unpack(rows, shape) is None and o6.unpack(np.empty((4, 0), np.uint8), shape) is None


def test_oneshot_pick_refuses_repeats(monkeypatch):
    import oneshot6x4 as o6

    class Twice:
        def __init__(self, **kw): pass
        def fit(self, e): return {0: list(range(24)), 1: [0]}               # 25 picks, 24 different images
    monkeypatch.setattr(o6, "embed", lambda arm, x, seed: x)
    with pytest.raises(RuntimeError, match="25 picks, 24 different"):
        o6.pick("raw6x4", np.zeros((30, 2)), 10, Twice)


def test_oneshot_end_to_end_and_check(tiny, tmp_path):
    """Real training code on tiny images; the frozen split keeps its ids but gets the ground truth of the tiny masks."""
    import oneshot6x4 as o6
    Y = np.load(tiny / "masks_u8.npy")
    split, R = tmp_path / "split.csv", list(csv.DictReader(open(ns.SPLIT, newline="")))
    for r in R:
        r["gt_px"] = r["gt_px_crop"] = int(Y[int(r["id"])].sum())
    with open(split, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    out = tmp_path / "o"
    size = ["--split_csv", str(split), "--seeds", "10", "--arch", "builtin", "--epochs", "1", "--lr_decay", "", "--max_samples_per_epoch", "64"]
    log = run(f"{KB}/oneshot6x4.py", "train", "--data", str(tiny), "--out_root", str(out), "--num_workers", "0", *size)
    assert log.count("===") == 3 and "F1" not in log
    assert "3 of 3 models valid" in run(f"{KB}/oneshot6x4.py", "check", "--out_root", str(out), *size)
    chk = lambda: json.load(open(out / "stats" / "check.json"))
    assert chk()["all_valid"] and not chk()["full_run"]
    r = subprocess.run([sys.executable, f"{KB}/oneshot6x4.py", "stats", "--out_root", str(out), *size], capture_output=True, text=True)
    assert r.returncode and "no summary" in r.stderr and sorted(os.listdir(out / "stats")) == ["check.json"]
    # the order of the seeds does not matter for "full run"; a prediction file with an empty shape is refused
    a = argparse.Namespace(out_root=str(out), split_csv=str(split), seeds=",".join(map(str, o6.SEEDS[::-1])), arch="atomai", epochs=24,
                           lr_decay="8,16", max_samples_per_epoch=8192)
    o6.check(a)
    assert chk()["full_run"] and not chk()["all_valid"]
    z = out / "preds" / "raw6x4_rs10.npz"
    keep = z.read_bytes()
    with np.load(z) as Z:
        D = dict(Z)
    np.savez(z, **dict(D, shape=np.array([0, *D["shape"][1:]])))
    S0, L0 = ns.load_split(str(split)), o6.load_labelsets()
    assert "prediction file" in o6.problem(str(out), "raw6x4", 10, S0, L0, json.load(open(out / "per_image" / "raw6x4_rs10.json"))["recipe"])[0]
    np.savez(z, **dict(D, packed=D["packed"][:, :0], shape=np.array([D["shape"][0], 0, D["shape"][2]])))
    j0 = out / "per_image" / "raw6x4_rs10.json"
    was = j0.read_text()
    j0.write_text(json.dumps(dict(json.loads(was), pred_md5=mv.pack_md5(D["packed"][:, :0]))))       # the checksum alone would pass
    assert "its shape" in o6.problem(str(out), "raw6x4", 10, S0, L0, json.loads(was)["recipe"])[0]
    j0.write_text(was)
    # a file cut to 1 x 1 pixel per image that fits its own shape and checksum: refused by the scores, and by the size in the real recipe
    n = D["shape"][0]
    cut = dict(D, packed=D["packed"][:, :1], shape=np.array([n, 1, 1]), gt=np.zeros((n + 7) // 8, np.uint8))
    np.savez(z, **cut)
    for recipe, text in ((json.loads(was)["recipe"], "scores do not come"), (o6.REAL, "image size")):
        j0.write_text(json.dumps(dict(json.loads(was), pred_md5=mv.pack_md5(cut["packed"]), recipe=recipe, epochs=recipe["epochs"])))
        assert text in o6.problem(str(out), "raw6x4", 10, S0, L0, recipe)[0]
    # other masks than those of the dataset (same size) are refused in the real recipe
    big = np.zeros((n, 256 * 256 // 8), np.uint8)
    np.savez(z, **dict(D, packed=big, shape=np.array([n, 256, 256]), gt=np.zeros(n * 256 * 254 // 8, np.uint8)))
    j0.write_text(json.dumps(dict(json.loads(was), pred_md5=mv.pack_md5(big), recipe=o6.REAL, epochs=24)))
    assert "not the test set" in o6.problem(str(out), "raw6x4", 10, S0, L0, o6.REAL)[0]
    j0.write_text(was)
    np.savez(z, **dict(D, gt=D["gt"][:-1]))
    assert "ground truth" in o6.problem(str(out), "raw6x4", 10, S0, L0, json.load(open(out / "per_image" / "raw6x4_rs10.json"))["recipe"])[0]
    z.write_bytes(keep[:len(keep) // 2])
    assert "unreadable" in o6.problem(str(out), "raw6x4", 10, S0, L0, json.load(open(out / "per_image" / "raw6x4_rs10.json"))["recipe"])[0]
    z.write_bytes(keep)
    # a changed score, label set or recipe is refused
    S, L = ns.load_split(str(split)), o6.load_labelsets()
    want = json.load(open(out / "per_image" / "raw6x4_rs10.json"))["recipe"]
    why = lambda w=want: o6.problem(str(out), "raw6x4", 10, S, L, w)[0]
    assert why() is None and "recipe" in why(dict(want, epochs=2))
    p, j = out / "per_image" / "raw6x4_rs10.csv", out / "per_image" / "raw6x4_rs10.json"
    P, J = list(csv.DictReader(open(p, newline=""))), json.load(open(j))
    P[3]["tp_a0"] = int(P[3]["tp_a0"]) + 1
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    assert "score file" in why()
    j.write_text(json.dumps(dict(J, csv_md5=mv.file_md5(str(p)))))
    assert "stored predictions" in why()
    j.write_text(json.dumps(dict(J, csv_md5=mv.file_md5(str(p)), train_ids=J["val_ids"], val_ids=J["train_ids"])))
    assert "label ids" in why()
