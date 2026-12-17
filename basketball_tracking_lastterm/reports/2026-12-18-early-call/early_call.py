"""LK による YOLO の前倒しの呼び出しは、なぜ効くのか（2026-12-18、決まりごとは PROTOCOL.md）。

前倒し（E）と定期（P）の YOLO の当たりを1つずつ抜き、bridge の補間で代わりがきいたかを比べる。
入力は 12/16 の流し直しの per_frame_{g,template}.csv だけ（映像は使わない）。
出力（既にあれば止まる）: results_20261218/early_call.json、early_call.md、early_frames.json（画像用のフレームの一覧）
"""
import csv, json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT.parent/"basketball_tracking_midterm"))
from src.lag_tracking import FixedLagBall  # noqa: E402
from src.common import center, valid_box  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"results_20261218"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります")
PF = LT/"reports/2026-12-16-bridge-sources/a02_replay_20261216"
sys.path.insert(0, str(LT/"reports/2026-12-14-gym/box_eval"))
import evaluate_boxes as EB  # noqa: E402

W, H, FPS = 1280, 720, 30.0
SEED, NPERM = 20261218, 10000
FB = FixedLagBall(FPS, W, H, lag_s=0.4, method="bridge", max_bridge_s=0.4)
GAP = FB.gap
assert GAP == 12 and FB.lag == 12 and FB.history == 12


def box(s):
    return [float(x) for x in s.replace(",", " ").split()] if s else None


def load(m):
    rows = list(csv.DictReader((PF/f"per_frame_{m}.csv").open(encoding="utf-8")))
    return [dict(f=int(r["frame_id"]), src=r["online_source"], ob=box(r["online_bbox"]), fsrc=r["final_source"], fb=box(r["final_bbox"]),
                 yolo=r["yolo_executed"] == "1") for r in rows]


def nodes_for(R, t, skip=None):
    return [(r["f"], r["ob"]) for r in R[max(0, t-GAP):t+GAP+1] if r["src"] in ("YOLO", "YOLO_low") and r["f"] != skip]


def bridge(R, t, skip=None):
    """lag_tracking.emit と同じ: 窓は [t-12, t+12]、補間できなければオンラインの位置。"""
    b = FB.interpolate(nodes_for(R, t, skip), t)
    return b


def why_none(R, t, skip):
    ns = nodes_for(R, t, skip)
    before = [n for n in ns if n[0] <= t and n[1] is not None]; after = [n for n in ns if n[0] >= t and n[1] is not None]
    if not before or not after:
        return "前か後ろに12フレーム以内の節が無い"
    a, b = before[-1], after[0]
    if b[0]-a[0] > GAP:
        return "前後の節の間が12フレームを超える"
    return "動きが大きすぎる・大きさが変わりすぎる"


def radius(b):
    return max(b[2]-b[0], b[3]-b[1])/2


user = EB.read_labels(LT/"reports/2026-12-14-gym/box_eval/labels_user.csv")
result, md, frames_out = {}, [], {}
for m in ("g", "template"):
    R = load(m)
    assert [r["f"] for r in R] == list(range(len(R)))
    # 1) bridge の再現の確かめ
    bad = rounding = 0
    for r in R:
        b = bridge(R, r["f"])
        b, src = (b, "G_bridge") if b is not None else (r["ob"], r["src"])
        if b is not None and not valid_box(b, W, H):
            b, src = None, "none"
        same = (b is None) == (r["fb"] is None) and (b is None or max(abs(x-y) for x, y in zip(b, r["fb"])) < 0.01) and src == r["fsrc"]
        edge = (not same and r["fb"] is None and b is not None and
                (min(b[0], b[1]) < 0.01 or b[2] > W-0.01 or b[3] > H-0.01))
        rounding += edge; bad += (not same) and not edge
    print(m, "bridge の再現と記録の違い:", bad, "/", len(R), "（画像の端の丸めの差", rounding, "）")
    if bad:
        sys.exit("再現が一致しないので止めます")
    # 2) 呼び出しの分け方
    calls = [r["f"] for r in R if r["yolo"]]
    groups = defaultdict(list); hits = Counter(); n_all = Counter()
    for a, k in zip(calls, calls[1:]):
        if R[k-1]["src"] == "none":
            continue
        g = "E" if k-a in (1, 2) else ("P" if k-a == 3 else None)
        if g is None:
            continue
        n_all[g] += 1
        if R[k]["src"] in ("YOLO", "YOLO_low"):
            hits[g] += 1; groups[g].append(k)
    # 3) 抜いたときの補間
    rec = {}
    for g, ks in groups.items():
        for k in ks:
            yb = R[k]["ob"]; b = bridge(R, k, skip=k)
            if b is not None and not valid_box(b, W, H):
                b = None
            if b is None:
                stratum = why_none(R, k, k); d = None
            else:
                ns = nodes_for(R, k, k)
                a = [n for n in ns if n[0] <= k][-1][0]; c = [n for n in ns if n[0] >= k][0][0]
                stratum = f"間隔{c-a}"; d = math.dist(center(b), center(yb))/radius(yb)
            miss = d is None or d > 1
            gt = None
            if k in user and user[k][0] == "visible":
                gt = dict(yolo_hit=EB.judge(tuple(yb), user[k][1])["hit"], interp_hit=EB.judge(tuple(b) if b else None, user[k][1])["hit"])
            rec[k] = dict(group=g, stratum=stratum, dist_r=None if d is None else round(d, 3), miss=miss, interp=b, yolo=yb, gt=gt)
    E = [k for k in rec if rec[k]["group"] == "E"]; P = [k for k in rec if rec[k]["group"] == "P"]
    eM = sum(rec[k]["miss"] for k in E); pM = sum(rec[k]["miss"] for k in P)
    # 主：層に分けた並べ替え検定
    strata = defaultdict(list)
    for k in rec:
        strata[rec[k]["stratum"]].append(k)
    def stat(lab):
        s = 0.
        for ks in strata.values():
            n = len(ks); nE = sum(lab[k] == "E" for k in ks); mi = sum(rec[k]["miss"] for k in ks)
            s += sum(rec[k]["miss"] for k in ks if lab[k] == "E") - nE*mi/n
        return s
    lab0 = {k: rec[k]["group"] for k in rec}; obs = stat(lab0)
    rng = random.Random(SEED); ge = 0
    for _ in range(NPERM):
        lab = {}
        for ks in strata.values():
            gs = [lab0[k] for k in ks]; rng.shuffle(gs); lab.update(zip(ks, gs))
        ge += abs(stat(lab)) >= abs(obs)-1e-9
    p_strat = (ge+1)/(NPERM+1)
    _, p_fisher = fisher_exact([[eM, len(E)-eM], [pM, len(P)-pM]])
    tab = []
    for s in sorted(strata, key=lambda s: (not s.startswith("間隔"), int(s[2:]) if s.startswith("間隔") else 0, s)):
        ks = strata[s]
        e = [k for k in ks if rec[k]["group"] == "E"]; p = [k for k in ks if rec[k]["group"] == "P"]
        tab.append(dict(stratum=s, E=len(e), E_miss=sum(rec[k]["miss"] for k in e), P=len(p), P_miss=sum(rec[k]["miss"] for k in p)))
    def q(v, x):
        v = sorted(v); return round(v[min(len(v)-1, int(x*(len(v)-1)+0.5))], 2) if v else None
    dist = {g: [rec[k]["dist_r"] for k in ks if rec[k]["dist_r"] is not None] for g, ks in (("E", E), ("P", P))}
    gtc = {g: Counter((rec[k]["gt"]["yolo_hit"], rec[k]["gt"]["interp_hit"]) for k in ks if rec[k]["gt"]) for g, ks in (("E", E), ("P", P))}
    result[m] = dict(bridge_reproduction_mismatch=bad, bridge_rounding_edge=rounding, yolo_calls=len(calls), tracking_calls=dict(n_all), tracking_hits=dict(hits),
                     E=len(E), E_miss=eM, P=len(P), P_miss=pM, p_stratified_perm=round(p_strat, 4), observed_excess_E=round(obs, 2),
                     p_fisher_unstratified=round(p_fisher, 4), strata=tab,
                     dist_median={g: q(v, .5) for g, v in dist.items()}, dist_p90={g: q(v, .9) for g, v in dist.items()},
                     gt_overlap={g: {f"yolo{int(a)}_interp{int(b)}": n for (a, b), n in c.items()} for g, c in gtc.items()})
    frames_out[m] = {str(k): v for k, v in rec.items()}
    r = result[m]
    md += [f"## {m}", "",
           f"- bridge の再現と記録の違い: {bad} / {len(R)} フレーム（ほかに画像の端の丸めの差 {rounding}）",
           f"- YOLO の回数 {len(calls)}。追跡中の呼び出し: 前倒し {n_all['E']}（当たり {hits['E']}）、定期 {n_all['P']}（当たり {hits['P']}）",
           f"- 抜いたら代わりがきかない: 前倒し {eM}/{len(E)}（{100*eM/len(E):.1f}%）、定期 {pM}/{len(P)}（{100*pM/len(P):.1f}%）",
           f"- 主：層に分けた並べ替え検定 p = {r['p_stratified_perm']}（前倒しの代わりがきかない数 − 期待値 = {r['observed_excess_E']}）",
           f"- 副：層に分けない Fisher p = {r['p_fisher_unstratified']}",
           f"- 補間できたときの距離（半径=1）: 中央値 前倒し {r['dist_median']['E']}・定期 {r['dist_median']['P']}、90% 点 前倒し {r['dist_p90']['E']}・定期 {r['dist_p90']['P']}",
           f"- 正解と重なるフレーム（YOLO の当たり, 補間の当たり）: {r['gt_overlap']}", "",
           "| 層 | 前倒し | うち代わりがきかない | 定期 | うち代わりがきかない |", "|---|---:|---:|---:|---:|"]
    md += [f"| {t['stratum']} | {t['E']} | {t['E_miss']} | {t['P']} | {t['P_miss']} |" for t in tab]
    md += [""]
    print("\n".join(md[-(len(tab)+12):]))

OUT.mkdir()
(OUT/"early_call.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT/"early_call.md").write_text("\n".join(md), encoding="utf-8")
(OUT/"early_frames.json").write_text(json.dumps(frames_out, ensure_ascii=False), encoding="utf-8")
print("書き出しました")
