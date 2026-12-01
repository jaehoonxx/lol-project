"""
TCI (Timeline Contribution Index) 파이프라인 v2
- data_process_sample.py 를 4개 라인(TOP, JUNGLE, MIDDLE, BOTTOM)으로 확장
- 피처: 상대 대비 "누적 격차" (골드, 경험치, CS, 딜량) 를 1분 ~ t분까지 사용
- 타겟: 경기 종료 시점 "분당" 골드 격차 + "분당" 딜량 격차 (각각 표준화 후 합산)
- t 를 5, 10, 15분으로 바꿔가며 각각 학습 -> TCI(x, t) : 몇 분만 봐도 최종 라인 성적을 알 수 있는가

사용법:
    python tci_pipeline.py --data_dir . --out_dir results
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score, accuracy_score
from sklearn.inspection import permutation_importance

# XGBoost 는 비교 대상에서 제외 (Ridge, Random Forest, MLP 3가지만 비교)

LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
STATS = ["gold", "xp", "cs", "dmg"]
FEAT_NAME = {"gold": "goldDiffCum", "xp": "xpDiffCum", "cs": "csDiffCum", "dmg": "dmgDiffCum"}

INPUT_MINS = [5, 10, 15]     # TCI(x, t) 의 t : 몇 분까지의 기록을 쓸지
MAX_MIN = max(INPUT_MINS)
MIN_DURATION = 1200          # 20분 미만 경기 제외
SEED = 42
TARGET_G = "goldDiffPerMin"  # 경기 종료 시점 분당 골드 격차
TARGET_D = "dmgDiffPerMin"   # 경기 종료 시점 분당 딜량 격차


# ---------------------------------------------------------------------------
# 1. 데이터 로딩 (timeline 은 하나씩 읽고 버려서 메모리 절약, matchId 로 짝 맞춤)
# ---------------------------------------------------------------------------
def _load_list(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return d if isinstance(d, list) else [d]


def lane_pids(match):
    """{(lane, side): [pid, ...]}  BOTTOM 은 ADC + UTILITY 두 명 (sample 의 teamPosition 방식)"""
    pos_map = {}
    for p in match["info"]["participants"]:
        side = "blue" if p["teamId"] == 100 else "red"
        pos = p.get("teamPosition", "")
        lane = "BOTTOM" if pos in ("BOTTOM", "UTILITY") else pos
        pos_map.setdefault((lane, side), []).append(p["participantId"])
    return pos_map


def load_match_summaries(data_dir):
    summaries = {}
    paths = sorted(glob.glob(os.path.join(data_dir, "**", "match_*.json"), recursive=True))
    for i, path in enumerate(paths, 1):
        for m in _load_list(path):
            parts = m["info"]["participants"]
            p0 = parts[0]
            summaries[m["metadata"]["matchId"]] = {
                "duration": m["info"]["gameDuration"],
                "blueWin": p0["win"] if p0["teamId"] == 100 else (not p0["win"]),
                "pos_map": lane_pids(m),
                # 경기 종료 시점 최종 기록 (타겟용)
                "final": {p["participantId"]: (p["goldEarned"], p["totalDamageDealtToChampions"])
                          for p in parts},
                # 소환사 분석용 (tci_player.py)
                "puuid": {p["participantId"]: p["puuid"] for p in parts},
            }
        if i % 100 == 0 or i == len(paths):
            print(f"[load] match 파일 {i}/{len(paths)}  (경기 {len(summaries)})")
    return summaries


def is_valid(s, timeline):
    if s["duration"] < MIN_DURATION:
        return False
    if len(timeline["info"]["frames"]) <= MAX_MIN:
        return False
    for lane in LANES:
        need = 2 if lane == "BOTTOM" else 1
        for side in ("blue", "red"):
            if len(s["pos_map"].get((lane, side), [])) != need:
                return False
    return True


def stat_sum(pf, pids, key):
    s = 0
    for pid in pids:
        f = pf[str(pid)]
        if key == "gold":
            s += f["totalGold"]
        elif key == "xp":
            s += f["xp"]
        elif key == "cs":
            s += f["minionsKilled"] + f["jungleMinionsKilled"]
        elif key == "dmg":
            s += f["damageStats"]["totalDamageDoneToChampions"]
    return s


# ---------------------------------------------------------------------------
# 2. 피처 + 타겟 추출 (블루 관점 1행 / 경기)
# ---------------------------------------------------------------------------
def extract_rows(data_dir):
    summaries = load_match_summaries(data_dir)
    rows = {lane: [] for lane in LANES}
    done, skipped, no_match = set(), 0, 0
    paths = sorted(glob.glob(os.path.join(data_dir, "**", "timeline_*.json"), recursive=True))

    for i, path in enumerate(paths, 1):
        for tl in _load_list(path):
            mid = tl["metadata"]["matchId"]
            if mid in done:
                continue
            if mid not in summaries:
                no_match += 1
                continue
            s = summaries[mid]
            done.add(mid)
            if not is_valid(s, tl):
                skipped += 1
                continue
            frames = tl["info"]["frames"]
            minutes = s["duration"] / 60
            for lane in LANES:
                blue, red = s["pos_map"][(lane, "blue")], s["pos_map"][(lane, "red")]
                row = {"matchId": mid, "blueWin": int(s["blueWin"]),
                       "bluePuuids": ",".join(s["puuid"][p] for p in blue),
                       "redPuuids": ",".join(s["puuid"][p] for p in red)}
                # 피처 : 1분 ~ MAX_MIN 분 누적 격차
                for t in range(1, MAX_MIN + 1):
                    pf = frames[t]["participantFrames"]
                    for key in STATS:
                        row[f"{FEAT_NAME[key]}_m{t:02d}"] = stat_sum(pf, blue, key) - stat_sum(pf, red, key)
                # 타겟 : 경기 종료 시점 분당 격차
                gb = sum(s["final"][p][0] for p in blue); gr = sum(s["final"][p][0] for p in red)
                db = sum(s["final"][p][1] for p in blue); dr = sum(s["final"][p][1] for p in red)
                row[TARGET_G] = (gb - gr) / minutes
                row[TARGET_D] = (db - dr) / minutes
                rows[lane].append(row)
        if i % 20 == 0 or i == len(paths):
            print(f"[extract] timeline 파일 {i}/{len(paths)}  (사용 {len(rows['TOP'])}경기)")

    print(f"[summary] match {len(summaries)}경기 / 짝 맞춘 경기 {len(done)} / "
          f"사용 {len(rows['TOP'])} / 제외 {skipped} / match 없는 timeline {no_match}")
    return {lane: pd.DataFrame(r) for lane, r in rows.items()}


def feature_cols(df, t):
    """1분 ~ t분까지의 피처 이름"""
    return [c for c in df.columns if "_m" in c and int(c[-2:]) <= t]


# ---------------------------------------------------------------------------
# 3. 타겟 : 표준화(z-score) 후 합산. 평균/표준편차는 학습 데이터에서만 계산
# ---------------------------------------------------------------------------
def make_target(train, test):
    mg, sg = train[TARGET_G].mean(), train[TARGET_G].std()
    md, sd = train[TARGET_D].mean(), train[TARGET_D].std()
    f = lambda df: (df[TARGET_G] - mg) / sg + (df[TARGET_D] - md) / sd
    return f(train).values, f(test).values


def validate_target(df):
    """타겟 값 하나로 승패를 얼마나 맞추는가 (5-Fold 로지스틱 회귀)"""
    g, d = df[TARGET_G], df[TARGET_D]
    comb = ((g - g.mean()) / g.std() + (d - d.mean()) / d.std()).values
    out = {}
    for name, x in [("gold", g.values), ("dmg", d.values), ("gold+dmg(z)", comb)]:
        X = StandardScaler().fit_transform(x.reshape(-1, 1))
        prob = cross_val_predict(LogisticRegression(), X, df["blueWin"], cv=5, method="predict_proba")[:, 1]
        out[name] = {"acc": accuracy_score(df["blueWin"], prob > 0.5),
                     "auc": roc_auc_score(df["blueWin"], prob)}
    return out


# ---------------------------------------------------------------------------
# 4. 모델
# ---------------------------------------------------------------------------
def get_models():
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                              n_jobs=-1, random_state=SEED),
        "MLP": make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                          early_stopping=True, max_iter=500, random_state=SEED)),
    }
    return models


def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MSE": mse, "RMSE": np.sqrt(mse),
            "MAE": mean_absolute_error(y_true, y_pred), "R2": r2_score(y_true, y_pred)}


def plot_importance(model, X_te, y_te, cols, lane, model_name, t, out_dir):
    pi = permutation_importance(model, X_te, y_te, n_repeats=3, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=cols)
    fig, ax = plt.subplots(figsize=(8, 4))
    for key in STATS:
        sub = imp[[c for c in cols if c.startswith(FEAT_NAME[key])]]
        ax.plot(range(1, len(sub) + 1), sub.values, marker="o", label=FEAT_NAME[key])
    ax.set_xlabel("minute")
    ax.set_ylabel("permutation importance (R2 drop)")
    ax.set_title(f"{lane} - {model_name} (input 1-{t} min)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"importance_{lane}.png"), dpi=150)
    plt.close(fig)


def plot_r2_by_minute(res, out_dir):
    """라인별로 t(5/10/15분)에 따라 최적 모델 R2 가 어떻게 오르는지"""
    best = res.loc[res.groupby(["lane", "t"])["MSE"].idxmin()]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lane in LANES:
        sub = best[best["lane"] == lane].sort_values("t")
        ax.plot(sub["t"], sub["R2"], marker="o", label=lane)
        for _, r in sub.iterrows():
            ax.annotate(f"{r['R2']:.2f}", (r["t"], r["R2"]), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xticks(INPUT_MINS)
    ax.set_xlabel("input minutes (t)")
    ax.set_ylabel("R2 (best model)")
    ax.set_title("TCI(x, t): how early can we tell the final lane result?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "r2_by_minute.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    lane_df = extract_rows(args.data_dir)
    all_results, target_check = [], []

    for lane in LANES:
        df = lane_df[lane]
        if len(df) < 10:
            print(f"[warn] {lane} 데이터 {len(df)}개 - 너무 적어서 건너뜀")
            continue
        print(f"\n===== {lane} : {len(df)} rows =====")

        for name, v in validate_target(df).items():
            target_check.append({"lane": lane, "target": name, **v})
            print(f"[target check] {name:12s} 승패 예측 acc={v['acc']:.3f}  auc={v['auc']:.3f}")

        tr, te = train_test_split(df, test_size=0.2, random_state=SEED)
        y_tr, y_te = make_target(tr, te)

        for t in INPUT_MINS:
            cols = feature_cols(df, t)
            X_tr, X_te = tr[cols].values, te[cols].values
            best = None
            for name, model in get_models().items():
                model.fit(X_tr, y_tr)
                m = evaluate(y_te, model.predict(X_te))
                all_results.append({"lane": lane, "t": t, "model": name, **m})
                print(f"  t={t:2d}분  {name:12s} MSE={m['MSE']:.4f} RMSE={m['RMSE']:.4f} R2={m['R2']:.4f}")
                if best is None or m["MSE"] < best[2]:
                    best = (name, model, m["MSE"])
            print(f"  --> t={t}분 best: {best[0]}")
            if t == MAX_MIN:
                plot_importance(best[1], X_te, y_te, cols, lane, best[0], t, args.out_dir)

    res = pd.DataFrame(all_results)
    res.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)
    pd.DataFrame(target_check).to_csv(os.path.join(args.out_dir, "target_check.csv"), index=False)
    if len(res):
        plot_r2_by_minute(res, args.out_dir)
    try:
        with open(os.path.join(args.out_dir, "metrics.md"), "w", encoding="utf-8") as f:
            f.write(res.to_markdown(index=False, floatfmt=".4f"))
    except ImportError:
        print("[warn] tabulate 미설치 -> metrics.md 생략")
    print(f"\n결과 저장: {args.out_dir}/")


if __name__ == "__main__":
    main()
