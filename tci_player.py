"""
TCI 를 소환사에게 적용하는 분석
- 15분 TCI(예측값) = 라인전 실력
- 실제 최종 성적 - 15분 TCI = 후반 운영 실력 (예측보다 얼마나 더 잘했나)
- 소환사별로 평균을 내서 (1) 실력 지도, (2) 승률과의 관계를 본다

사용법 (tci_pipeline.py 와 같은 폴더에서):
    python tci_player.py --data_dir . --out_dir results
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_val_predict
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from tci_pipeline import extract_rows, feature_cols, LANES, TARGET_G, TARGET_D

T = 15               # 15분 TCI 사용
MIN_GAMES = 30       # 전체 분석: 경기 수가 너무 적은 소환사는 제외
MIN_GAMES_LANE = 20  # 라인별 분석: 그 라인에서 20경기 이상 한 소환사만


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--challengers", default="puuid_challengers.txt")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    lane_df = extract_rows(args.data_dir)
    recs = []
    for lane in LANES:
        df = lane_df[lane].reset_index(drop=True)
        g, d = df[TARGET_G], df[TARGET_D]
        y = ((g - g.mean()) / g.std() + (d - d.mean()) / d.std()).values
        X = df[feature_cols(df, T)].values
        # 5개로 나눠 돌아가며 예측 -> 모든 경기가 "학습에 안 쓴 모델"로 예측됨
        pred = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), X, y, cv=5)
        late = y - pred
        for i in range(len(df)):
            win = int(df.at[i, "blueWin"])
            for p in df.at[i, "bluePuuids"].split(","):
                recs.append((p, lane, pred[i], late[i], win))
            for p in df.at[i, "redPuuids"].split(","):   # 레드팀은 부호 반대
                recs.append((p, lane, -pred[i], -late[i], 1 - win))
        print(f"[player] {lane} 완료")

    games = pd.DataFrame(recs, columns=["puuid", "lane", "tci", "late", "win"])
    players = games.groupby("puuid").agg(
        games=("win", "size"), tci=("tci", "mean"), late=("late", "mean"),
        winrate=("win", "mean"), main_lane=("lane", lambda s: s.mode().iloc[0])).reset_index()

    chall = None
    if os.path.exists(args.challengers):
        with open(args.challengers, encoding="utf-8") as f:
            chall = set(f.read().split())
        players = players[players["puuid"].isin(chall)]
        print(f"[player] 챌린저 명단 적용: {len(players)}명")
    players = players[players["games"] >= MIN_GAMES].copy()
    print(f"[player] {MIN_GAMES}경기 이상 소환사: {len(players)}명")

    # ---- 결과 2: TCI 와 승률의 관계 ----
    r_tci = np.corrcoef(players["tci"], players["winrate"])[0, 1]
    r_late = np.corrcoef(players["late"], players["winrate"])[0, 1]
    r2_one = LinearRegression().fit(players[["tci"]], players["winrate"]).score(players[["tci"]], players["winrate"])
    r2_two = LinearRegression().fit(players[["tci", "late"]], players["winrate"]).score(players[["tci", "late"]], players["winrate"])
    players["tci_group"] = pd.qcut(players["tci"], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    players["late_group"] = pd.qcut(players["late"], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    wr_tci = players.groupby("tci_group", observed=True)["winrate"].mean()
    wr_late = players.groupby("late_group", observed=True)["winrate"].mean()

    print("\n===== 소환사 분석 결과 =====")
    print(f"라인전 TCI 와 승률의 상관계수: {r_tci:.3f}")
    print(f"후반 운영 과 승률의 상관계수: {r_late:.3f}")
    print(f"승률 설명력  라인전만: {r2_one:.3f}  /  라인전+후반: {r2_two:.3f}")
    print("라인전 TCI 4분위별 평균 승률:", {k: round(v, 3) for k, v in wr_tci.items()})
    print("후반 운영 4분위별 평균 승률:", {k: round(v, 3) for k, v in wr_late.items()})
    quad = {
        "lane+ late+": ((players.tci > 0) & (players.late > 0)),
        "lane+ late-": ((players.tci > 0) & (players.late <= 0)),
        "lane- late+": ((players.tci <= 0) & (players.late > 0)),
        "lane- late-": ((players.tci <= 0) & (players.late <= 0)),
    }
    print("사분면별 인원 / 평균 승률:")
    for k, m in quad.items():
        print(f"  {k}: {m.sum()}명 / {players.loc[m, 'winrate'].mean():.3f}")
    hidden = players[(players.tci >= players.tci.quantile(0.75)) & (players.winrate < players.winrate.median())]
    print(f"숨은 실력자 (라인전 상위 25% 인데 승률은 중간 아래): {len(hidden)}명")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, wr, title in [(axes[0], wr_tci, "Lane phase (15-min TCI)"), (axes[1], wr_late, "Late game (actual - TCI)")]:
        ax.bar(wr.index.astype(str), wr.values * 100, color=["#9CA3AF", "#9CA3AF", "#2F5D8A", "#C89B3C"])
        for i, v in enumerate(wr.values):
            ax.text(i, v * 100 + 0.3, f"{v*100:.1f}%", ha="center", fontsize=9)
        ax.set_title(title)
        ax.set_xlabel("player group (quartile)")
    axes[0].set_ylabel("average win rate (%)")
    lo = min(wr_tci.min(), wr_late.min()) * 100 - 3
    axes[0].set_ylim(max(lo, 0), max(wr_tci.max(), wr_late.max()) * 100 + 3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "player_winrate_by_group.png"), dpi=150)
    plt.close(fig)

    # ---- 결과 1: 소환사 실력 지도 ----
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(players["tci"], players["late"], c=players["winrate"] * 100,
                    cmap="coolwarm", s=18, alpha=0.8)
    ax.axhline(0, color="gray", lw=1)
    ax.axvline(0, color="gray", lw=1)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for (x, y, txt) in [(xl[1], yl[1], "Strong lane\nStrong late"), (xl[0], yl[1], "Weak lane\nStrong late"),
                        (xl[1], yl[0], "Strong lane\nWeak late"), (xl[0], yl[0], "Weak lane\nWeak late")]:
        ax.text(x * 0.95, y * 0.92, txt, ha="right" if x > 0 else "left",
                va="top" if y > 0 else "bottom", fontsize=9, color="dimgray")
    ax.set_xlabel("Lane phase skill (avg 15-min TCI)")
    ax.set_ylabel("Late game skill (avg actual - TCI)")
    ax.set_title(f"Player skill map ({len(players)} players, {MIN_GAMES}+ games)")
    fig.colorbar(sc, ax=ax, label="win rate (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "player_skill_map.png"), dpi=150)
    plt.close(fig)

    lane_analysis(games, chall, args.out_dir)

    out = players.copy()
    out["puuid"] = out["puuid"].str[:8]   # 개인정보 보호: 앞 8자리만
    out.sort_values("tci", ascending=False).to_csv(os.path.join(args.out_dir, "player_scores.csv"), index=False)
    print(f"\n결과 저장: {args.out_dir}/player_skill_map.png, player_winrate_by_group.png, player_scores.csv")


def lane_analysis(games, chall, out_dir):
    """라인별로 나눠서: 소환사 x 라인 단위로 평균 (그 라인에서 MIN_GAMES_LANE 경기 이상)"""
    pl = games.groupby(["puuid", "lane"]).agg(
        games=("win", "size"), tci=("tci", "mean"), late=("late", "mean"),
        winrate=("win", "mean")).reset_index()
    if chall is not None:
        pl = pl[pl["puuid"].isin(chall)]
    pl = pl[pl["games"] >= MIN_GAMES_LANE].copy()

    print("\n===== 라인별 소환사 분석 =====")
    vmin, vmax = pl["winrate"].quantile(0.02) * 100, pl["winrate"].quantile(0.98) * 100
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    fig2, axes2 = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, ax2, lane in zip(axes.flat, axes2.flat, LANES):
        d = pl[pl["lane"] == lane]
        if len(d) < 8:
            ax.set_title(f"{lane} (players too few: {len(d)})")
            print(f"[{lane}] 소환사 {len(d)}명 - 너무 적어 생략")
            continue
        r_tci = np.corrcoef(d["tci"], d["winrate"])[0, 1]
        r_late = np.corrcoef(d["late"], d["winrate"])[0, 1]
        r2_one = LinearRegression().fit(d[["tci"]], d["winrate"]).score(d[["tci"]], d["winrate"])
        r2_two = LinearRegression().fit(d[["tci", "late"]], d["winrate"]).score(d[["tci", "late"]], d["winrate"])
        q_tci = pd.qcut(d["tci"], 4, labels=False, duplicates="drop")
        q_late = pd.qcut(d["late"], 4, labels=False, duplicates="drop")
        wt = d.groupby(q_tci)["winrate"].mean()
        wl = d.groupby(q_late)["winrate"].mean()
        quad = {
            "lane+ late+": ((d.tci > 0) & (d.late > 0)), "lane+ late-": ((d.tci > 0) & (d.late <= 0)),
            "lane- late+": ((d.tci <= 0) & (d.late > 0)), "lane- late-": ((d.tci <= 0) & (d.late <= 0)),
        }
        print(f"[{lane}] 소환사 {len(d)}명")
        print(f"   상관계수  라인전-승률 {r_tci:.3f} / 후반-승률 {r_late:.3f}")
        print(f"   승률 설명력  라인전만 {r2_one:.3f} / 라인전+후반 {r2_two:.3f}")
        print(f"   라인전 하위25% {wt.iloc[0]:.3f} -> 상위25% {wt.iloc[-1]:.3f}  (차이 {wt.iloc[-1]-wt.iloc[0]:+.3f})")
        print(f"   후반   하위25% {wl.iloc[0]:.3f} -> 상위25% {wl.iloc[-1]:.3f}  (차이 {wl.iloc[-1]-wl.iloc[0]:+.3f})")
        print("   " + " / ".join(f"{k}: {m.sum()}명 {d.loc[m, 'winrate'].mean():.3f}" if m.sum() else f"{k}: 0명"
                                 for k, m in quad.items()))

        sc = ax.scatter(d["tci"], d["late"], c=d["winrate"] * 100, cmap="coolwarm",
                        vmin=vmin, vmax=vmax, s=22, alpha=0.85)
        ax.axhline(0, color="gray", lw=1)
        ax.axvline(0, color="gray", lw=1)
        ax.set_title(f"{lane}  ({len(d)} players)")
        ax.set_xlabel("Lane phase skill (avg 15-min TCI)")
        ax.set_ylabel("Late game skill (avg actual - TCI)")

        vals = [wt.iloc[0], wt.iloc[-1], wl.iloc[0], wl.iloc[-1]]
        names = ["Lane\nlow 25%", "Lane\ntop 25%", "Late\nlow 25%", "Late\ntop 25%"]
        ax2.bar(names, [v * 100 for v in vals], color=["#9CA3AF", "#C89B3C", "#9CA3AF", "#2F5D8A"])
        for i, v in enumerate(vals):
            ax2.text(i, v * 100 + 0.3, f"{v*100:.1f}%", ha="center", fontsize=9)
        ax2.set_title(f"{lane}  ({len(d)} players)")
        ax2.set_ylabel("average win rate (%)")
    fig.colorbar(sc, ax=axes.ravel().tolist(), label="win rate (%)")
    fig.suptitle(f"Player skill map by lane ({MIN_GAMES_LANE}+ games in that lane)")
    fig.savefig(os.path.join(out_dir, "player_skill_map_by_lane.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    lo = pl["winrate"].quantile(0.25) * 100 - 6
    for a in axes2.flat:
        a.set_ylim(bottom=max(lo, 0))
    fig2.suptitle("Win rate: bottom 25% vs top 25% (by lane)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "player_winrate_by_lane.png"), dpi=150)
    plt.close(fig2)
    out = pl.copy()
    out["puuid"] = out["puuid"].str[:8]
    out.to_csv(os.path.join(out_dir, "player_scores_by_lane.csv"), index=False)
    print(f"결과 저장: player_skill_map_by_lane.png, player_winrate_by_lane.png, player_scores_by_lane.csv")


if __name__ == "__main__":
    main()
