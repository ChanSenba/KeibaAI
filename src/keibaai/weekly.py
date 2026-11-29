"""毎週の流れ: 出走前に予想を残し、結果が出たら照合して回顧をまとめる。

予想は発走前の内容のまま predictions に保存し、結果が出たあとは書き換えない。
回顧は、予想と結果の差に加えて、レースごとの見解(race_review: 流れ・人気馬の敗因の候補と過去の傾向・予想の振り返り)を書く。
敗因は断定せず、データで確かめられる条件の変化と、同じ条件の人気馬の過去の成績を並べる。
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from . import flow_review, horse_review, race_review
from .gui import add_marks
from .marks import MARK_ORDER


PRED_COLS = ["race_id", "number", "saved_at", "date", "venue", "round", "race_name", "horse_name", "jockey",
             "win_odds", "popularity", "mark", "star", "conf_mark", "conf_version", "star_version", "margin", "n_runners",
             "p_win_ability", "p_win_market", "ev_ability", "ev_market", "after_result",
             "p_win_quality", "p_win_fit", "p_win_rotation", "p_win_human", "p_win_track", "p_win_pedigree", "p_win_training"]


FREEZE_HOUR = 9  # 開催日のこの時刻以降は、保存済みの予想を書き換えない(レースが始まってから変えないため)
LATE_DAYS = 7  # 予想を保存していないレースは、この日数までなら結果のあとでも保存できる(画面で予想したときと、自動の予想)


def _unstarted_today(conn: sqlite3.Connection, today: str, now: dt.datetime) -> set[str]:
    """開催当日のレースのうち、出馬表の発走時刻がまだ来ていないもの。発走時刻が分からないレースは含めない。"""
    out = set()
    for race_id, start in conn.execute("SELECT race_id, start_time FROM entry_races WHERE date = ?", (today,)):
        if not start:
            continue
        parts = str(start).split(":")  # 発走時刻は「9:55」のように時の桁がそろわないことがある
        try:
            starts_at = dt.datetime.combine(now.date(), dt.time(int(parts[0]), int(parts[1])))
        except (ValueError, IndexError):
            continue
        if now < starts_at:
            out.add(race_id)
    return out


def save_predictions(conn: sqlite3.Connection, table: pd.DataFrame, now: dt.datetime, late_ok: bool = False,
                     *, refresh_unstarted: bool = False) -> int:
    """印を付けて保存する。結果が出たレースと、凍結した予想は保存しない。保存した頭数を返す。

    予想は開催日の前日までと、当日の朝(FREEZE_HOUR 時前)なら、取り直したオッズで更新できる。
    late_ok なら、予想を保存していない直近 LATE_DAYS 日以内のレースは、結果が出たあとでも保存する
    (発走前に保存しそびれたレースも回顧できるように)。そのレースは after_result=1 にし、回顧で区別する。
    refresh_unstarted なら(画面で予想し直したとき)、開催当日のレースは発走前で結果も出ていなければ、
    FREEZE_HOUR 以降でも取り直した予想で更新する。更新するレースは、置き換える前の行を
    predictions_history に退避してからレース単位で入れ替える(出走取消になった馬の旧行を残さない)。
    発走時刻が分からないレースと、過去の開催日の予想は、refresh_unstarted でも書き換えない。
    """
    t = add_marks(table)
    t["saved_at"] = now.isoformat(timespec="seconds")
    t["date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    finished = {r[0] for r in conn.execute("SELECT race_id FROM races")}
    done = set(finished)
    if now.hour >= FREEZE_HOUR:
        today = now.date().isoformat()
        done |= {r[0] for r in conn.execute("SELECT race_id FROM predictions WHERE date <= ?", (today,))}
    done |= {r[0] for r in conn.execute("SELECT race_id FROM predictions WHERE date < ?", (now.date().isoformat(),))}
    keep = ~t["race_id"].isin(done)
    if late_ok:
        saved = {r[0] for r in conn.execute("SELECT race_id FROM predictions")}
        oldest = (now.date() - dt.timedelta(days=LATE_DAYS)).isoformat()
        keep |= ~t["race_id"].isin(saved) & (t["date"] >= oldest) & (t["date"] <= now.date().isoformat())
    replaced: set[str] = set()
    if refresh_unstarted:
        today = now.date().isoformat()
        open_races = _unstarted_today(conn, today, now) - finished
        keep |= t["race_id"].isin(open_races) & (t["date"] == today)
        replaced = open_races & {r[0] for r in conn.execute(
            "SELECT race_id FROM predictions WHERE date = ?", (today,))}
    t["after_result"] = t["race_id"].isin(finished).astype(int)
    t = t.reindex(columns=[*t.columns, *(c for c in PRED_COLS if c not in t)])  # 要素の列がない表(古い予想)でも保存する
    t = t[keep][PRED_COLS]
    t = t.astype(object).where(t.notna(), None)
    with conn:
        for race_id in sorted(replaced & set(t["race_id"])):
            conn.execute(
                f"INSERT INTO predictions_history ({','.join(PRED_COLS)},archived_at) "
                f"SELECT {','.join(PRED_COLS)},? FROM predictions WHERE race_id = ?",
                (now.isoformat(timespec="seconds"), race_id))
            conn.execute("DELETE FROM predictions WHERE race_id = ?", (race_id,))
        conn.executemany(
            f"INSERT OR REPLACE INTO predictions ({','.join(PRED_COLS)}) VALUES ({','.join('?' * len(PRED_COLS))})",
            t.itertuples(index=False, name=None))
    return len(t)


def saved_after_results(conn: sqlite3.Connection, date: str) -> int:
    """その日の予想のうち、結果が出たあとに保存したレースの数(列を足す前の保存は、開催日より後に保存したかで見る)。"""
    return conn.execute(
        "SELECT COUNT(DISTINCT race_id) FROM predictions WHERE date = ? AND "
        "(after_result = 1 OR (after_result IS NULL AND substr(saved_at, 1, 10) > date))", (date,)).fetchone()[0]


def auto_predict(conn: sqlite3.Connection, fetcher, today: dt.date, include_today: bool = False,
                 jv: tuple[str, str] | None = None, now: dt.datetime | None = None) -> dict[str, int]:
    """直近 LATE_DAYS 日の開催日で、予想を保存していないレースを、結果(確定オッズ)が出たあとに予想して保存する。

    発走前に予想しなかったレースも回顧と成績の推移に入れるため。学習に使うのはその日より前の結果だけ。
    保存した予想は after_result=1 になる。{日付: 保存した頭数} を返す(保存がなかった日は入れない)。
    """
    from . import jvlink
    from .cli import collect_day
    from .gui import predict_with_flow, save_prediction

    now = now or dt.datetime.now()
    last = today if include_today else today - dt.timedelta(days=1)
    first = today - dt.timedelta(days=LATE_DAYS)
    days = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM entry_races WHERE date BETWEEN ? AND ? AND race_id NOT IN "
        "(SELECT race_id FROM predictions) ORDER BY date", (first.isoformat(), last.isoformat()))]
    out = {}
    for d in days:
        day = dt.date.fromisoformat(d)
        if jv:
            jvlink.fetch_results(conn, day, day, jv[0], jv[1], today=today)
        else:
            collect_day(conn, fetcher, d.replace("-", ""))
        ready = conn.execute("SELECT COUNT(*) FROM entry_races e JOIN races r USING (race_id) WHERE e.date = ? AND "
                             "e.race_id NOT IN (SELECT race_id FROM predictions)", (d,)).fetchone()[0]
        if not ready:  # 結果がまだ
            continue
        table, flow = predict_with_flow(conn, day)
        table = table[table["race_id"].isin({r[0] for r in conn.execute("SELECT race_id FROM races WHERE date = ?", (d,))})]
        table = table.reset_index(drop=True)
        n = save_prediction(conn, table, flow, now=now)
        if n:
            out[d] = n
    return out


def _fetch_training(conn: sqlite3.Connection, fetcher, date: dt.date, jv: tuple[str, str] | None) -> None:
    """出走馬の調教を取る(JRA-VAN の調教タイム、netkeiba の追い切り評価)。取れなくても予想は作る。"""
    from . import jvlink
    from .training import fetch_entry_training

    steps = [("調教タイム(JRA-VAN)", lambda: jvlink.fetch_training(conn, jv[0], jv[1]))] if jv else []
    steps.append(("追い切り評価(netkeiba)", lambda: fetch_entry_training(conn, fetcher, date.isoformat())))
    for name, run in steps:
        try:
            print(f"{name}: {run()} 件")
        except Exception as e:
            print(f"{name}を取れませんでした: {e}")


def forecast_day(conn: sqlite3.Connection, fetcher, date: dt.date, now: dt.datetime | None = None,
                 jv: tuple[str, str] | None = None) -> int:
    """出馬表を取り直して予想を作り、保存する。出馬表がまだなら 0 を返す。jv=(書き出し先, 32bit Python) なら JRA-VAN から取る。"""
    from . import jvlink
    from .predict import fetch_entries, predict_day

    now = now or dt.datetime.now()
    n = (jvlink.fetch_entries(conn, date.isoformat(), True, jv[0], jv[1], now=now) if jv
         else fetch_entries(conn, fetcher, date.isoformat(), now=now))
    if n == 0:
        return 0
    _fetch_training(conn, fetcher, date, jv)
    if jv:  # ★・期待値のモデルが使う複勝・馬単・三連単のオッズと、ペーパートレード(paper.py)用の三連複。取れなくても、単勝だけのモデルで予想する
        try:
            print(f"券種のオッズ: {jvlink.snapshot_pool_odds(conn, date.isoformat(), now=now, raw_root=jv[0], python32=jv[1])} レース")
        except Exception as e:
            print(f"券種のオッズを取れませんでした: {e}")
    pred = predict_day(conn, date.isoformat())
    n = save_predictions(conn, pred, now)
    # 仕様 8-25 の追試: 保存と同じタイミングのスナップショットから、実際には買わない買い目を残す。
    # record_day は記録済みのレースを二度記録しないので、保存が0件の日や再実行でもそのまま呼べる
    try:
        from . import paper

        print(f"ペーパートレードの買い目: {paper.record_day(conn, date.isoformat())} 点")
    except Exception as e:
        print(f"ペーパートレードの買い目を残せませんでした: {e}")
    flow = pred.attrs.get("flow")
    if n and flow is not None:  # 今回保存した予想のレースだけ、展開予想も保存する
        saved = {r[0] for r in conn.execute("SELECT race_id FROM predictions WHERE saved_at = ?",
                                            (now.isoformat(timespec="seconds"),))}
        flow_review.save_forecast(conn, flow, saved, now)
    return n


def unreviewed_dates(conn: sqlite3.Connection, today: dt.date, reviews_dir: Path,
                     include_today: bool = False) -> list[str]:
    """予想があり、今日より前(include_today なら今日も含む)で、回顧のファイルがまだない日。"""
    last = today + dt.timedelta(days=1) if include_today else today
    days = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM predictions WHERE date < ? ORDER BY date", (last.isoformat(),))]
    return [d for d in days if not (reviews_dir / f"{d}.md").exists()]


@dataclass
class Review:
    date: str
    horses: pd.DataFrame  # 予想した馬ごと。結果(finish)付き
    races: pd.DataFrame  # レースごとのまとめ
    summary: dict
    marks: pd.DataFrame | None = None  # 印ごとの成績(mark_stats)
    reviews: dict | None = None  # レースごとの、馬ごとの向き・不向き(horse_reviews)
    views: dict | None = None  # レースごとの見解(race_review.race_view)
    next_runs: pd.DataFrame | None = None  # 前走の勝ち方・負け方ごとの次走の成績(race_review.next_run_table)
    full: dict | None = None  # レースごとの全頭の振り返り(horse_review.race_rows)
    conf: pd.DataFrame | None = None  # 本命感(◆)の成績(conf_stats)


def _review_horses(conn: sqlite3.Connection, where: str, params: tuple) -> pd.DataFrame:
    """保存した予想(predictions の where に合う行)と確定結果の照合。結果が出たレースだけ。"""
    pred = pd.read_sql_query(f"SELECT * FROM predictions WHERE {where}", conn, params=params)
    res = pd.read_sql_query(
        "SELECT race_id, number, finish, status, passing, last3f, horse_id, time_sec, popularity AS final_pop, win_odds AS final_odds "
        f"FROM results WHERE race_id IN (SELECT race_id FROM predictions WHERE {where})", conn, params=params)
    h = pred.merge(res, on=["race_id", "number"], how="left")
    h = h[h.groupby("race_id")["finish"].transform(lambda s: s.notna().any())].copy()  # 結果が出たレースだけ
    h["win"] = (h["finish"] == 1).astype(int)
    h["odds"] = h["final_odds"].fillna(h["win_odds"])  # 精算は確定オッズ。なければ予想時のもの
    return h


def review_day(conn: sqlite3.Connection, date: str, stake: int = 100, views: bool = True) -> Review:
    """date の予想と結果の照合。views=False ならレースごとの見解(少し時間がかかる)を作らない。"""
    h = _review_horses(conn, "date = ?", (date,))
    h["rank"] = h.groupby("race_id")["p_win_ability"].rank(ascending=False, method="first")
    flows = _flows(conn, list(h["race_id"].unique()))

    rows = []
    for rid, g in h.groupby("race_id", sort=False):
        top = g[g["mark"] == "◎"]
        top = top.iloc[0] if len(top) else g.sort_values("rank").iloc[0]
        win = g[g["win"] == 1]
        w = win.iloc[0] if len(win) else None
        top3 = set(g[g["finish"].between(1, 3)]["number"])
        marked = set(g[g["mark"].isin(["◎", "○", "▲"])]["number"])
        rows.append({
            "race_id": rid, "venue": g["venue"].iloc[0], "round": g["round"].iloc[0], "race_name": g["race_name"].iloc[0],
            "honmei": top["horse_name"], "honmei_finish": top["finish"], "honmei_win": int(top["win"]),
            "winner": None if w is None else w["horse_name"],
            "winner_rank": None if w is None else int(w["rank"]),
            "winner_p": None if w is None else w["p_win_ability"],
            "winner_odds": None if w is None else w["odds"],
            "top3_hit": len(top3 & marked), "marked": marked_finishes(g), **_flow_row(flows.get(rid)),
        })
    races = pd.DataFrame(rows)
    # 能力のみの期待値は人気薄を高く見すぎて、全頭の半分が1を超える。オッズ込みがあればそちらで数える
    ev = h[h["ev_market"].fillna(h["ev_ability"]) >= 1]
    star = h[h["star"] == "★"] if "star" in h else h.iloc[0:0]  # ★を保存し始める前の予想には列がない・NULL
    summary = {
        "races": len(races),
        "honmei_wins": int(races["honmei_win"].sum()) if len(races) else 0,
        "top3_hits": int(races["top3_hit"].sum()) if len(races) else 0,
        "honmei_roi": _roi(h[h["mark"] == "◎"], stake), "ev_bets": len(ev), "ev_wins": int(ev["win"].sum()),
        "ev_roi": _roi(ev, stake),
        "star_bets": len(star), "star_wins": int(star["win"].sum()), "star_roi": _roi(star, stake),
        "flow_races": int(races["adv_hit"].notna().sum()) if "adv_hit" in races else 0,
        "flow_adv_hits": int((races["adv_hit"] == True).sum()) if "adv_hit" in races else 0,  # noqa: E712
        "flow_pace_races": int(races["pace_hit"].notna().sum()) if "pace_hit" in races else 0,
        "flow_pace_hits": int((races["pace_hit"] == True).sum()) if "pace_hit" in races else 0,  # noqa: E712
    }
    out = {rid: race_review.race_view(conn, rid, g) for rid, g in h.groupby("race_id", sort=False)} if views else None
    nxt = race_review.next_run_table(race_review.next_run_rates(conn, date)) if views else None
    full = {rid: horse_review.race_rows(g, flows.get(rid)) for rid, g in h.groupby("race_id", sort=False)}
    return Review(date, h, races, summary, mark_stats(h), horse_reviews(conn, h, flows, date), out, nxt, full,
                  conf=conf_stats(h))


def _flows(conn: sqlite3.Connection, ids: list[str]) -> dict:
    """レースごとの (発走前の展開予想, 結果から出した実際の展開と枠の傾き, 馬番ごとの上がり3F順位)。予想がなければ前者は None。"""
    q = ",".join("?" * len(ids))
    runners = pd.read_sql_query(f"SELECT race_id, number, finish, passing, last3f FROM results WHERE race_id IN ({q})",
                                conn, params=ids)
    races = pd.read_sql_query(f"SELECT race_id, pace_first3f, pace_last3f, ground FROM races WHERE race_id IN ({q})", conn,
                              params=ids).set_index("race_id")
    fc = pd.read_sql_query(f"SELECT * FROM flow_forecast WHERE race_id IN ({q})", conn, params=ids).set_index("race_id")
    runners["l3f_rank"] = runners.groupby("race_id")["last3f"].rank(method="min")
    out = {}
    for rid, g in runners.groupby("race_id"):
        r = races.loc[rid] if rid in races.index else None
        a, b, ground = (None, None, None) if r is None else (r["pace_first3f"], r["pace_last3f"], r["ground"])
        out[rid] = (_forecast_row(fc.loc[rid]) if rid in fc.index else None, flow_review.race_flow(g, a, b, ground),
                    g.set_index("number")["l3f_rank"])
    return out


def _forecast_row(row: pd.Series) -> dict:
    """保存した展開予想の1行。DB の NULL は pandas で NaN になるので、「有利不利なし」(None) に戻す。"""
    f = row.to_dict()
    if f.get("advantage") not in flow_review.ADVANTAGE:
        f["advantage"] = None
    return f


def _past_runs(conn: sqlite3.Connection, h: pd.DataFrame, date: str) -> pd.DataFrame:
    """今日の出走馬の、これまでの出走(馬場状態・競馬場・芝ダ・距離・着順)。"""
    ids = [i for i in h["horse_id"].dropna().unique()]
    if not ids:
        return pd.DataFrame(columns=["horse_id", "ground", "venue", "course_type", "distance", "finish"])
    q = ",".join("?" * len(ids))
    return pd.read_sql_query(
        f"SELECT r.horse_id, c.ground, c.venue, c.course_type, c.distance, r.finish FROM results r "
        f"JOIN races c USING (race_id) WHERE r.horse_id IN ({q}) AND c.date < ? AND r.finish IS NOT NULL",
        conn, params=[*ids, date])


def _record(past: pd.DataFrame, mask: pd.Series) -> tuple[int, int]:
    g = past[mask]
    return len(g), int((g["finish"] <= 3).sum())


def horse_records(past: pd.DataFrame, horse_id, race: dict) -> dict:
    """1頭の、このレースと同じ条件での過去の (出走数, 3着内数)。馬場状態(良・道悪)・コース(同じ競馬場と芝ダ)・
    距離(同じ芝ダで±200m)。"""
    p = past[past["horse_id"] == horse_id]
    klass = flow_review.ground_class(race.get("ground"))
    dist = race.get("distance")
    same_type = p["course_type"] == race.get("course_type")
    return {
        "馬場": _record(p, p["ground"].map(flow_review.ground_class) == klass) if klass else None,
        "コース": _record(p, same_type & (p["venue"] == race.get("venue"))),
        "距離": _record(p, same_type & ((p["distance"] - dist).abs() <= 200)) if dist == dist and dist is not None else None,
    }


def horse_reviews(conn: sqlite3.Connection, h: pd.DataFrame, flows: dict, date: str) -> dict:
    """レースごとの見解。{race_id: {"track": 馬場と枠の傾き, "horses": [馬ごとの向き・不向き(馬番順)]}}"""
    past = _past_runs(conn, h, date)
    ids = list(h["race_id"].unique())
    q = ",".join("?" * len(ids))
    info = pd.read_sql_query(f"SELECT race_id, venue, course_type, distance, ground FROM races WHERE race_id IN ({q})",
                             conn, params=ids).set_index("race_id").to_dict("index")
    out = {}
    for rid, g in h.groupby("race_id", sort=False):
        if rid not in flows or g["finish"].isna().all():
            continue
        _, act, l3 = flows[rid]
        race = info.get(rid, {})
        g = g[g["finish"].notna() | g["status"].notna()]
        horses = []
        for _, x in g.sort_values("number").iterrows():  # 馬番順
            d = x.to_dict()
            d["l3f_rank"] = l3.get(int(x["number"]), float("nan"))
            horses.append(flow_review.horse_review(act, d, horse_records(past, x["horse_id"], race), race))
        out[rid] = {"track": flow_review.track_text(act), "horses": horses}
    return out


def mark_stats(h: pd.DataFrame) -> pd.DataFrame:
    """印ごとの頭数・1着・3着内と、勝率・連対率・3着内率(馬券内率)・単勝回収率。取消・除外(着順のない馬)は数えない。"""
    def row(m: str, g: pd.DataFrame) -> dict:
        n, win, top3 = len(g), int((g["finish"] == 1).sum()), int(g["finish"].between(1, 3).sum())
        return {"mark": m, "n": n, "wins": win, "top3": top3, "win_rate": win / n,
                "top2_rate": float(g["finish"].between(1, 2).mean()), "top3_rate": top3 / n,
                "roi": _roi(g, 100) / 100}

    rows = [row(m, g) for m in MARK_ORDER if not (g := h[(h["mark"] == m) & h["finish"].notna()]).empty]
    if "star" in h:  # ★は mark とは別の列。印ごとの成績にも並べて出す(保存し始める前の予想にはない)
        g = h[(h["star"] == "★") & h["finish"].notna()]
        if not g.empty:
            rows.append(row("★", g))
    return pd.DataFrame(rows, columns=["mark", "n", "wins", "top3", "win_rate", "top2_rate", "top3_rate", "roi"])


def conf_stats(h: pd.DataFrame) -> pd.DataFrame:
    """本命感(◆)の成績。◆の馬と、比べるための◎全体・◆のない◎について、的中率・連対率・複勝率(3着内率)と
    見込みの勝率(発走前に出していた能力のみの勝率の平均)を出す。取消・除外(着順のない馬)は数えない。

    ◆を付け始める前の予想(conf_mark の列がない・NULL ばかり)では、◎全体の行だけ出す。
    """
    cols = ["group", "n", "wins", "top2", "top3", "win_rate", "top2_rate", "top3_rate", "p_mean"]
    if h.empty or "mark" not in h or "finish" not in h:
        return pd.DataFrame(columns=cols)
    ran = h[h["finish"].notna()]
    conf = ran["conf_mark"].fillna("") if "conf_mark" in ran else pd.Series("", index=ran.index)

    def row(name: str, g: pd.DataFrame) -> dict:
        return {"group": name, "n": len(g), "wins": int((g["finish"] == 1).sum()),
                "top2": int(g["finish"].between(1, 2).sum()), "top3": int(g["finish"].between(1, 3).sum()),
                "win_rate": float((g["finish"] == 1).mean()), "top2_rate": float(g["finish"].between(1, 2).mean()),
                "top3_rate": float(g["finish"].between(1, 3).mean()), "p_mean": float(g["p_win_ability"].mean())}

    rows = []
    honmei = ran[ran["mark"] == "◎"]
    confed = ran[conf == "◆"]
    if not confed.empty:
        rows.append(row("◆", confed))
    if not honmei.empty:
        rows.append(row("◎全体", honmei))
    if not confed.empty:  # index に依存しないよう、マスクで選ぶ(連結した表でも頭数が膨らまない)
        plain = ran[(ran["mark"] == "◎") & (conf != "◆")]
        if not plain.empty:
            rows.append(row("◎(◆なし)", plain))
    return pd.DataFrame(rows, columns=cols)


def live_marks(conn: sqlite3.Connection, since: str | None = None) -> pd.DataFrame:
    """保存した予想の全期間(since 以後)の、印ごとの成績(mark_stats)と races(レース数)。

    p_mean は発走前に出していた能力のみの勝率の平均。win_rate と比べると、印の馬の見込みが実際より高いか低いかが分かる。
    """
    # 結果が出てから保存した予想は数えない(saved_after_results と同じ見分け方)
    where = ("date >= ? AND NOT (after_result = 1 OR (after_result IS NULL AND substr(saved_at, 1, 10) > date))")
    saved = conn.execute(f"SELECT COUNT(*) FROM predictions WHERE {where}", (since or "",)).fetchone()[0]
    h = _review_horses(conn, where, (since or "",)) if saved else pd.DataFrame()
    if h.empty:
        out = pd.DataFrame(columns=["mark", "n", "wins", "top3", "win_rate", "top2_rate", "top3_rate", "roi", "p_mean"])
        out.attrs["conf"] = conf_stats(h)
        return out
    out = mark_stats(h)
    ran = h[h["finish"].notna()]
    p = {m: ran.loc[ran["mark"] == m, "p_win_ability"].mean() for m in MARK_ORDER}
    if "star" in ran:
        p["★"] = ran.loc[ran["star"] == "★", "p_win_ability"].mean()
    out["p_mean"] = out["mark"].map(p).astype(float)
    out.attrs["races"] = int(h["race_id"].nunique())
    out.attrs["conf"] = conf_stats(h)  # 本命感(◆)の成績は attrs に載せる(成績ページで別枠に出す)
    return out


def _flow_row(pair) -> dict:
    """races の1行に付ける、展開の予想と実際、当たったか(予想がなければ None)。"""
    if pair is None:
        return {"flow": "", "track": "", "forecast": "", "pace_hit": None, "adv_hit": None}
    fc, act, _ = pair
    return {"flow": flow_review.flow_text(act), "track": flow_review.track_text(act), "forecast": "" if fc is None else flow_review.forecast_text(fc),
            "pace_hit": None if fc is None or "不明" in (fc["pace"], act["pace"]) else fc["pace"] == act["pace"],
            "adv_hit": None if fc is None else fc["advantage"] == act["advantage"]}


def finish_text(finish, status=None) -> str:
    """着順の表示。着順がなければ取消・除外などの理由(なければ —)。"""
    if finish == finish and finish is not None:
        return f"{int(finish)}着"
    return status if isinstance(status, str) and status else "—"


def marked_finishes(g: pd.DataFrame) -> str:
    """1レースの、印をつけた馬の着順。「◎馬1 2着 / ○馬2 1着 …」"""
    order = {m: i for i, m in enumerate(MARK_ORDER)}
    g = g[g["mark"].isin(order)].assign(_o=lambda d: d["mark"].map(order)).sort_values(["_o", "number"])
    return " / ".join(f"{x['mark']}{x['horse_name']} {finish_text(x['finish'], x.get('status'))}" for _, x in g.iterrows())


def _roi(bets: pd.DataFrame, stake: int) -> float:
    return float(bets["win"].mul(bets["odds"].fillna(0)).sum() / len(bets) * 100) if len(bets) else float("nan")


def _pct(x: float) -> str:
    return "—" if x != x else f"{x:.0f}%"


def render_markdown(r: Review) -> str:
    s = r.summary
    out = [f"# {r.date} 回顧", "",
           f"- 予想したレース: {s['races']}",
           f"- ◎が1着: {s['honmei_wins']}レース" + (f"({s['honmei_wins'] / s['races']:.0%})" if s["races"] else "")
           + f" / ◎の単勝回収率 {_pct(s['honmei_roi'])}",
           f"- ◎○▲のうち3着以内に入った頭数(のべ): {s['top3_hits']}(最大 {3 * s['races']})",
           f"- 期待値≧1 の馬: {s['ev_bets']}頭を買って{s['ev_wins']}頭が勝ち、単勝回収率 {_pct(s['ev_roi'])}",
           f"- ★の馬: {s['star_bets']}頭を買って{s['star_wins']}頭が勝ち、単勝回収率 {_pct(s['star_roi'])}", "",
           "回収率は確定オッズで計算。予想は発走前に保存したものです。", ""]
    if s["flow_races"]:
        out[-2:-2] = [f"- 展開の予想: 前後の有利不利が{s['flow_adv_hits']}/{s['flow_races']}レース的中"
                      + (f"、ペースが{s['flow_pace_hits']}/{s['flow_pace_races']}レース的中" if s["flow_pace_races"] else "")]
    if r.marks is not None and len(r.marks):
        out += ["## 印ごとの成績", "", "| 印 | 頭数 | 1着 | 3着内 | 3着内率 |", "|---|---|---|---|---|"]
        out += [f"| {x['mark']} | {x['n']} | {x['wins']} | {x['top3']} | {x['top3_rate']:.0%} |"
                for _, x in r.marks.iterrows()]
    if r.conf is not None and len(r.conf):
        out += ["", "## 本命感(◆)の成績", "",
                "◆は◎のうち能力のみの勝率が基準以上の馬(モデルの自信)。◎全体・◆のない◎と比べて、的中率がどれだけ上がるかを見る。",
                "", "| 区分 | 頭数 | 1着 | 勝率 | 連対率 | 複勝率 | 見込みの勝率 |", "|---|---|---|---|---|---|---|"]
        out += [f"| {x['group']} | {x['n']} | {x['wins']} | {x['win_rate']:.0%} | {x['top2_rate']:.0%} | "
                f"{x['top3_rate']:.0%} | {x['p_mean']:.0%} |" for _, x in r.conf.iterrows()]
    if r.next_runs is not None and len(r.next_runs):
        out += ["", "## 前走の勝ち方・負け方ごとの次走の成績(2019年〜)", "",
                "実績÷見込み は、次走の勝ち数 ÷ 次走の単勝オッズから出した見込みの勝ち数。1.0 から離れていれば市場が見落としている。", "",
                "| 前走の印 | 次走の頭数 | 勝ち | 見込み | 実績÷見込み | 95%の幅 |", "|---|---|---|---|---|---|"]
        out += [f"| {x['前走の印']} | {x['次走の頭数']:,} | {x['勝ち']:,} | {x['見込み']:,.1f} | {x['実績÷見込み']:.3f} | ±{x['95%の幅']:.3f} |"
                for _, x in r.next_runs.iterrows()]
    if r.marks is not None and len(r.marks):
        out += ["", "## レースごと", ""]
    for _, x in r.races.sort_values(["venue", "round"]).iterrows():
        fin = "—" if x["honmei_finish"] != x["honmei_finish"] else f"{int(x['honmei_finish'])}着"
        line = f"- **{x['venue']}{int(x['round'])}R {x['race_name']}**: ◎{x['honmei']}は{fin}。"
        if pd.notna(x["winner_rank"]):
            line += (f"勝ち馬は{x['winner']}(予想{int(x['winner_rank'])}位・勝率{x['winner_p']:.0%}"
                     f"・単勝{x['winner_odds']:.1f}倍)。")
            if x["winner_rank"] >= 5:
                line += " ← 予想の下位から勝った。"
        out.append(line)
        if x.get("marked"):
            out.append(f"  - 印の着順: {x['marked']}")
        view = (r.views or {}).get(x["race_id"])
        if view:
            out += race_review.view_markdown(view)
        if x.get("flow"):
            mark = lambda h: "" if h is None or h != h else "(的中)" if h else "(外れ)"
            if x["forecast"]:
                out.append(f"  - 展開の予想: {x['forecast']}")
            out.append(f"  - 実際の展開: {x['flow']}" + (f" ← 有利不利{mark(x['adv_hit'])}" if x["forecast"] else ""))
            rv = (r.reviews or {}).get(x["race_id"])
            if rv:
                out.append(f"  - 馬場・枠: {x['track']}")
                for t in rv["horses"]:
                    if t["mark"]:  # 印のある馬だけ。全頭は画面の回顧で見られる
                        out.append(f"    - {t['mark']}{t['name']}({t['sub']}): "
                                   + " / ".join(f"{f['name']}{f['grade']}" for f in t["rows"]))
        out += horse_review.markdown_lines((r.full or {}).get(x["race_id"]))
    return "\n".join(out) + "\n"


def run_weekly(conn: sqlite3.Connection, fetcher, today: dt.date, reviews_dir: str | Path,
               now: dt.datetime | None = None, jv: tuple[str, str] | None = None,
               after_races: bool = False, evals_dir: str | Path | None = None, auto: bool = True) -> dict:
    """毎週の処理。何度実行しても、済んだ分は飛ばす(木〜金と月曜の両方に同じ命令を登録できる)。

    jv=(書き出し先, 32bit Python) なら、成績と出馬表を JRA-VAN から取る(なければ netkeiba)。
    after_races=True は最終レース後の実行用(日曜の夜): 今日の分も回顧し、今週末の予想は作らず、
    evals_dir があれば学習・評価の結果も書く。
    auto なら先に、直近の開催で予想を保存していないレースを、結果のあとで予想して保存する(auto_predict)。
    """
    from . import jvlink
    from .cli import collect_day

    now = now or dt.datetime.now()
    reviews_dir = Path(reviews_dir)
    reviews_dir.mkdir(parents=True, exist_ok=True)
    out = {"reviewed": [], "forecast": {}, "evaluated": None, "auto": {}}
    db_file = next((f for _, name, f in conn.execute("PRAGMA database_list") if name == "main"), "")
    if db_file:  # 要素の記録がない古い予想に、予想の保存から要素の勝率を入れる(全頭の回顧用)
        try:
            horse_review.backfill_factors(conn, Path(db_file).parent / "model_cache")
        except Exception as e:
            print(f"要素の埋め戻しを飛ばしました: {e}")
    if auto:
        out["auto"] = auto_predict(conn, fetcher, today, include_today=after_races, jv=jv, now=now)
        for d in out["auto"]:  # 回顧を書き直す(足したレースを入れる)
            (reviews_dir / f"{d}.md").unlink(missing_ok=True)
    for d in unreviewed_dates(conn, today, reviews_dir, include_today=after_races):
        if jv:
            day = dt.date.fromisoformat(d)
            jvlink.fetch_results(conn, day, day, jv[0], jv[1], today=today)
        else:
            collect_day(conn, fetcher, d.replace("-", ""))
        r = review_day(conn, d)
        if r.summary["races"]:  # 結果がまだなら、次回に回す
            (reviews_dir / f"{d}.md").write_text(render_markdown(r), encoding="utf-8")
            out["reviewed"].append(d)
            try:
                save_live_daily(conn, d, r.summary)  # 成績ページ用に、その日の集計も保存する(画面で計算し直さない)
            except Exception as e:
                print(f"実運用の集計の保存を飛ばしました: {e}")
    if after_races:
        if evals_dir is not None:
            out["evaluated"] = str(write_evaluation(conn, today, evals_dir))
        return out
    for d in _upcoming_weekend(today):
        out["forecast"][d.isoformat()] = forecast_day(conn, fetcher, d, now, jv)
    return out


EVAL_YEARS = 1  # 評価期間: 今日からさかのぼる年数(それ以前で学習する)


LIVE_DAILY_VERSION = 1  # live_daily(日ごとの実運用の集計)の出し方の版。review_day の summary の出し方を変えたら上げる

LIVE_TREND_COLUMNS = ["日付", "レース数", "◎1着", "◎単勝回収率(%)", "期待値≧1の頭数", "期待値≧1の回収率(%)",
                      "★の頭数", "★単勝回収率(%)"]


def settled_races_by_date(conn: sqlite3.Connection) -> dict[str, int]:
    """予想があり、結果(着順)が出たレースの日ごとの数。

    保存済みの集計が新しいかどうかの判定と、画面の成績のキャッシュのキーに使う。
    オッズの取得では変わらない(予想と結果の表だけを見る)。
    数え方は review_day の summary["races"] と同じにする(結果のあとに保存した予想は数えない)。
    """
    return {d: n for d, n in conn.execute(
        "SELECT p.date, COUNT(DISTINCT p.race_id) FROM predictions p "
        "JOIN results r ON r.race_id = p.race_id AND r.number = p.number AND r.finish IS NOT NULL "
        "WHERE p.date IS NOT NULL AND COALESCE(p.after_result, 0) = 0 GROUP BY p.date")}


def _live_daily_row(date: str, s: dict) -> dict:
    """review_day の summary を、live_trend の1行(と live_daily の1行)の形にする。

    SQLite にそのまま渡せるよう、数は int / float にそろえる(summary には numpy の数も混じる)。
    """
    return {"日付": date, "レース数": int(s["races"]), "◎1着": int(s["honmei_wins"]),
            "◎単勝回収率(%)": float(s["honmei_roi"]),
            "期待値≧1の頭数": int(s["ev_bets"]), "期待値≧1の回収率(%)": float(s["ev_roi"]),
            "★の頭数": int(s["star_bets"]), "★単勝回収率(%)": float(s["star_roi"])}


def _live_daily_for(conn: sqlite3.Connection, date: str) -> dict | None:
    """その日の集計を計算する。結果がまだ(集計できるレースがない)なら None。"""
    s = review_day(conn, date, views=False).summary
    return _live_daily_row(date, s) if s["races"] else None


def _store_live_daily(conn: sqlite3.Connection, row: dict) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO live_daily (date, version, races, honmei_wins, honmei_roi, ev_bets, ev_roi,"
            " star_bets, star_roi, saved_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (row["日付"], LIVE_DAILY_VERSION, row["レース数"], row["◎1着"], row["◎単勝回収率(%)"],
             row["期待値≧1の頭数"], row["期待値≧1の回収率(%)"], row["★の頭数"], row["★単勝回収率(%)"],
             dt.datetime.now().isoformat(timespec="seconds")))


def save_live_daily(conn: sqlite3.Connection, date: str, summary: dict | None = None) -> bool:
    """その日の実運用の集計を live_daily に保存する。結果がまだなら保存せず False を返す。

    summary を渡すとその値で保存する(weekly が回顧を作ったときは、計算し直さない)。
    """
    row = _live_daily_row(date, summary) if summary is not None else _live_daily_for(conn, date)
    if row is None or not row["レース数"]:
        return False
    _store_live_daily(conn, row)
    return True


def _stored_live_daily(conn: sqlite3.Connection) -> dict[str, dict]:
    """保存済みの日ごとの集計(今の版のものだけ)。{日付: live_trend の1行}。"""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_daily'").fetchone():
        return {}  # live_daily のない接続(作りかけの DB など)では、保存なしとして扱う
    nan = float("nan")
    out = {}
    for d, races, wins, hroi, evb, evroi, stb, stroi in conn.execute(
            "SELECT date, races, honmei_wins, honmei_roi, ev_bets, ev_roi, star_bets, star_roi"
            " FROM live_daily WHERE version = ?", (LIVE_DAILY_VERSION,)):
        out[d] = {"日付": d, "レース数": races, "◎1着": wins,
                  "◎単勝回収率(%)": hroi if hroi is not None else nan,
                  "期待値≧1の頭数": evb, "期待値≧1の回収率(%)": evroi if evroi is not None else nan,
                  "★の頭数": stb, "★単勝回収率(%)": stroi if stroi is not None else nan}
    return out


def live_trend(conn: sqlite3.Connection) -> pd.DataFrame:
    """回顧した日ごとの、実運用の成績(発走前に保存した予想と確定結果の照合)。

    確定した日の分は live_daily に保存してあり、そちらを読む。保存がない日と、
    あとから結果が増えた日(確定したレース数が保存と違う日)だけ、その日の分を計算して保存し直す。
    保存に失敗しても(読み取り専用の接続・ロック中など)、表示は計算した値で続ける。
    """
    stored = _stored_live_daily(conn)
    rows = []
    for date, races in sorted(settled_races_by_date(conn).items()):
        row = stored.get(date)
        if row is None or row["レース数"] != races:
            row = _live_daily_for(conn, date)
            if row is not None:
                try:
                    _store_live_daily(conn, row)
                except Exception:
                    pass  # 保存は次回に回す
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows, columns=LIVE_TREND_COLUMNS)


def write_evaluation(conn: sqlite3.Connection, today: dt.date, evals_dir: str | Path) -> Path:
    """学習・評価(直近 EVAL_YEARS 年を評価期間にした keibaai train と同じ3行)と、実運用の推移を書く。

    <日付>.md は読む用、<日付>.json は GUI の「成績」ページ用(3行の数字と評価期間)。
    """
    from .features import features_from_db
    from .model import format_report, model_reports

    evals_dir = Path(evals_dir)
    evals_dir.mkdir(parents=True, exist_ok=True)
    test_from = (today - dt.timedelta(days=365 * EVAL_YEARS)).isoformat()
    reports = model_reports(features_from_db(conn), test_from)
    (evals_dir / f"{today.isoformat()}.json").write_text(json.dumps(
        {"date": today.isoformat(), "test_from": test_from, "reports": [asdict(r) for r in reports]},
        ensure_ascii=False, indent=1, allow_nan=True), encoding="utf-8")
    trend = live_trend(conn)
    out = [f"# {today.isoformat()} 学習・評価", "", f"評価期間: {test_from} 以降(それ以前で学習)", "",
           "```", format_report(reports), "```", "",
           "## 実運用の推移(発走前に保存した予想と確定結果)", ""]
    if trend.empty:
        out.append("回顧できた日はまだありません。")
    else:
        out.append(trend.to_markdown(index=False, floatfmt=".0f") if _has_tabulate() else trend.to_string(index=False))
    from .live import clv_table
    clv = clv_table(conn)
    out += ["", "## CLV(保存時点 → 確定の市場の動き。プラスはオッズが下がった側。◎は1番人気・全馬の基準との差で読む)", ""]
    if clv.empty:
        out.append("発走前に保存し、確定オッズと比べられる予想はまだありません。")
    else:
        out.append(clv.to_markdown(index=False) if _has_tabulate() else clv.to_string(index=False))
    from . import paper
    out += ["", "## ペーパートレード(仕様 8-25 の追試: 実際には買わず、発走前に記録したオッズで残した買い目。精算は払戻)", ""]
    try:
        paper.settle(conn)
    except Exception as e:
        print(f"ペーパートレードの精算を飛ばしました: {e}")
    psum = paper.summary(conn)
    if psum.empty:
        out.append("精算できた買い目はまだありません。")
    else:
        out.append(psum.to_markdown(index=False, floatfmt=".0f") if _has_tabulate() else psum.to_string(index=False))
        few = [k for k in paper.KINDS
               if k in set(psum["券種"]) and int(psum.loc[psum["券種"] == k, "点数"].iloc[0]) < paper.MIN_JUDGE_BETS]
        if few:
            out.append(f"{'・'.join(few)} はまだ点数が少なく、判定には不足しています(目安は {paper.MIN_JUDGE_BETS} 点)。"
                       "区間は開催日単位で引き直した95%の幅。")
        ptrend = paper.trend(conn)
        if len(ptrend) > 1:
            out += ["", "累計の推移(全券種の合計):", "",
                    ptrend.to_markdown(index=False, floatfmt=".0f") if _has_tabulate() else ptrend.to_string(index=False)]
    path = evals_dir / f"{today.isoformat()}.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


def _upcoming_weekend(today: dt.date) -> list[dt.date]:
    """今日以後の直近の土曜・日曜。平日なら次の土日、土曜なら土日、日曜なら今日だけ。"""
    if today.weekday() == 6:
        return [today]
    sat = today + dt.timedelta(days=(5 - today.weekday()) % 7)
    return [sat, sat + dt.timedelta(days=1)]
