import datetime as dt
from pathlib import Path

import pandas as pd

from keibaai import db, flow_review, weekly
from keibaai.parse import ParsedRace, Race, Result

from test_model import synthetic_db


def pred_table(race_id="202505010101", date="2025-03-01"):
    rows = []
    for i in range(1, 6):
        rows.append({"race_id": race_id, "date": pd.Timestamp(date), "venue": "東京", "round": 1, "race_name": "テスト特別",
                     "number": i, "horse_name": f"馬{i}", "jockey": "騎手", "win_odds": 2.0 * i, "popularity": i,
                     "p_win_ability": [0.4, 0.25, 0.2, 0.1, 0.05][i - 1], "p_win_market": None,
                     "ev_ability": [0.8, 1.25, 1.2, 0.8, 0.5][i - 1], "ev_market": None})
    return pd.DataFrame(rows)


def add_result(conn, race_id, date, order):
    race = Race(race_id=race_id, date=date, venue="東京", round=1, course_type="芝", distance=1600, ground="良")
    results = [Result(race_id=race_id, number=n, finish=f, win_odds=2.0 * n, popularity=n, horse_id=f"h{n}")
               for f, n in enumerate(order, start=1)]
    db.save_race(conn, ParsedRace(race=race, results=results))


def test_predict_and_save_makes_the_day_reviewable(monkeypatch):
    from keibaai import gui

    conn = db.connect(":memory:")
    monkeypatch.setattr(gui, "predict_with_flow", lambda conn, date: (pred_table(date="2030-01-05"), None))
    assert gui.review_dates(conn) == []
    table = gui.predict_and_save(conn, dt.date(2030, 1, 5))
    assert "mark" in table and len(table) == 5
    assert gui.review_dates(conn) == ["2030-01-05"]
    gui.predict_and_save(conn, dt.date(2030, 1, 5))  # 取り直しても、同じ馬が重ならない
    assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 5


def test_predict_and_save_keeps_flow_forecast(monkeypatch):
    from keibaai import gui, predict

    conn = db.connect(":memory:")
    table = pred_table(date="2030-01-05")
    table.attrs["flow"] = pd.DataFrame([{"race_id": "202505010101", "n_front": 3, "front_share": 0.2, "course_edge": 0.1,
                                         "course_pace_diff": -0.5, "pace": "H", "advantage": "差", "basis": "テスト"}])
    monkeypatch.setattr(predict, "predict_day", lambda conn, date, rounds=300: table)
    out = gui.predict_and_save(conn, dt.date(2030, 1, 5))
    assert out.attrs == {}  # 画面に渡す表は attrs を持たない
    assert conn.execute("SELECT race_id, pace FROM flow_forecast").fetchall() == [("202505010101", "H")]


def test_save_is_idempotent_and_frozen_after_race_day_morning():
    conn = db.connect(":memory:")
    assert weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 27, 20)) == 5
    t = pred_table(); t["win_odds"] = 99.0
    weekly.save_predictions(conn, t, dt.datetime(2025, 3, 1, 8))  # 当日朝: 更新できる
    assert conn.execute("SELECT win_odds FROM predictions LIMIT 1").fetchone()[0] == 99.0
    t["win_odds"] = 1.0
    assert weekly.save_predictions(conn, t, dt.datetime(2025, 3, 1, 13)) == 0  # 当日昼: 凍結
    assert weekly.save_predictions(conn, t, dt.datetime(2025, 3, 2, 8)) == 0  # 翌日以降も凍結
    assert conn.execute("SELECT win_odds FROM predictions LIMIT 1").fetchone()[0] == 99.0


def test_no_save_when_result_exists():
    conn = db.connect(":memory:")
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    assert weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 3, 1, 7)) == 0


def test_review_matches_predictions_with_results():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    assert weekly.review_day(conn, "2025-03-01").summary["races"] == 0  # 結果が出る前
    add_result(conn, "202505010101", "2025-03-01", [3, 1, 2, 5, 4])  # 3番が勝ち、◎(1番)は2着
    r = weekly.review_day(conn, "2025-03-01")
    s = r.summary
    assert s["races"] == 1 and s["honmei_wins"] == 0 and s["top3_hits"] == 3  # ◎○▲(1,2,3番)が全員3着以内
    assert s["ev_bets"] == 2 and s["ev_wins"] == 1 and s["ev_roi"] == 100 * 6.0 / 2  # 3番(6倍)が勝ち
    x = r.races.iloc[0]
    assert x["winner"] == "馬3" and x["winner_rank"] == 3 and x["honmei"] == "馬1" and x["honmei_finish"] == 2
    md = weekly.render_markdown(r)
    assert "2025-03-01 回顧" in md and "勝ち馬は馬3(予想3位" in md


def star_table(race_id="202505010101", date="2025-03-01"):
    t = pred_table(race_id, date)
    t["p_win_market"] = [0.3, 0.25, 0.2, 0.15, 0.1]
    t["ev_market"] = [1.2, 0.9, 0.8, 0.7, 0.6]  # ★の基準(期待値1.1以上・勝率0.03以上・30倍以下)を満たすのは1番だけ
    return t


def test_star_is_saved_and_measured():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, star_table(), dt.datetime(2025, 2, 28, 20))
    saved = conn.execute("SELECT number, star FROM predictions ORDER BY number").fetchall()
    assert saved[0] == (1, "★") and all(s == "" for _, s in saved[1:])
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])  # ★の1番が勝ち(確定2.0倍)
    r = weekly.review_day(conn, "2025-03-01")
    assert r.summary["star_bets"] == 1 and r.summary["star_wins"] == 1 and r.summary["star_roi"] == 200.0
    assert r.marks.set_index("mark").loc["★", "n"] == 1  # 印ごとの成績にも ★ の行が出る
    trend = weekly.live_trend(conn)
    assert trend.iloc[0]["★の頭数"] == 1 and trend.iloc[0]["★単勝回収率(%)"] == 200.0


def test_star_null_old_saves_and_missing_column():
    from keibaai import gui

    conn = db.connect(":memory:")
    weekly.save_predictions(conn, star_table(), dt.datetime(2025, 2, 28, 20))
    with conn:
        conn.execute("UPDATE predictions SET star = NULL")  # ★を付け始める前の保存
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    r = weekly.review_day(conn, "2025-03-01")
    assert r.summary["star_bets"] == 0 and r.summary["star_wins"] == 0
    assert r.summary["star_roi"] != r.summary["star_roi"]  # NaN
    assert "★" not in set(r.marks["mark"])  # 印ごとの成績にも ★ の行は出ない
    trend = weekly.live_trend(conn)
    assert trend.iloc[0]["★の頭数"] == 0
    # star 列のない入力でも ★ の行は出ない
    t = weekly.add_marks(pred_table())
    t["finish"] = [1, 2, 3, 4, 5]
    t["win"] = t["finish"] == 1
    t["odds"] = t["win_odds"]
    assert "★" not in set(weekly.mark_stats(t.drop(columns=["star"]))["mark"])
    # ★の列がない旧形式の推移でも、通算は 0 頭・回収率 NaN になる
    old = pd.DataFrame([{"日付": "2025-03-01", "レース数": 1, "◎1着": 1, "◎単勝回収率(%)": 200.0,
                         "期待値≧1の頭数": 1, "期待値≧1の回収率(%)": 200.0}])
    totals = gui.live_totals(old)
    assert totals["star_bets"] == 0 and totals["star_roi"] != totals["star_roi"]


def test_star_column_is_added_to_existing_db(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE predictions (race_id TEXT NOT NULL, number INTEGER NOT NULL, mark TEXT, "
                "PRIMARY KEY (race_id, number))")
    raw.commit()
    raw.close()
    conn = db.connect(path)  # 接続時に、足りない列が足される
    assert "star" in {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}


def test_conf_mark_is_saved_and_measured():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))  # ◎(1番)の勝率は0.40で基準ちょうど
    saved = conn.execute("SELECT number, conf_mark, conf_version, star_version, margin, n_runners "
                         "FROM predictions ORDER BY number").fetchall()
    assert saved[0][1] == "◆" and all(s[1] == "" for s in saved[1:])
    assert all(s[2] == 1 and s[3] == 1 and s[5] == 5 for s in saved)  # 定義の版と頭数
    assert abs(saved[0][4] - 0.15) < 1e-9  # margin は ◎(0.40)と2位(0.25)の差
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])  # ◎が勝ち
    r = weekly.review_day(conn, "2025-03-01")
    conf = r.conf.set_index("group")
    assert conf.loc["◆", "n"] == 1 and conf.loc["◆", "win_rate"] == 1.0 and conf.loc["◆", "p_mean"] == 0.4
    assert conf.loc["◎全体", "n"] == 1 and "◎(◆なし)" not in conf.index  # ◆のない◎はいないので行は出ない
    assert "本命感(◆)の成績" in weekly.render_markdown(r)
    live = weekly.live_marks(conn)
    assert live.attrs["conf"].set_index("group").loc["◆", "n"] == 1  # 実運用の集計にも載る


def test_conf_stats_compares_honmei_groups():
    h = pd.DataFrame([
        {"mark": "◎", "conf_mark": "◆", "finish": 1, "p_win_ability": 0.5},
        {"mark": "◎", "conf_mark": "", "finish": 2, "p_win_ability": 0.3},
        {"mark": "○", "conf_mark": "", "finish": 3, "p_win_ability": 0.2},
        {"mark": "◎", "conf_mark": "◆", "finish": None, "p_win_ability": 0.45},  # 取消・除外は数えない
    ])
    out = weekly.conf_stats(h).set_index("group")
    assert out.loc["◆", "n"] == 1 and out.loc["◆", "win_rate"] == 1.0
    assert out.loc["◎全体", "n"] == 2 and out.loc["◎全体", "top2_rate"] == 1.0
    assert out.loc["◎(◆なし)", "n"] == 1 and out.loc["◎(◆なし)", "win_rate"] == 0.0
    # conf_mark の列がない旧形式では、◎全体の行だけ出す
    assert list(weekly.conf_stats(h.drop(columns=["conf_mark"]))["group"]) == ["◎全体"]
    # NULL ばかり(付け始める前の保存)でも、◎全体だけ出る
    h2 = h.copy(); h2["conf_mark"] = None
    assert list(weekly.conf_stats(h2)["group"]) == ["◎全体"]


def test_conf_columns_are_added_to_existing_db(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE predictions (race_id TEXT NOT NULL, number INTEGER NOT NULL, mark TEXT, "
                "PRIMARY KEY (race_id, number))")
    raw.commit()
    raw.close()
    conn = db.connect(path)  # 接続時に、足りない列が足される
    cols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}
    assert {"conf_mark", "conf_version", "star_version", "margin", "n_runners"} <= cols


def test_unreviewed_dates_and_upcoming_weekend(tmp_path):
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    assert weekly.unreviewed_dates(conn, dt.date(2025, 3, 3), tmp_path) == ["2025-03-01"]
    (tmp_path / "2025-03-01.md").write_text("x")
    assert weekly.unreviewed_dates(conn, dt.date(2025, 3, 3), tmp_path) == []
    assert weekly.unreviewed_dates(conn, dt.date(2025, 3, 1), tmp_path) == []  # 当日はまだ
    up = weekly._upcoming_weekend
    assert up(dt.date(2026, 10, 14)) == [dt.date(2026, 10, 17), dt.date(2026, 10, 18)]
    assert up(dt.date(2026, 10, 17)) == [dt.date(2026, 10, 17), dt.date(2026, 10, 18)]
    assert up(dt.date(2026, 10, 18)) == [dt.date(2026, 10, 18)]


class FakeFetcher:
    def __init__(self, conn=None):
        self.conn = conn

    def race_ids_on(self, date):
        return []


def test_run_weekly_reviews_then_forecasts(tmp_path, monkeypatch):
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [3, 1, 2, 5, 4])
    monkeypatch.setattr(weekly, "forecast_day", lambda conn, f, d, now, jv=None: 0)
    out = weekly.run_weekly(conn, FakeFetcher(), dt.date(2025, 3, 3), tmp_path / "r", now=dt.datetime(2025, 3, 3, 21))
    assert out["reviewed"] == ["2025-03-01"] and (tmp_path / "r" / "2025-03-01.md").exists()
    assert list(out["forecast"]) == ["2025-03-08", "2025-03-09"]
    out = weekly.run_weekly(conn, FakeFetcher(), dt.date(2025, 3, 4), tmp_path / "r", now=dt.datetime(2025, 3, 4, 21))
    assert out["reviewed"] == []  # 済んだ日は飛ばす


def test_weekly_command_runs_run_weekly(tmp_path, monkeypatch, capsys):
    from keibaai import cli

    seen = {}

    def fake(conn, fetcher, today, reviews_dir, jv=None, after_races=False, evals_dir=None, auto=True):
        seen.update(today=today, reviews=str(reviews_dir), jv=jv, auto=auto)
        return {"reviewed": ["2025-03-01"], "forecast": {"2025-03-08": 0, "2025-03-09": 12}, "evaluated": None,
                "auto": {"2025-03-01": 5}}

    monkeypatch.setattr(weekly, "run_weekly", fake)
    cli.main(["weekly", "--db", str(tmp_path / "k.db"), "--cache", str(tmp_path / "c"),
              "--reviews", str(tmp_path / "r"), "--today", "2025-03-03", "--source", "jv", "--raw", "rawdir", "--python32", "py32"])
    out = capsys.readouterr().out
    assert seen["today"] == dt.date(2025, 3, 3) and "reviewed: 2025-03-01" in out and seen["jv"] == ("rawdir", "py32")
    assert "forecast 2025-03-08: 出馬表がまだありません" in out and "forecast 2025-03-09: 12頭" in out
    assert seen["auto"] and "auto 2025-03-01: 結果のあとで予想して 5頭 保存" in out


def test_weekly_with_jv_takes_results_and_entries_from_jravan(tmp_path, monkeypatch):
    from keibaai import jvlink

    calls = []
    monkeypatch.setattr(weekly, "unreviewed_dates", lambda conn, today, d, include_today=False: ["2025-03-01"])
    monkeypatch.setattr(weekly, "review_day", lambda conn, d: weekly.Review(d, None, None, {"races": 0}))
    monkeypatch.setattr(jvlink, "fetch_results", lambda conn, s, e, raw, py, today=None: calls.append(("results", s)))
    monkeypatch.setattr(jvlink, "fetch_entries", lambda conn, d, odds, raw, py, now=None: calls.append(("entries", d)) or 0)
    conn = db.connect(":memory:")
    out = weekly.run_weekly(conn, None, dt.date(2025, 3, 4), tmp_path / "r", now=dt.datetime(2025, 3, 4, 21),
                            jv=("raw", "py32"))
    assert calls == [("results", dt.date(2025, 3, 1)), ("entries", "2025-03-08"), ("entries", "2025-03-09")]
    assert out["forecast"] == {"2025-03-08": 0, "2025-03-09": 0}


def test_after_races_reviews_today_and_writes_evaluation(tmp_path, monkeypatch):
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [3, 1, 2, 5, 4])
    today = dt.date(2025, 3, 1)
    assert weekly.unreviewed_dates(conn, today, tmp_path, include_today=True) == ["2025-03-01"]
    monkeypatch.setattr(weekly, "forecast_day", lambda *a, **k: 1 / 0)  # 日曜の夜は予想を作らない
    monkeypatch.setattr(weekly, "write_evaluation", lambda conn, t, d: Path(d) / f"{t}.md")
    out = weekly.run_weekly(conn, FakeFetcher(), today, tmp_path / "r", now=dt.datetime(2025, 3, 1, 18, 30),
                            after_races=True, evals_dir=tmp_path / "e")
    assert out["reviewed"] == ["2025-03-01"] and out["forecast"] == {}
    assert out["evaluated"] == str(tmp_path / "e" / "2025-03-01.md")


def test_write_evaluation_has_report_and_live_trend(tmp_path):
    conn = synthetic_db()
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [3, 1, 2, 5, 4])
    path = weekly.write_evaluation(conn, dt.date(2026, 6, 1), tmp_path / "e")
    text = path.read_text(encoding="utf-8")
    assert "2026-06-01 学習・評価" in text and "勝AUC" in text and "実運用の推移" in text and "2025-03-01" in text
    assert "ペーパートレード" in text and "精算できた買い目はまだありません" in text  # 仕様 8-25 の追試の節(買い目がなければその旨)
    from keibaai import gui
    evals = gui.load_evals(tmp_path / "e")  # GUI の「成績」ページ用の数字も書く
    assert [e["date"] for e in evals] == ["2026-06-01"] and len(evals[0]["report"]) == 3
    assert evals[0]["report"]["モデル"].iloc[1].startswith("オッズなし")


def test_review_lists_every_marked_horse_and_top3_rate_per_mark():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [3, 1, 2, 5, 4])  # 着順: 3番1着、1番2着、2番3着、5番4着、4番5着
    r = weekly.review_day(conn, "2025-03-01")
    m = r.marks.set_index("mark")
    assert m.loc["◎", "top3"] == 1 and m.loc["◎", "top3_rate"] == 1.0  # ◎(1番)は2着
    assert list(r.marks["mark"]) == ["◎", "○", "▲", "△"]
    assert all(m.loc[k, "n"] == 1 for k in ("◎", "○", "▲"))
    md = weekly.render_markdown(r)
    assert "## 印ごとの成績" in md and "| ◎ | 1 | 0 | 1 | 100% |" in md
    line = [x for x in md.splitlines() if "印の着順" in x][0]
    assert line.startswith("  - 印の着順: ◎馬1 2着 / ○馬2 3着 / ▲馬3 1着") and "△馬4 5着" in line


def add_flow_result(conn, order, passing, first3f=34.0, last3f=36.0, race_id="202505010101"):
    """着順 order(馬番の並び)。passing は馬番ごとの通過順。"""
    race = Race(race_id=race_id, date="2025-03-01", venue="東京", round=1, course_type="芝", distance=1600,
                ground="良", pace_first3f=first3f, pace_last3f=last3f)
    results = [Result(race_id=race_id, number=n, finish=f, win_odds=2.0 * n, popularity=n, horse_id=f"h{n}",
                      passing=passing[n]) for f, n in enumerate(order, start=1)]
    db.save_race(conn, ParsedRace(race=race, results=results))


def forecast_table(share, edge, race_id="202505010101"):
    t = pd.DataFrame({"race_id": [race_id] * 5, "front_share": share, "n_front_runners": 1,
                      "course_front_edge_5": edge, "course_pace_diff_5": 0.5})
    return flow_review.forecast_flow(t)


def test_forecast_flow_rules():
    f = forecast_table(0.5, 0.0).iloc[0]
    assert f["pace"] == "ハイ" and f["advantage"] == "後"  # 先行馬が多く、直近の傾きもなければペースから
    f = forecast_table(0.3, 0.3).iloc[0]
    assert f["pace"] == "平均" and f["advantage"] == "前" and "直近" not in f["basis"] and "3着内率" in f["basis"]
    assert forecast_table(0.3, 0.0).iloc[0]["advantage"] is None


def test_review_compares_forecast_with_actual_flow():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    flow_review.save_forecast(conn, forecast_table(0.1, 0.0), {"202505010101"}, dt.datetime(2025, 2, 28, 20))  # スロー→前有利の予想
    # 前に付けた1番手(1/5)が勝ち、後ろの馬が着外。ペースは後傾(スロー)
    add_flow_result(conn, [1, 2, 3, 4, 5], {1: "1-1", 2: "3-3", 3: "3-3", 4: "4-4", 5: "5-5"}, 36.5, 34.5)
    r = weekly.review_day(conn, "2025-03-01")
    x = r.races.iloc[0]
    assert x["pace_hit"] and x["adv_hit"] and r.summary["flow_adv_hits"] == 1 and r.summary["flow_races"] == 1
    md = weekly.render_markdown(r)
    assert "展開の予想: 前有利(ペーススロー" in md and "実際の展開: 前有利(前に付けた馬の3着内率が他より" in md
    assert "有利不利(的中)" in md and "展開の予想: 前後の有利不利が1/1レース的中、ペースが1/1レース的中" in md


def test_review_with_forecast_of_no_advantage_does_not_crash():
    conn = db.connect(":memory:")
    # 有利不利なし(NULL)のレースと、前有利のレースが同じ日にあると、列が文字列になって NULL が NaN で返る
    for rid in ("202505010101", "202505010102"):
        weekly.save_predictions(conn, pred_table(rid), dt.datetime(2025, 2, 28, 20))
        add_flow_result(conn, [1, 2, 3, 4, 5], {n: f"{n}-{n}" for n in range(1, 6)}, race_id=rid)
    both = pd.concat([forecast_table(0.3, 0.0), forecast_table(0.1, 0.0, "202505010102")], ignore_index=True)
    flow_review.save_forecast(conn, both, {"202505010101", "202505010102"}, dt.datetime(2025, 2, 28, 20))
    r = weekly.review_day(conn, "2025-03-01")
    assert r.races.sort_values("race_id")["forecast"].iloc[0].startswith("有利不利なし")
    assert "展開の予想: 有利不利なし" in weekly.render_markdown(r)


def test_forecast_row_turns_missing_advantage_back_to_none():
    # pandas の版によっては、NULL の列が NaN で返ってくる。それでも「有利不利なし」として扱う
    f = weekly._forecast_row(pd.Series({"advantage": float("nan"), "pace": "平均", "basis": "x"}))
    assert f["advantage"] is None and flow_review.forecast_text(f) == "有利不利なし(x)・ペース平均"
    assert weekly._forecast_row(pd.Series({"advantage": "前"}))["advantage"] == "前"


def test_review_without_forecast_still_shows_actual_flow():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_flow_result(conn, [1, 2, 3, 4, 5], {n: f"{n}-{n}" for n in range(1, 6)})
    r = weekly.review_day(conn, "2025-03-01")
    assert r.races.iloc[0]["adv_hit"] is None and r.summary["flow_races"] == 0
    md = weekly.render_markdown(r)
    assert "実際の展開:" in md and "展開の予想" not in md


def test_forecast_day_saves_flow_forecast_with_predictions(monkeypatch):
    from keibaai import predict

    conn = db.connect(":memory:")
    pred = pred_table()
    pred.attrs["flow"] = forecast_table(0.5, 0.0)
    monkeypatch.setattr(predict, "fetch_entries", lambda conn, f, d, now=None: 5)
    monkeypatch.setattr(predict, "predict_day", lambda conn, d: pred)
    now = dt.datetime(2025, 2, 28, 20)
    assert weekly.forecast_day(conn, FakeFetcher(), dt.date(2025, 3, 1), now) == 5
    row = conn.execute("SELECT pace, advantage FROM flow_forecast").fetchone()
    assert row == ("ハイ", "後")


def test_review_gives_fit_for_each_horse_from_flow_gate_and_ground():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    # 過去: 馬4(h4)は道悪で2走して3着内0回。今回は道悪(稍重)の、前残り・内枠有利のレース
    for i, (rid, order) in enumerate([("202504010101", [1, 2, 3, 5, 4]), ("202504010201", [1, 2, 3, 5, 4])]):
        race = Race(race_id=rid, date=f"2025-02-0{i + 1}", venue="東京", round=1, course_type="芝", distance=1600, ground="重")
        db.save_race(conn, ParsedRace(race=race, results=[
            Result(race_id=rid, number=n, finish=f, horse_id=f"h{n}") for f, n in enumerate(order, start=1)]))
    race = Race(race_id="202505010101", date="2025-03-01", venue="東京", round=1, course_type="芝", distance=1600,
                ground="稍重", pace_first3f=36.5, pace_last3f=34.5)
    passing = {1: "1-1", 2: "3-3", 3: "3-3", 4: "4-4", 5: "5-5"}
    db.save_race(conn, ParsedRace(race=race, results=[
        Result(race_id="202505010101", number=n, finish=f, win_odds=2.0 * n, popularity=n, horse_id=f"h{n}",
               passing=passing[n], last3f=35.0 + n / 10) for f, n in enumerate([1, 2, 3, 4, 5], start=1)]))
    r = weekly.review_day(conn, "2025-03-01")
    rv = r.reviews["202505010101"]
    assert "稍重" in rv["track"] and "内枠有利" in rv["track"]
    by = {t["number"]: t for t in rv["horses"]}
    assert [t["number"] for t in rv["horses"]] == [1, 2, 3, 4, 5]  # 馬番順
    assert by[1]["place"] == "1着"
    one = {x["name"]: x for x in by[1]["rows"]}
    assert one["展開"]["grade"] == "向いた" and one["枠"]["grade"] == "向いた" and by[1]["fit"] == "向いた条件"
    assert "序盤1番手(前)" in one["展開"]["text"] and "1番(内枠)" in one["枠"]["text"]
    four = {x["name"]: x for x in by[4]["rows"]}
    assert four["馬場"]["grade"] == "向かなかった" and "道悪は過去2走で3着内0回" in four["馬場"]["text"]
    assert one["コース"]["grade"] == "向いた" and "東京の芝は過去2走で3着内2回(100%)" in one["コース"]["text"]
    assert one["距離"]["grade"] == "向いた" and "芝1600m前後は過去2走で3着内2回" in one["距離"]["text"]
    assert four["コース"]["grade"] == "向かなかった" and four["距離"]["grade"] == "向かなかった"
    assert "上がり" in by[4]["summary"] and by[4]["sub"].startswith("4着 ・ 4番人気")
    md = weekly.render_markdown(r)
    assert "  - 馬場・枠: 稍重・内枠有利" in md and "◎馬1(1着 ・ 1番人気 ・ 向いた条件): 展開向いた / 枠向いた / 馬場向いた / コース向いた / 距離向いた" in md


def test_gui_saves_a_missed_day_after_results():
    """画面で予想したのに発走前に保存していなかったレースは、結果のあとでも保存して回顧に出す(直近だけ、未保存のレースだけ)。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    assert weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 3, 2, 2)) == 0  # weekly の予想は今までどおり保存しない
    assert gui.save_prediction(conn, pred_table(), now=dt.datetime(2025, 3, 2, 2)) == 5
    assert gui.review_dates(conn) == ["2025-03-01"]
    assert weekly.saved_after_results(conn, "2025-03-01") == 1
    assert weekly.review_day(conn, "2025-03-01").summary["races"] == 1
    t = pred_table(); t["win_odds"] = 99.0
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 2, 3)) == 0  # 一度保存したレースは書き換えない
    add_result(conn, "202505010201", "2025-02-01", [1, 2, 3, 4, 5])
    assert gui.save_prediction(conn, pred_table("202505010201", "2025-02-01"), now=dt.datetime(2025, 3, 2, 3)) == 0  # 古い日は保存しない


def add_entry_start(conn, race_id, date, start_time):
    conn.execute("INSERT INTO entry_races (race_id, name, date, venue, round, start_time) "
                 "VALUES (?, 'テスト特別', ?, '東京', 1, ?)", (race_id, date, start_time))


def test_gui_refresh_updates_unstarted_race_after_freeze():
    """画面で予想し直したとき(refresh_unstarted)は、当日の未発走レースは昼でも取り直した予想で更新する。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    add_entry_start(conn, "202505010101", "2025-03-01", "15:40")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))  # 前夜の保存(weekly)
    t = pred_table(); t["win_odds"] = 99.0
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 1, 13)) == 0  # refresh なしは今までどおり凍結
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 1, 13), refresh_unstarted=True) == 5
    row = conn.execute("SELECT win_odds, saved_at, conf_version, star_version, margin, n_runners, mark "
                       "FROM predictions WHERE number = 1").fetchone()
    assert row[0] == 99.0 and row[1] == "2025-03-01T13:00:00"  # 新しい saved_at のバッチになっている
    assert row[2] == 1 and row[3] == 1 and row[4] is not None and row[5] == 5 and row[6] == "◎"  # weekly と同じ形の列
    hist = conn.execute("SELECT win_odds, saved_at, archived_at FROM predictions_history ORDER BY number").fetchall()
    assert len(hist) == 5 and hist[0] == (2.0, "2025-02-28T20:00:00", "2025-03-01T13:00:00")  # 置き換え前が履歴に残る
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    assert weekly.review_day(conn, "2025-03-01").summary["races"] == 1  # 更新した予想で回顧できる
    assert weekly.saved_after_results(conn, "2025-03-01") == 0  # 発走前に保存した予想として数える


def test_gui_refresh_skips_started_finished_unknown_and_past_races():
    """発走済み(発走時刻ちょうども含む)・結果が出た・発走時刻が分からない・過去の日は、refresh でも書き換えない。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    add_entry_start(conn, "202505010101", "2025-03-01", "9:55")   # 発走済み(時の桁がそろわない表記でも比べる)
    add_entry_start(conn, "202505010102", "2025-03-01", "13:00")  # 発走時刻ちょうどは更新しない
    add_entry_start(conn, "202505010103", "2025-03-01", "15:40")  # 未発走だが、あとで結果を入れる
    add_entry_start(conn, "202505010105", "2025-02-22", "15:40")  # 過去の開催日(発走時刻があっても書き換えない)
    # 202505010104 は出馬表の行なし(発走時刻が分からない)
    tables = [pred_table(rid) for rid in ("202505010101", "202505010102", "202505010103", "202505010104")]
    tables.append(pred_table("202505010105", "2025-02-22"))  # 過去の開催日
    for t in tables:
        weekly.save_predictions(conn, t, dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010103", "2025-03-01", [1, 2, 3, 4, 5])  # 結果が出たら未発走扱いでも書き換えない
    t = pd.concat(tables, ignore_index=True); t["win_odds"] = 99.0
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 1, 13), refresh_unstarted=True) == 0
    assert conn.execute("SELECT COUNT(*) FROM predictions WHERE win_odds = 99.0").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM predictions_history").fetchone()[0] == 0


def test_gui_refresh_replaces_whole_race_when_a_runner_is_scratched():
    """出走取消で頭数が減ったら、取消馬の旧行を残さずレース単位で入れ替える。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    add_entry_start(conn, "202505010101", "2025-03-01", "15:40")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    t = pred_table()
    t = t[t["number"] != 5]  # 5番が出走取消
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 1, 13), refresh_unstarted=True) == 4
    assert conn.execute("SELECT COUNT(*), MAX(number) FROM predictions").fetchone() == (4, 4)
    assert conn.execute("SELECT COUNT(*) FROM predictions_history").fetchone()[0] == 5


def test_gui_refresh_repeated_and_before_freeze_hour():
    """同じ時刻で何度更新しても履歴が衝突しない。凍結時刻より前の更新でも、refresh なら履歴に残る。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    add_entry_start(conn, "202505010101", "2025-03-01", "15:40")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    now = dt.datetime(2025, 3, 1, 13)
    t = pred_table()
    for odds in (50.0, 60.0, 99.0):
        t["win_odds"] = odds
        assert gui.save_prediction(conn, t, now=now, refresh_unstarted=True) == 5
    assert conn.execute("SELECT COUNT(*) FROM predictions_history").fetchone()[0] == 15
    assert conn.execute("SELECT win_odds FROM predictions WHERE number = 1").fetchone()[0] == 99.0

    conn = db.connect(":memory:")
    add_entry_start(conn, "202505010101", "2025-03-01", "15:40")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    t = pred_table(); t["win_odds"] = 99.0
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 1, 8), refresh_unstarted=True) == 5
    assert conn.execute("SELECT COUNT(*) FROM predictions_history").fetchone()[0] == 5


def test_gui_refresh_and_late_ok_in_one_save():
    """未保存の結果後レース(late_ok で after_result=1)と保存済みの未発走レース(refresh)が、同じ保存に混ざってもよい。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    add_entry_start(conn, "202505010101", "2025-03-01", "15:40")
    weekly.save_predictions(conn, pred_table("202505010101"), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010102", "2025-03-01", [1, 2, 3, 4, 5])  # 結果あり・未保存
    t = pd.concat([pred_table("202505010101"), pred_table("202505010102")], ignore_index=True)
    t.loc[t["race_id"] == "202505010101", "win_odds"] = 99.0
    assert gui.save_prediction(conn, t, now=dt.datetime(2025, 3, 1, 13), refresh_unstarted=True) == 10
    rows = conn.execute("SELECT race_id, win_odds, after_result FROM predictions WHERE number = 1 "
                        "ORDER BY race_id").fetchall()
    assert rows == [("202505010101", 99.0, 0), ("202505010102", 2.0, 1)]
    t2 = pred_table("202505010102"); t2["win_odds"] = 55.0  # 結果後の保存は、次の refresh でも書き換えない
    assert gui.save_prediction(conn, t2, now=dt.datetime(2025, 3, 1, 14), refresh_unstarted=True) == 0
    assert conn.execute("SELECT win_odds FROM predictions WHERE race_id = '202505010102' AND number = 1"
                        ).fetchone()[0] == 2.0


def test_predictions_history_has_all_prediction_columns():
    """退避の INSERT が PRED_COLS で列を指定するので、履歴の表にも同じ列が全部あることを確かめる。"""
    conn = db.connect(":memory:")
    have = {r[1] for r in conn.execute("PRAGMA table_info(predictions_history)")}
    assert set(weekly.PRED_COLS) <= have


def test_saved_before_race_is_not_counted_as_after_results():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    assert weekly.saved_after_results(conn, "2025-03-01") == 0
    # 列を足す前の保存(after_result が空)は、開催日より後に保存したかで見る
    conn.execute("UPDATE predictions SET after_result = NULL, saved_at = '2025-03-02T02:00:00'")
    assert weekly.saved_after_results(conn, "2025-03-01") == 1


def add_entry_race(conn, race_id, date):
    conn.execute("INSERT INTO entry_races (race_id, name, date, venue, round) VALUES (?, 'テスト特別', ?, '東京', 1)",
                 (race_id, date))


def test_auto_predict_saves_races_without_prediction_after_results(tmp_path, monkeypatch):
    """自動の予想: 直近の開催で予想を保存していないレースを、結果が出たあとに予想して保存し、回顧に入れる。"""
    from keibaai import gui

    conn = db.connect(":memory:")
    for rid in ("202505010101", "202505010102", "202505010103"):
        add_entry_race(conn, rid, "2025-03-01")
    weekly.save_predictions(conn, pred_table("202505010101"), dt.datetime(2025, 2, 28, 20))  # 1Rは発走前に保存済み
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    add_result(conn, "202505010102", "2025-03-01", [2, 1, 3, 4, 5])  # 2Rは結果あり、3Rはまだ
    calls = []

    def fake_predict(conn, date):
        calls.append(date)
        return pd.concat([pred_table(r) for r in ("202505010101", "202505010102", "202505010103")], ignore_index=True), None

    monkeypatch.setattr(gui, "predict_with_flow", fake_predict)
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "2025-03-01.md").write_text("古い回顧")
    out = weekly.run_weekly(conn, FakeFetcher(), dt.date(2025, 3, 1), tmp_path / "r", now=dt.datetime(2025, 3, 1, 17),
                            after_races=True)
    assert out["auto"] == {"2025-03-01": 5} and out["reviewed"] == ["2025-03-01"]
    rows = dict(conn.execute("SELECT race_id, MAX(after_result) FROM predictions GROUP BY race_id").fetchall())
    assert rows == {"202505010101": 0, "202505010102": 1}  # 発走前の予想は書き換えず、結果のない3Rは保存しない
    assert "古い回顧" not in (tmp_path / "r" / "2025-03-01.md").read_text(encoding="utf-8")
    assert weekly.review_day(conn, "2025-03-01").summary["races"] == 2
    out = weekly.run_weekly(conn, FakeFetcher(), dt.date(2025, 3, 1), tmp_path / "r", now=dt.datetime(2025, 3, 1, 18),
                            after_races=True)
    assert out["auto"] == {} and len(calls) == 1  # 3Rの結果が出るまでは予想し直さない
    out = weekly.run_weekly(conn, FakeFetcher(), dt.date(2025, 3, 20), tmp_path / "r", now=dt.datetime(2025, 3, 20, 21),
                            auto=True)
    assert out["auto"] == {}  # 古い開催日は対象外


def test_live_marks_sums_all_days_and_compares_with_expected():
    conn = db.connect(":memory:")
    assert weekly.live_marks(conn).empty  # 予想がまだない
    weekly.save_predictions(conn, pred_table("202505010101", "2025-03-01"), dt.datetime(2025, 2, 28, 20))
    weekly.save_predictions(conn, pred_table("202505010201", "2025-03-08"), dt.datetime(2025, 3, 7, 20))
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])  # ◎(1番)が勝ち
    add_result(conn, "202505010201", "2025-03-08", [3, 1, 2, 5, 4])  # ◎は2着
    m = weekly.live_marks(conn)
    assert m.attrs["races"] == 2
    top = m.set_index("mark").loc["◎"]
    assert top["n"] == 2 and top["wins"] == 1 and top["top2_rate"] == 1 and top["top3_rate"] == 1
    assert top["p_mean"] == 0.4  # 発走前の能力のみの勝率の平均
    later = weekly.live_marks(conn, since="2025-03-05")  # 期間で絞る
    assert later.attrs["races"] == 1 and later.set_index("mark").loc["◎", "wins"] == 0


def test_live_marks_skips_predictions_saved_after_results():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    assert weekly.live_marks(conn).attrs["races"] == 1
    with conn:
        conn.execute("UPDATE predictions SET after_result = 1")
    assert weekly.live_marks(conn).empty


def test_live_daily_is_stored_and_reused():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    weekly.save_predictions(conn, pred_table("202505020101", "2025-03-02"), dt.datetime(2025, 3, 1, 20))
    add_result(conn, "202505020101", "2025-03-02", [2, 1, 3, 4, 5])
    trend = weekly.live_trend(conn)
    assert list(trend["日付"]) == ["2025-03-01", "2025-03-02"]
    assert conn.execute("SELECT COUNT(*) FROM live_daily").fetchone()[0] == 2
    # 保存済みの値を書き換えても、そのまま返る(計算し直していない)。日付を足しても、既存の日の値は変わらない
    with conn:
        conn.execute("UPDATE live_daily SET honmei_roi = 123.0 WHERE date = '2025-03-01'")
    weekly.save_predictions(conn, pred_table("202505030101", "2025-03-03"), dt.datetime(2025, 3, 2, 20))
    add_result(conn, "202505030101", "2025-03-03", [1, 2, 3, 4, 5])
    trend = weekly.live_trend(conn)
    assert list(trend["日付"]) == ["2025-03-01", "2025-03-02", "2025-03-03"]
    assert trend.set_index("日付").loc["2025-03-01", "◎単勝回収率(%)"] == 123.0


def test_live_daily_version_bump_recomputes(monkeypatch):
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])  # ◎(1番)が勝ち、2.0倍 → 回収率200%
    weekly.live_trend(conn)
    with conn:
        conn.execute("UPDATE live_daily SET honmei_roi = 123.0")
    monkeypatch.setattr(weekly, "LIVE_DAILY_VERSION", weekly.LIVE_DAILY_VERSION + 1)
    trend = weekly.live_trend(conn)
    assert trend.iloc[0]["◎単勝回収率(%)"] == 200.0  # 版の違う保存は使わず、計算し直す
    assert conn.execute("SELECT version FROM live_daily").fetchone()[0] == weekly.LIVE_DAILY_VERSION


def test_live_daily_not_saved_until_settled():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    assert weekly.save_live_daily(conn, "2025-03-01") is False  # 結果がまだ
    assert weekly.live_trend(conn).empty
    assert conn.execute("SELECT COUNT(*) FROM live_daily").fetchone()[0] == 0
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    assert weekly.save_live_daily(conn, "2025-03-01") is True
    assert conn.execute("SELECT COUNT(*) FROM live_daily").fetchone()[0] == 1
    row = weekly.live_trend(conn).iloc[0]
    assert row["★の頭数"] == 0 and row["★単勝回収率(%)"] != row["★単勝回収率(%)"]  # ★なしの回収率は NaN のまま返る


def test_live_daily_recomputed_when_more_results_arrive():
    conn = db.connect(":memory:")
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    add_result(conn, "202505010101", "2025-03-01", [2, 1, 3, 4, 5])  # ◎(1番)は2着
    assert weekly.live_trend(conn).iloc[0]["レース数"] == 1
    weekly.save_predictions(conn, pred_table("202505010201", "2025-03-01"), dt.datetime(2025, 2, 28, 21))
    add_result(conn, "202505010201", "2025-03-01", [1, 2, 3, 4, 5])  # 同じ日に2レース目、◎が勝ち
    trend = weekly.live_trend(conn)
    assert trend.iloc[0]["レース数"] == 2 and trend.iloc[0]["◎1着"] == 1


def test_settled_races_by_date():
    conn = db.connect(":memory:")
    assert weekly.settled_races_by_date(conn) == {}
    weekly.save_predictions(conn, pred_table(), dt.datetime(2025, 2, 28, 20))
    assert weekly.settled_races_by_date(conn) == {}  # 予想だけでは確定しない
    add_result(conn, "202505010101", "2025-03-01", [1, 2, 3, 4, 5])
    assert weekly.settled_races_by_date(conn) == {"2025-03-01": 1}
