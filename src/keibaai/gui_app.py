"""KeibaAI の操作画面(Streamlit)。`keibaai-gui` で起動する。"""
from __future__ import annotations

import contextlib
import datetime as dt
import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from keibaai import betting, db, factor_view, gui, mymark, past_races, progress
from keibaai import gui_help
from keibaai.gui_help import TIPS
from keibaai.cli import reparse_cache
from keibaai.fetch import Fetcher
from keibaai.marks import MARK_ORDER, MARK_RANK

st.set_page_config(page_title="KeibaAI", page_icon=":material/insights:", layout="wide")
st.logo(str(Path(__file__).with_name("logo.svg")), size="large")

# テーマで足りない部分のスタイル(画面幅への対応もここ)
st.html(Path(__file__).with_name("style.css"))
# light-dark() の色を、OS ではなく Streamlit で選ばれているテーマに合わせる
if st.context.theme.type in ("light", "dark"):
    st.html(f"<style>:root {{ color-scheme: {st.context.theme.type}; }}</style>")

if "db_path" not in st.session_state:
    st.session_state["db_path"] = "data/keiba.db"
    st.session_state["cache_dir"] = "data/cache"


def header(eyebrow: str, title: str, lead: str) -> None:
    st.html(f'<div class="kb-eyebrow">{eyebrow}</div>')
    st.title(title, anchor=False)
    st.html(f'<div class="kb-lead">{lead}</div>')


def connection():
    return db.connect(st.session_state["db_path"])


class LogBox:
    """print の出力を画面のログ欄に流す。"""

    def __init__(self, max_lines: int = 200):
        self.box = st.empty()
        self.lines: list[str] = []
        self.max_lines = max_lines

    def write(self, s: str) -> int:
        for line in s.splitlines():
            if line.strip():
                self.lines.append(line)
        if self.lines:
            self.box.code("\n".join(self.lines[-self.max_lines:]), language=None, height=220)
        return len(s)

    def flush(self) -> None:
        pass


def bar_chart(df, x: str, y: str, horizontal: bool = False):
    enc = dict(
        x=alt.X(f"{y}:Q", title=None) if horizontal else alt.X(f"{x}:N", title=None, axis=alt.Axis(labelAngle=0, labelOverlap="greedy", labelSeparation=12)),
        y=alt.Y(f"{x}:N", title=None, sort="-x") if horizontal else alt.Y(f"{y}:Q", title=None),
        tooltip=[alt.Tooltip(f"{x}:N", title=""), alt.Tooltip(f"{y}:Q", title="レース数")],
    )
    mark = alt.Chart(df).mark_bar(cornerRadiusEnd=4) if horizontal else alt.Chart(df).mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    return mark.encode(**enc).properties(height=260, padding={"left": 8, "top": 6, "right": 6, "bottom": 0})


# ---------------------------------------------------------------- データ確認
def page_overview() -> None:
    header("Overview", "取得済みデータ", "DB に入っているデータの量と期間、揃い具合と発走前オッズの記録の状態です。")
    _data_progress()
    conn = connection()
    s = gui.summary(conn)
    if s["races"] == 0:
        with st.container(border=True):
            st.markdown("#### まだデータがありません")
            st.write("「取得」で期間を選んで取得すると、ここに件数とグラフが出ます。")
            st.page_link(PAGES["collect"], label="取得へ", icon=":material/arrow_forward:")
        return

    monthly = gui.races_by_month(conn)
    cols = st.container(key="kpis").columns(4)
    cols[0].metric("レース", f"{s['races']:,}", border=True, height="stretch", help=TIPS["kpi_races"])
    cols[1].metric("出走", f"{s['results']:,}", border=True, height="stretch", help=TIPS["kpi_results"])
    cols[2].metric("馬", f"{s['horses']:,}", border=True, height="stretch", help=TIPS["kpi_horses"])
    first, last = dt.date.fromisoformat(s["first"]), dt.date.fromisoformat(s["last"])
    cols[3].metric("期間", f"{(last - first).days // 30 + 1} か月", border=True,
                   delta=f"{first:%Y/%m} – {last:%Y/%m}", delta_color="off", delta_arrow="off",
                   height="stretch", help=TIPS["kpi_span"])

    left, right = st.columns([3, 2], gap="medium")
    with left.container(border=True):
        st.markdown("##### 月別レース数", help=TIPS["monthly"])
        st.altair_chart(bar_chart(monthly, "month", "races"), width="stretch")
    with right.container(border=True):
        st.markdown("##### 競馬場別", help=TIPS["venues"])
        st.altair_chart(bar_chart(gui.races_by_venue(conn), "venue", "races", horizontal=True), width="stretch")

    with st.container(border=True):
        st.markdown("##### 最近のレース", help=TIPS["recent"])
        h = gui_help.RECENT_COLUMNS
        st.dataframe(gui.recent_races(conn), hide_index=True, width="stretch", height=380, column_config={
            "date": st.column_config.DateColumn("日付", format="YYYY/MM/DD", help=h["date"]),
            "venue": st.column_config.TextColumn("競馬場", help=h["venue"]),
            "round": st.column_config.NumberColumn("R", format="%dR", help=h["round"]),
            "name": st.column_config.TextColumn("レース名", help=h["name"]),
            "course_type": st.column_config.TextColumn("芝/ダ", help=h["course_type"]),
            "distance": st.column_config.NumberColumn("距離", format="%dm", help=h["distance"]),
            "ground": st.column_config.TextColumn("馬場", help=h["ground"]),
            "runners": st.column_config.NumberColumn("頭数", help=h["runners"])})


# ---------------------------------------------------------------- データ取得
def _apply_preset() -> None:
    name = st.session_state.get("preset")
    if name:
        st.session_state["start"], st.session_state["end"] = gui.preset_range(name, dt.date.today())


def require_jv() -> bool:
    """成績・出馬表は JRA-VAN(JV-Link)から取る。JV-Link を呼べない PC では、その旨を出して False を返す。"""
    from keibaai import jvlink

    if jvlink.available():
        return True
    st.error("この PC では JV-Link を呼べないため、取得できません(32bit Python と JV-Link のセットアップが要ります)。")
    return False


FUTURE_DAYS = 14  # 取得の終了日に選べる、今日より先の日数(来週末の出馬表まで)


def page_collect() -> None:
    header("Collect", "データ取得",
           "選んだ期間の JRA レース結果を JRA-VAN(JV-Link)から取得します。"
           "取得済みのレースは飛ばすので、同じ期間を何度実行しても大丈夫です。")
    today = dt.date.today()
    st.session_state.setdefault("start", gui.preset_range("先週末", today)[0])
    st.session_state.setdefault("end", gui.preset_range("先週末", today)[1])

    with st.container(border=True):
        ok = require_jv()
        st.segmented_control("よく使う期間", gui.PRESETS, key="preset", on_change=_apply_preset)
        c1, c2 = st.columns(2)
        start = c1.date_input("開始日", key="start", format="YYYY/MM/DD", max_value=today + dt.timedelta(days=FUTURE_DAYS))
        end = c2.date_input("終了日", key="end", format="YYYY/MM/DD", max_value=today + dt.timedelta(days=FUTURE_DAYS),
                            help="今日より後の日を選ぶと、その日の出馬表とオッズを取ります(馬番は枠順の発表後)")
        days = gui.race_days(start, end) if start <= end else []
        if start > end:
            st.error("終了日が開始日より前になっています。")
        else:
            st.caption(f":material/event: 対象 {len(days)} 日 ・ :material/schedule: 1〜数分(JV-Link からまとめて取ります)")
        run = st.button("取得を開始", type="primary", icon=":material/download:", disabled=not days or not ok,
                        width="stretch")

    st.caption(":material/info: 取得中に別の画面へ移ったりボタンを押したりすると止まります。"
               "それまでに取得した分は保存されています。")

    if run:
        conn = connection()
        with st.status("取得しています…", expanded=True) as status:
            bar = st.progress(0.0)
            log = LogBox()

            def on_day(i, n, d):
                bar.progress(i / n if n else 1.0, f"{d:%Y/%m/%d} ({i + 1}/{n} 日目)" if d else "完了")

            try:
                with contextlib.redirect_stdout(log):
                    from keibaai import jvlink

                    bar.progress(0.1, "JV-Link から書き出しています")
                    total = 0
                    if start <= today:  # 今日までは成績、今日より後は出馬表とオッズ
                        total, _ = jvlink.fetch_results(conn, start, min(end, today))
                    for d in (d for d in days if d > today):
                        jvlink.fetch_entries(conn, d.isoformat())
                    bar.progress(1.0, "完了")
            except Exception as e:  # 連続失敗(アクセス制限の可能性)や通信エラー。途中までの分は保存済み
                status.update(label="取得が止まりました", state="error")
                st.error(str(e))
            else:
                status.update(label=f"完了しました。新しく {total} レースを保存しました", state="complete")

    _reparse_section()


# ---------------------------------------------------------------- 取得の進み具合
@st.cache_data(ttl=3600, show_spinner=False)
def _progress_total(db_path: str, kind: str) -> int | None:
    return progress.read_total(db_path, progress.KINDS[kind][2])


@st.cache_data(ttl=3600, show_spinner=False)
def _data_status(db_path: str):
    return progress.read_data_status(db_path)


def _odds_line() -> None:
    """発走前オッズの記録の状態。開催中に記録が途切れたら目立つ色で出す(JV-Link が止まると、ログにしか出ず気づけなかった)。"""
    o = progress.read_odds_status(st.session_state["db_path"])
    if o is None:
        return
    last = f"最後の記録 {o.last_snapped:%m/%d %H:%M}" if o.last_snapped else "まだ記録がありません"
    if o.state == "stalled":
        st.error(f"発走前オッズの記録が止まっています(開催中なのに1時間以上記録がありません)。{last}。"
                 "PC の再起動、または JV-Link の再起動で直ることがあります。", icon=":material/warning:")
    elif o.state == "running":
        st.caption(f":green[:material/play_circle: 発走前オッズの記録は動いています] ・ 今日 {o.recorded_today}/{o.races_today} レース ・ {last}")
    else:
        st.caption(f":gray[:material/hourglass_empty: 発走前オッズの記録は待機中(開催日の朝に始まります)] ・ {last}")


def _status_badge(p) -> str:
    """取得の状態の短い表示。"""
    if p.alive:
        return ":green[:material/play_circle: 動いています]"
    if p.last_saved is None:
        return ":gray[:material/hourglass_empty: まだ始まっていません]"
    if p.total and p.done >= p.total:
        return ":green[:material/check_circle: 揃っています]"
    return ":orange[:material/pause_circle: 止まっています]"


def _show_data_grid() -> None:
    """データの揃い具合を1つの枠にまとめる(取得元が JRA-VAN でも netkeiba でも同じ並び)。"""
    s = _data_status(st.session_state["db_path"])
    tr = progress.progress_of("training", st.session_state["cache_dir"],
                              _progress_total(st.session_state["db_path"], "training"))
    with st.container(border=True):
        st.markdown("#### データの揃い具合", help=TIPS["data_grid"])
        if s is None:
            st.caption("DB を読めませんでした(取り込み中の可能性があります)。少しあとで開き直してください。")
            return
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("成績", f"{s.races:,} レース", help=f"最新 {s.last_race_date or '-'}(JRA-VAN)")
        frac = s.pedigree_fraction
        c2.metric("血統", f"{frac:.0%}" if frac is not None else "-",
                  help=f"成績に出てくる {s.horses:,} 頭のうち {s.horses_with_pedigree:,} 頭(JRA-VAN)")
        c3.metric("調教タイム", f"約{s.training_rows / 10000:,.0f}万本", help=f"最新 {s.last_training_date or '-'}(JRA-VAN)")
        c4.metric("調教の評価", f"{tr.fraction:.0%}" if tr.fraction is not None else f"{tr.done:,} 件",
                  help=f"{tr.done:,} / {tr.total or '-'} レース(短評と A〜D。netkeiba)")
        c4.markdown(_status_badge(tr))
        if tr.alive and tr.fraction is not None:
            st.progress(tr.fraction, f"調教の評価 {tr.done:,} / {tr.total:,}")
        bits = [f"成績の最新 {s.last_race_date or '-'}", f"調教タイムの最新 {s.last_training_date or '-'}"]
        if tr.last_saved:
            bits.append(f"調教の評価の最後の保存 {tr.last_saved:%m/%d %H:%M}")
        if tr.per_min:
            bits.append(f"速さ 約{tr.per_min:.1f}件/分")
        if tr.eta_hours is not None and tr.alive:
            bits.append(f"あと約{tr.eta_hours:.0f}時間")
        st.caption(" ・ ".join(bits))


def _data_progress() -> None:
    """発走前オッズの記録と、データの揃い具合(30秒ごとに更新)。"""
    @st.fragment(run_every=30)
    def body() -> None:
        _odds_line()
        _show_data_grid()
        logs = sorted(Path("data").glob("out-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:1]
        if logs:
            with st.expander(f"ログの最後 ({logs[0].name})"):
                st.code(progress.tail(logs[0]) or "(空)", language=None)
        st.caption(f":material/autorenew: 30秒ごとに更新 ・ {dt.datetime.now():%H:%M:%S}")

    body()


# ---------------------------------------------------------------- 再解析(取得ページの下)
def _reparse_section() -> None:
    """保存済みのページを解析し直して DB を更新する。通信はしない。"""
    st.subheader("再解析", anchor=False)
    st.caption("保存済みのページを解析し直して DB を更新します。通信はしません。プログラムを更新したあとに実行してください。")
    n_cached = len(list((Path(st.session_state["cache_dir"]) / "race").glob("*.html")))
    with st.container(border=True):
        st.metric("保存済みページ", f"{n_cached:,}")
        run = st.button("再解析を実行", type="primary", icon=":material/refresh:", disabled=n_cached == 0,
                        width="stretch")
    if run:
        with st.status("解析しています…", expanded=False) as status:
            log = LogBox()
            with contextlib.redirect_stdout(log):
                ok, bad = reparse_cache(connection(), st.session_state["cache_dir"])
            status.update(label=f"完了しました。{ok:,} レースを更新、{bad:,} 件は飛ばしました",
                          state="complete", expanded=bad > 0)


# ---------------------------------------------------------------- 成績
MODEL_NOTES = {
    "基準": "オッズだけで予測。的中・回収率は毎回1番人気を単勝で買った場合",
    "オッズなし": "予想の ◎○▲ と同じニューラルネット。過去成績・血統・調教・条件だけで、オッズは見ない",
    "オッズあり": "予想の期待値と同じ、オッズからのずれを学ぶモデル",
}


def _note(name: str) -> str:
    return next((v for k, v in MODEL_NOTES.items() if name.startswith(k)), "")


def _stats_html(stats: list[tuple[str, str]]) -> str:
    return '<div class="kb-stats">' + "".join(
        f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in stats) + "</div>"


def _results_key(path: str) -> tuple:
    """成績のキャッシュのキー。結果が確定した日ごとのレース数と、予想の保存の新しさで作る。

    DB の更新時刻をキーにしていたときは、開催日にオッズを取るたび DB が更新されて、
    集計済みの成績まで計算し直していた。オッズの取得(出馬表・オッズの表への書き込み)では、このキーは変わらない。
    """
    from keibaai import weekly

    conn = db.connect(path)
    try:
        settled = tuple(sorted(weekly.settled_races_by_date(conn).items()))
        n, latest = conn.execute("SELECT COUNT(*), MAX(saved_at) FROM predictions").fetchone()
    finally:
        conn.close()
    return settled, n, latest


@st.cache_data(show_spinner="成績を集計しています")
def _live_trend(path: str, key: tuple) -> pd.DataFrame:
    from keibaai import weekly

    return weekly.live_trend(db.connect(path))


@st.cache_data(show_spinner="印ごとの成績を集計しています")
def _live_marks(path: str, key: tuple, since: str | None) -> pd.DataFrame:
    from keibaai import weekly

    return weekly.live_marks(db.connect(path), since)


MARK_PERIODS = {"全期間": None, "直近3か月": 91, "直近1か月": 30}


def _marks_display(marks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None, int]:
    """成績ページの表示用に、live_marks の attrs に載った付属情報(◆の成績とレース数)を取り分ける。

    attrs に DataFrame が入ったままだと、style の内部処理で attrs が比較されて
    ValueError になる(2026-11-24 に実機で発生)ので、表示用の表は attrs を空にして返す。
    元の表(cache された物)には手を付けない。
    """
    conf = marks.attrs.get("conf")
    races = marks.attrs.get("races", 0)
    out = marks.copy()
    out.attrs = {}
    return out, conf, races


def mark_results() -> None:
    """成績ページの、印ごとの勝率・連対率・馬券内率(保存した予想と確定結果の照合)。"""
    st.subheader("印ごとの成績", anchor=False,
                 help="発走前に保存した予想の印と、確定した着順の照合。取消・除外の馬は数えません")
    period = st.segmented_control("期間", list(MARK_PERIODS), default="全期間", key="mark_period") or "全期間"
    days = MARK_PERIODS[period]
    since = None if days is None else (dt.date.today() - dt.timedelta(days=days)).isoformat()
    path = st.session_state["db_path"]
    marks = _live_marks(path, _results_key(path), since)
    if marks.empty:
        st.info("この期間に結果の出た予想はありません。", icon=":material/hourglass_empty:")
        return
    marks, conf, races = _marks_display(marks)
    st.caption(f"{races:,} レースの集計。見込みの勝率は、発走前に出していた能力のみの勝率の平均で、"
               "勝率より高ければ、その印の馬を実際より高く見ていたことになります")
    pct = lambda label, t: st.column_config.NumberColumn(label, format="percent", help=t)
    st.dataframe(marks.drop(columns=["top3"]).style.map(mark_style, subset=["mark"]), hide_index=True,
                 width="stretch", column_order=["mark", "n", "wins", "win_rate", "p_mean", "top2_rate", "top3_rate", "roi"],
                 column_config={
        "mark": st.column_config.TextColumn("印", width="small",
                                             help="★はオッズ込みのモデルの印で、◎○▲△☆の馬と重なることがある"),
        "n": st.column_config.NumberColumn("頭数", format="%d", help="その印を付けて、走った馬の数(取消・除外は除く)"),
        "wins": st.column_config.NumberColumn("1着", format="%d", help="勝った頭数"),
        "win_rate": pct("勝率", "1着の割合"), "p_mean": pct("見込みの勝率", "発走前に出していた能力のみの勝率の平均"),
        "top2_rate": pct("連対率", "2着以内の割合"), "top3_rate": pct("馬券内率", "3着以内の割合"),
        "roi": pct("単勝回収率", "その印の馬の単勝を100円ずつ買った場合の、払戻 ÷ 投資(確定オッズ)")})
    if conf is not None and not conf.empty:
        st.markdown("**本命感(◆)の成績**")
        st.caption("◆は◎のうち能力のみの勝率が40%以上の馬(モデルの自信)。◎全体・◆のない◎と比べて、"
                   "的中率がどれだけ上がるかを見ます")
        st.dataframe(conf.drop(columns=["top2", "top3"]), hide_index=True, width="stretch",
                     column_order=["group", "n", "wins", "win_rate", "top2_rate", "top3_rate", "p_mean"],
                     column_config={
            "group": st.column_config.TextColumn("区分", width="small"),
            "n": st.column_config.NumberColumn("頭数", format="%d", help="その区分で、走った馬の数(取消・除外は除く)"),
            "wins": st.column_config.NumberColumn("1着", format="%d", help="勝った頭数"),
            "win_rate": pct("勝率", "1着の割合"), "top2_rate": pct("連対率", "2着以内の割合"),
            "top3_rate": pct("複勝率", "3着以内の割合"),
            "p_mean": pct("見込みの勝率", "発走前に出していた能力のみの勝率の平均")})


def page_results() -> None:
    header("Results", "成績", "予想が実際にどれだけ当たっているかと、日曜の自動評価(直近1年)の結果です。"
           "学習は予想のたびに自動で行うので、ここで学習する必要はありません。")
    pct = lambda x: "—" if x != x else f"{x:.0f}%"

    st.subheader("実運用の成績", anchor=False, help=TIPS["review"])
    trend = _live_trend(st.session_state["db_path"], _results_key(st.session_state["db_path"]))
    if trend.empty:
        st.info("回顧できた日はまだありません。予想を保存した日の結果が入ると、ここに出ます。", icon=":material/hourglass_empty:")
    else:
        t = gui.live_totals(trend)
        rate = f"{t['honmei_wins'] / t['races']:.1%}" if t["races"] else "—"
        st.html(_stats_html([("予想したレース", f"{t['races']:,}({t['days']}日)"), ("◎の勝率", rate),
                             ("◎の回収率", pct(t["honmei_roi"])), ("期待値≧1の回収率", pct(t["ev_roi"])),
                             ("★の頭数", f"{t['star_bets']:,}"), ("★の回収率", pct(t["star_roi"]))]))
        st.dataframe(trend.iloc[::-1], hide_index=True, width="stretch", column_config={
            "◎単勝回収率(%)": st.column_config.NumberColumn(format="%.0f"),
            "期待値≧1の回収率(%)": st.column_config.NumberColumn(format="%.0f"),
            "★単勝回収率(%)": st.column_config.NumberColumn(format="%.0f")})
        mark_results()

    st.subheader("日曜の自動評価", anchor=False, help=TIPS["train_result"])
    evals_dir = Path(st.session_state["db_path"]).parent / "evals"
    evals = gui.load_evals(evals_dir)
    if not evals:
        st.info("まだありません。日曜 18:30 の自動タスク(KeibaAI-sunday.bat)が、最終レースのあとに書きます。",
                icon=":material/hourglass_empty:")
        return
    pick = st.selectbox("評価した日", [e["date"] for e in evals], key="eval_date")
    e = next(x for x in evals if x["date"] == pick)
    report = e["report"]
    st.caption(f"{e['test_from']} 以降の {int(report['レース数'].iloc[0]):,} レースで評価(それより前で学習)")
    best_roi = report["単勝回収率(%)"].max()
    for col, (_, r) in zip(st.container(key="models").columns(len(report), gap="small"), report.iterrows()):
        with col.container(border=True, height="stretch"):
            badge = " :green-badge[回収率 最高]" if r["単勝回収率(%)"] == best_roi else ""
            st.markdown(f"**{r['モデル']}**{badge}")
            st.caption(_note(r["モデル"]))
            auc = "—" if r["勝AUC"] != r["勝AUC"] else f"{r['勝AUC']:.3f}"
            st.html(_stats_html([("1番手的中", f"{r['1番手的中']:.1%}"), ("単勝回収率", f"{r['単勝回収率(%)']:.1f}%"),
                                 ("勝AUC", auc)]))

    hist = gui.eval_history(evals)
    if hist["日付"].nunique() > 1:
        st.markdown("**週ごとの推移(勝LogLoss、小さいほど良い)**")
        st.altair_chart(alt.Chart(hist).mark_line(point=True).encode(
            x=alt.X("日付:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap="greedy")),
            y=alt.Y("勝LogLoss:Q", title=None, scale=alt.Scale(zero=False)), color=alt.Color("モデル:N", title=None),
            tooltip=["日付:O", "モデル:N", alt.Tooltip("勝LogLoss:Q", format=".4f"), alt.Tooltip("勝AUC:Q", format=".3f"),
                     alt.Tooltip("単勝回収率(%):Q", format=".1f")]).properties(height=240), width="stretch")

    with st.expander("すべての指標", icon=":material/table:"):
        h = gui_help.TRAIN_COLUMNS
        st.dataframe(report, hide_index=True, width="stretch", column_config={
            "モデル": st.column_config.TextColumn(help=h["モデル"]),
            "レース数": st.column_config.NumberColumn(help=h["レース数"]),
            "勝LogLoss": st.column_config.NumberColumn(format="%.4f", help=h["勝LogLoss"]),
            "勝AUC": st.column_config.NumberColumn(format="%.3f", help=h["勝AUC"]),
            "複AUC": st.column_config.NumberColumn(format="%.3f", help=h["複AUC"]),
            "1番手的中": st.column_config.NumberColumn(format="percent", help=h["1番手的中"]),
            "単勝回収率(%)": st.column_config.NumberColumn(format="%.1f", help=h["単勝回収率(%)"]),
        })


# ---------------------------------------------------------------- 予想(共通の部品)
def shared_date(key: str, default: dt.date) -> dt.date:
    """対象日の入力欄。共通の値(session_state["day"])を正として、ページを移っても同じ日を保つ。

    keyed widget はページを移ると状態が消えるため、共通の値を別のキーに持ち、
    欄の値はそこから写し、変えたら on_change で書き戻す。
    """
    if "day" not in st.session_state:
        st.session_state["day"] = default
    st.session_state[key] = st.session_state["day"]

    def _sync() -> None:
        st.session_state["day"] = st.session_state[key]

    return st.date_input("対象日", format="YYYY/MM/DD", key=key, on_change=_sync)


def get_prediction(conn, date: dt.date):
    """その日の予想を (日付, 表) で返す。画面で予想したものがなければ、保存済み(自動の予想など)も読む。

    予想・買い方・ファクターのページで共用する。保存済みから読んだときは画面の予想として残し、
    session_state["prediction_saved"] にその日付を入れる(予想ページで「自動で作った予想」と出すため)。
    予想がなければ None。
    """
    pred = st.session_state.get("prediction")
    if pred is not None and pred[0] == date:
        return pred
    table = gui.saved_prediction(conn, date)
    if table is None:
        return None
    st.session_state["prediction"] = (date, table)
    st.session_state["prediction_saved"] = date
    return date, table


def run_prediction(conn, date: dt.date) -> bool:
    """学習→予想→保存→各要素の計算を、段階を表示しながら行う。できたら True。"""
    try:
        with st.status("予想しています…", expanded=True) as status:
            status.update(label="学習して予想しています(数分かかります)")
            raw, flow = gui.predict_with_flow(conn, date)
            status.update(label="予想を保存しています")
            saved = gui.save_prediction(conn, raw, flow, refresh_unstarted=True)
            st.session_state["prediction"] = (date, gui.add_marks(raw))
            st.session_state.pop("prediction_saved", None)
            status.update(label="予想の見解に使う、各要素の値を計算しています(初めてのときは1〜2分かかります)")
            _race_factor_values(conn, date, None)
            if saved:
                status.update(label=f"予想ができました(保存 {saved}頭分)", state="complete", expanded=False)
            else:
                status.update(label="予想ができました(保存は0頭分でした)", state="complete", expanded=False)
    except ValueError as e:
        st.error(str(e))
        return False
    return True


def _fetched_age(fetched_at) -> str:
    """出馬表・オッズの取得時刻を「N分前」で表す。30分以上たっていたら目立つ色にする。"""
    if not fetched_at:
        return ""
    try:
        at = dt.datetime.fromisoformat(str(fetched_at))
    except ValueError:
        return f"取得 {fetched_at}"
    if at.tzinfo is not None:
        at = at.astimezone().replace(tzinfo=None)
    mins = int((dt.datetime.now() - at).total_seconds() // 60)
    if mins < 1:
        text = "取得 たった今"
    elif mins < 60:
        text = f"取得 {mins}分前"
    elif mins < 60 * 24:
        text = f"取得 {mins // 60}時間前"
    else:
        text = f"取得 {mins // (60 * 24)}日前"
    return f":orange[{text}(オッズが古くなっているかもしれません)]" if mins >= 30 else text


# ---------------------------------------------------------------- 予想
PRED_COLUMNS = {
    "mark": st.column_config.TextColumn(
        "印", width="small",
        help="◎○▲△は、オッズを見ない能力のみの勝率の高い順(人気は混ぜない)。☆は印のない馬のうち、期待値(オッズ込み。なければ能力のみ)がいちばん高く1を超える穴馬"),
    "star": st.column_config.TextColumn(
        "★", width="small",
        help="オッズ込みのモデルが、オッズより高く評価している馬(その期待値1.1以上・勝率3%以上・単勝30倍以内)。"
             "過去8年の検証では、これらの馬を単勝で買った回収率は90〜97%で、100%には届かず、買えば得になる印ではありません。"
             "表示される期待値は、実際より1〜3割高く出る傾向があります"),
    "conf_mark": st.column_config.TextColumn(
        "◆", width="small",
        help="本命感の印。◎(能力のみの勝率1位)のうち、その勝率が40%以上の馬につく、モデルの自信の目安です。"
             "★(買う価値)とは別の物差しで、的中率で測ります"),
    "number": st.column_config.NumberColumn("馬番", format="%d", help="馬番(ゼッケンの番号)"),
    "horse_name": st.column_config.TextColumn("馬名", help="馬の名前"),
    "jockey": st.column_config.TextColumn("騎手", help="今回乗る騎手"),
    "popularity": st.column_config.NumberColumn("人気", format="%d", help="単勝オッズの低い順の人気"),
    "win_odds": st.column_config.NumberColumn("単勝", format="%.1f", help="単勝オッズ(倍)。100円で当たると、この倍率が払い戻される"),
    "p_win_ability": st.column_config.ProgressColumn(
        "勝率(能力)", min_value=0, max_value=1, format="percent",
        help="オッズを見ずに、過去の成績などの能力だけで出した勝率。オッズが無くても出る"),
    "p_win_market": st.column_config.ProgressColumn(
        "勝率(オッズ込)", min_value=0, max_value=1, format="percent",
        help="オッズから読み取れる市場の確率を出発点に、過去の成績などから市場の見立てのずれだけを学んだ勝率。期待値と★に使う(印には使わない)"),
    "p_win_quality": st.column_config.ProgressColumn("馬の質", min_value=0, max_value=1, format="percent",
                                                     help="過去の成績・上がり・距離適性・クラスだけで見た勝率"),
    "p_win_fit": st.column_config.ProgressColumn("適性", min_value=0, max_value=1, format="percent",
                                                 help="距離・芝ダート・競馬場・馬場での過去の成績だけで見た勝率"),
    "p_win_rotation": st.column_config.ProgressColumn("ローテ", min_value=0, max_value=1, format="percent",
                                                      help="レース間隔・休み明け何戦目・連闘だけで見た勝率"),
    "p_win_human": st.column_config.ProgressColumn("騎手・厩舎", min_value=0, max_value=1, format="percent",
                                                   help="騎手と調教師の成績・乗り替わりだけで見た勝率"),
    "p_win_track": st.column_config.ProgressColumn("展開・馬場", min_value=0, max_value=1, format="percent",
                                                   help="枠順・脚質・直近の馬場の偏り(先行/内有利)だけで見た勝率"),
    "p_win_pedigree": st.column_config.ProgressColumn("血統", min_value=0, max_value=1, format="percent",
                                                      help="父・母の父の産駒の、同じ条件での過去の成績だけで見た勝率(血統を取得した馬のみ)"),
    "p_win_training": st.column_config.ProgressColumn("調教", min_value=0, max_value=1, format="percent",
                                                      help="最終追い切りの評価(短評とA〜D)だけで見た勝率(調教を取得したレースのみ)"),
    "ev_ability": st.column_config.NumberColumn(
        "期待値(能力)", format="%.2f",
        help="勝率(能力) × 単勝オッズ。1を超えると、勝率が正しければ長い目で得になる目安。大穴ほど大きく出やすい"),
    "ev_market": st.column_config.NumberColumn(
        "期待値(オッズ込)", format="%.2f",
        help="勝率(オッズ込) × 単勝オッズ。1を超えると、勝率が正しければ長い目で得になる目安"),
}
ENTRY_COLUMNS = {
    "bracket": st.column_config.NumberColumn("枠", format="%d", help="枠番(帽子の色)"),
    "number": PRED_COLUMNS["number"], "horse_name": PRED_COLUMNS["horse_name"],
    "sex_age": st.column_config.TextColumn("性齢", help="性別と年齢(牡=牡馬、牝=牝馬、セ=せん馬)"),
    "weight_carried": st.column_config.NumberColumn("斤量", format="%.1f", help="騎手が背負う重さ(kg)"),
    "jockey": PRED_COLUMNS["jockey"],
    "win_odds": PRED_COLUMNS["win_odds"], "popularity": PRED_COLUMNS["popularity"],
}


SCOPES = ["その日の全レース", "1レースだけ"]


def page_predict() -> None:
    header("Predict", "予想",
           "これから走るレースの出馬表とオッズを取得し、各馬の勝率・期待値と予想印を表示します。")
    today = dt.date.today()
    conn = connection()
    with st.container(border=True):
        date = shared_date("pred_date", gui.next_race_day(today))
        info = gui.entries_summary(conn, date.isoformat())
        if info["races"]:
            st.caption(f":material/check_circle: 取得済み {info['races']} レース・{info['horses']} 頭"
                       f"(オッズあり {info['with_odds']} 頭) ・ {_fetched_age(info['fetched_at'])}")
        else:
            st.caption(":material/info: この日の出馬表はまだ取得していません")
        ok = require_jv()
        single = st.segmented_control(
            "範囲", SCOPES, default=SCOPES[0], key="pred_scope", width="stretch") == SCOPES[1]
        st.caption(":material/info: 出馬表は JRA-VAN から、その日の全レースをまとめて取ります(1〜3分)。"
                   "1レースだけのときは、オッズをそのレースだけ取ります。馬番は金曜の枠順の発表後、オッズは発売開始後に入ります。")
        if not single:
            c1, c2, c3 = st.columns(3)
            fetch = c1.button("全レースの出馬表とオッズを取得", icon=":material/download:", width="stretch", disabled=not ok)
            predict = c2.button("予想する", type="primary", icon=":material/insights:", width="stretch",
                                disabled=info["races"] == 0)
            refresh = c3.button("オッズを更新して再予想(数分)", icon=":material/refresh:", width="stretch",
                                disabled=not ok or date < today,
                                help="最新の出馬表とオッズを取り直してから、予想し直します(過去の日は、発走前の予想を守るため使えません)")

    picked = None
    if single:
        picked, fetch, predict, refresh = single_race_controls(conn, date)
        if picked is None:
            return
    st.caption(":material/info: オッズは発売開始後に出ます。オッズが更新されたら、「オッズを更新して再予想」を押してください。")

    if fetch:
        fetch_entries(conn, date, None if picked is None else [picked["race_id"]])

    if refresh:
        fetched = fetch_entries(conn, date, None if picked is None else [picked["race_id"]], rerun=False)
        info = gui.entries_summary(conn, date.isoformat())  # 取り直したので、件数と取得時刻も新しいものにする
        if fetched and info["races"] and run_prediction(conn, date):
            st.rerun()  # 取得時刻の表示も新しいものにする(予想の段階表示は消える)

    if predict:
        run_prediction(conn, date)

    pred = get_prediction(conn, date) if info["races"] else None
    table = pred[1] if pred else None
    if pred is not None and st.session_state.get("prediction_saved") == date:
        saved_at = table["saved_at"].max() if "saved_at" in table else None
        st.caption(":material/info: 自動で作った予想を表示しています"
                   + (f"(保存 {str(saved_at)[:16].replace('T', ' ')} の時点の印・オッズ)" if saved_at else "")
                   + "。最新のオッズで見るには「オッズを更新して再予想」を押してください。")
    elif table is None and "prediction" in st.session_state:
        when = st.session_state["prediction"][0]
        if when != date:
            st.info(f"{when:%Y/%m/%d} の予想です。{date:%Y/%m/%d} を見るには「予想する」を押してください。")
    if table is not None and picked is not None and picked["race_id"] not in set(table["race_id"]):
        table = None  # 予想のあとで取得したレースは、もう一度「予想する」まで予想がない

    if picked is not None:
        if picked["fetched"]:
            st.subheader("出馬表", anchor=False)
            with st.container(border=True):
                race_detail(conn, gui.day_races(conn, date.isoformat()).set_index("race_id").loc[picked["race_id"]],
                            picked["race_id"], table, date)
        return

    if table is not None:
        st.subheader("期待値の高い馬", anchor=False, help=TIPS["top_ev"])
        key = "ev_market" if table["ev_market"].notna().any() else "ev_ability"
        table = table.loc[:, ~table.columns.duplicated()]  # 同名の列があると table[key] が表になり、並べ替えで落ちる
        top = table.dropna(subset=[key]).sort_values(key, ascending=False, kind="stable").head(8)
        courses = gui.day_courses(conn, date.isoformat())  # 予想の表にはコースの列がないので出馬表から引く
        with st.container(border=True):
            st.dataframe(top.assign(race=top["venue"] + top["round"].astype(int).astype(str) + "R",
                       course=top["race_id"].map(courses).fillna(""))[
                ["race", "course", "mark", "star", "number", "horse_name", "win_odds", "p_win_ability", "p_win_market",
                 "ev_ability", "ev_market"]].style.map(mark_style, subset=["mark"]),
                hide_index=True, width="stretch", column_config={
                    **PRED_COLUMNS, "race": st.column_config.TextColumn("レース", help="競馬場とレース番号"),
                    "course": st.column_config.TextColumn("コース", help="芝・ダート、回り、距離")})

    races = gui.day_races(conn, date.isoformat())
    if not races.empty:
        st.subheader("出馬表" if table is None else "レース別", anchor=False)
        race, box = race_picker(races, key=f"board_{date}")
        with box:
            race_detail(conn, race, race["race_id"], table, date)


def single_race_controls(conn, date: dt.date):
    """1レースだけのとき: レースを選ぶ欄と、そのレースの取得・予想ボタン。選んだレースと押されたボタンを返す。

    返すのは (選んだレース, 取得, 予想, オッズを更新して再予想)。
    レース一覧は JRA-VAN の出馬表(entry_races)から作る。まだなければ、出馬表だけを先に取る(オッズは取らない)。
    """
    from keibaai import jvlink

    choices = gui.race_choices(conn, date.isoformat())
    if choices.empty:
        with st.container(border=True):
            st.caption(":material/info: この日のレース一覧をまだ読み込んでいません。")
            if st.button("レース一覧を読み込む", icon=":material/list:", type="primary", disabled=not jvlink.available()):
                with st.spinner("JRA-VAN から出馬表を読み込んでいます(1〜3分)"):
                    try:
                        n = jvlink.fetch_entries(conn, date.isoformat(), odds=False)
                    except Exception as e:
                        st.error(str(e))
                        return None, False, False, False
                if not n:
                    st.warning("この日の出馬表はまだありません(馬番は金曜の枠順の発表後に入ります)。")
                    return None, False, False, False
                st.rerun()
        return None, False, False, False
    picked, box = race_picker(choices, key=f"pick_{date}")
    with box:
        if picked["fetched"]:
            st.caption(f":material/check_circle: {picked['venue']}{picked['round']}R の出馬表は取得済みです")
        else:
            st.caption(f":material/info: {picked['venue']}{picked['round']}R の出馬表はまだ取得していません")
        c1, c2, c3 = st.columns(3)
        fetch = c1.button("このレースの出馬表とオッズを取得", icon=":material/download:", width="stretch")
        predict = c2.button("このレースを予想", type="primary", icon=":material/insights:", width="stretch",
                            disabled=not picked["fetched"])
        refresh = c3.button("オッズを更新して再予想(数分)", icon=":material/refresh:", width="stretch",
                            disabled=not picked["fetched"] or date < dt.date.today(),
                            help="最新の出馬表とオッズを取り直してから、予想し直します(過去の日は、発走前の予想を守るため使えません)")
    return picked, fetch, predict, refresh


def fetch_training_for(conn, date: dt.date) -> None:
    """出馬表を取った日の調教を取る: JRA-VAN の調教タイム(坂路・ウッド)と netkeiba の追い切り評価。
    どちらかが失敗しても、出馬表は保存済みなので続ける(失敗はログに出す)。"""
    from keibaai import jvlink
    from keibaai.fetch import Fetcher
    from keibaai.training import fetch_entry_training

    for name, run in (("調教タイム(JRA-VAN)", lambda: jvlink.fetch_training(conn)),
                      ("追い切り評価(netkeiba)", lambda: fetch_entry_training(
                          conn, Fetcher(cache_dir=st.session_state["cache_dir"]), date.isoformat()))):
        try:
            print(f"{name}: {run()} 件")
        except Exception as e:
            print(f"{name}を取れませんでした: {e}")


def fetch_entries(conn, date: dt.date, race_ids: list[str] | None, rerun: bool = True) -> bool:
    """JRA-VAN から出馬表とオッズを取る。race_ids を渡すと、オッズはそのレースだけ。取得できたら True。

    rerun=False は「オッズを更新して再予想」のように、取得のあと続けて処理するとき(取得後の開き直しをしない)。
    """
    with st.status("取得しています…", expanded=True) as status:
        bar = st.progress(0.0)
        log = LogBox()
        try:
            with contextlib.redirect_stdout(log):
                from keibaai import jvlink

                bar.progress(0.1, "JV-Link から書き出しています")
                n = jvlink.fetch_entries(conn, date.isoformat(), race_ids=race_ids)
                if n:
                    fetch_training_for(conn, date)
                if not n:
                    print("馬番がまだ確定していないか、出馬表がまだ出ていません(馬番は枠順の発表後に入ります)")
        except Exception as e:
            status.update(label="取得が止まりました", state="error")
            st.error(str(e))
            return False
        else:
            bar.progress(1.0, "完了")
            status.update(label=f"完了しました。{n} レースの出馬表を保存しました", state="complete")
            st.rerun() if n and rerun else None
            return bool(n)  # 0件(枠順の発表前など)は、古い出馬表で予想し直さないよう失敗扱いにする


# 枠番の色(JRA の帽子の色)
BRACKET_COLORS = {1: ("#ffffff", "#222222"), 2: ("#222222", "#ffffff"), 3: ("#e8383d", "#ffffff"),
                  4: ("#2f6fdb", "#ffffff"), 5: ("#ffd400", "#222222"), 6: ("#2e9e5b", "#ffffff"),
                  7: ("#f39800", "#222222"), 8: ("#f19ec2", "#222222")}


def bracket_color(b) -> str:
    bg, fg = BRACKET_COLORS.get(b, (None, None))
    return f"background-color: {bg}; color: {fg}; text-align: center" if bg else ""


def mark_style(m) -> str:
    return "font-weight: 700; text-align: center" if m else ""


def race_picker(races, key: str):
    """競馬場のタブと 1R〜12R のボタンでレースを選ぶ(netkeiba のレース一覧に近い形)。

    選んだレースの行と、ボタンの下に続きを書ける枠を返す。
    """
    venues = list(dict.fromkeys(races["venue"]))
    with st.container(key="venue_tabs"):
        venue = st.segmented_control("競馬場", venues, default=venues[0], key=f"venue_{key}",
                                     label_visibility="collapsed", width="stretch") or venues[0]
    here = races[races["venue"] == venue]
    rounds = here["round"].astype(int).tolist()
    box = st.container(border=True, key="race_board")
    with box, st.container(key="round_grid"):
        rnd = st.segmented_control("レース", rounds, default=rounds[0], format_func=lambda r: f"{r}R",
                                   key=f"round_{key}_{venue}", label_visibility="collapsed",
                                   width="stretch") or rounds[0]
    return here[here["round"] == rnd].iloc[0], box


def race_head(race) -> None:
    """レース番号・名前・条件の見出し。"""
    st.html(gui.race_head_html(race))


def _show_gate_bias(conn, race, date: dt.date) -> None:
    """このコース・この A〜E コースでの、内・中・外の枠の過去の 3 着内率(参考)。"""
    table = factor_view.gate_bias(conn, race, date.isoformat())
    if table.empty:
        return
    with st.expander("枠の傾向(参考)", icon=":material/view_column:"):
        st.caption("内・中・外の枠の、過去の 3 着内率", help=TIPS["gate_bias"])
        h = gui_help.GATE_COLUMNS
        pct = lambda c: st.column_config.NumberColumn(format="percent", help=h[c])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "レース数": st.column_config.NumberColumn(format="%d", help=h["レース数"]),
            "内枠": pct("内枠"), "中枠": pct("中枠"), "外枠": pct("外枠"),
            "内−外": st.column_config.NumberColumn("内−外(pt)", format="%+.1f", help="内枠 − 外枠(ポイント)。プラスなら内の枠のほうが 3 着以内に来ている")})


def _show_same_day(conn, race, date: dt.date) -> None:
    """同じ日の前のレース(同じ競馬場・芝ダ)の展開。芝の状態や内外の有利不利は、後のレースほど変わる。"""
    today = factor_view.same_day_history(conn, race, date.isoformat())
    if today.empty:
        return
    st.markdown("**同じ日の前のレース**")
    st.markdown(factor_view.same_day_text(race.get("venue"), race.get("course_type"), today))
    shown = today.drop(columns=["race_id", "日付"])
    st.dataframe(shown, hide_index=True, width="stretch", column_config={
        "R": st.column_config.NumberColumn("R", format="%d"),
        "前半3F": st.column_config.NumberColumn(format="%.1f"), "後半3F": st.column_config.NumberColumn(format="%.1f"),
        "ペース差": st.column_config.NumberColumn(format="%+.1f", help="前半3F − 後半3F。プラスは後傾(スロー)、マイナスはハイペース"),
        "先行有利度": st.column_config.NumberColumn(format="percent", help="前に付けた馬の3着内率 − ほかの馬の率"),
        "内有利度": st.column_config.NumberColumn(format="percent", help="内の馬(馬番が前の3分の1)の3着内率 − 外の馬(後ろの3分の1)の率"),
        "勝ち馬": st.column_config.NumberColumn("勝ち馬(馬番)", format="%d"),
        "勝ち馬の位置": st.column_config.NumberColumn(format="%.2f", help="勝ち馬の最初のコーナーの位置 ÷ 頭数。0に近いほど前")})


def _show_race_flow(conn, race, one, date: dt.date) -> None:
    """このレースの展開の見立て(メンバーの脚質構成)と、同じコースの直近の展開。予想の展開適性の元になる。"""
    history = factor_view.course_history(conn, race, date.isoformat())
    flow = factor_view.forecast_race_flow(one, history)
    with st.expander("レース展開(脚質構成と同コースの直近)", icon=":material/timeline:", expanded=True):
        st.markdown(flow["text"], help=TIPS["race_flow"])
        names = {k: " ".join(str(n) for n in v) for k, v in flow["lineup"].items() if v}
        st.html('<div class="kb-marks">' + "".join(
            f'<span class="kb-mark"><b>{html.escape(k)}</b>{html.escape(v)}</span>' for k, v in names.items()) + "</div>")
        if not history.empty:
            shown = history.drop(columns=["race_id", "内有利度", "勝ち馬"]).copy()
            shown["日付"] = pd.to_datetime(shown["日付"]).dt.strftime("%m/%d")
            h = gui_help.FLOW_COLUMNS
            st.dataframe(shown, hide_index=True, width="stretch", column_config={
                "R": st.column_config.NumberColumn("R", format="%d", help=h["R"]),
                "前半3F": st.column_config.NumberColumn(format="%.1f", help=h["前半3F"]),
                "後半3F": st.column_config.NumberColumn(format="%.1f", help=h["後半3F"]),
                "ペース差": st.column_config.NumberColumn(format="%+.1f", help="前半3F − 後半3F。プラスは後傾(スロー)、マイナスはハイペース"),
                "先行有利度": st.column_config.NumberColumn(format="percent", help="前に付けた馬の3着内率 − ほかの馬の率"),
                "勝ち馬の位置": st.column_config.NumberColumn(format="%.2f", help="勝ち馬の最初のコーナーの位置 ÷ 頭数。0に近いほど前")})
        _show_same_day(conn, race, date)


def race_detail(conn, race, race_id: str, prediction, date: dt.date | None = None) -> None:
    """レース名・条件と出馬表。予想があれば印・勝率・期待値も出す。"""
    race_head(race)
    one = gui.race_entries(conn, race_id, prediction)
    if "mark" in one:
        marked = one[one["mark"] != ""].sort_values("mark", key=lambda m: m.map(MARK_RANK.get))
        st.html('<div class="kb-marks">' + "".join(
            f'<span class="kb-mark"><b>{m}</b>{n} {html.escape(str(h))}</span>'
            for m, n, h in zip(marked["mark"], marked["number"], marked["horse_name"])) + "</div>")
        if not marked.empty:
            st.link_button("netkeiba で印を付ける", mymark.mark_url(race_id, zip(marked["number"], marked["mark"])),
                           help="netkeiba の出馬表を開き、この印をマイ印に入れる"
                                "(ブラウザに scripts/netkeiba-mymark.user.js を入れておく)")
    points = factor_view.model_factor_points(one) if "mark" in one else pd.DataFrame(index=one.index)
    one = pd.concat([one, points], axis=1)
    # オッズ発売前は人気・オッズなどが None のまま(object 列)なので、数値にして空欄で見せる
    for c in ("win_odds", "popularity", "p_win_market", "ev_market", "ev_ability"):
        if c in one:
            one[c] = pd.to_numeric(one[c], errors="coerce")
    head = {"mark": PRED_COLUMNS["mark"], "star": PRED_COLUMNS["star"]} if "mark" in one else {}
    if "conf_mark" in one:  # ◆を付け始める前の予想には列がない
        head["conf_mark"] = PRED_COLUMNS["conf_mark"]
    cols = {**head, **ENTRY_COLUMNS, **(PRED_COLUMNS if prediction is not None else {})}
    # 要素ごとの勝率は、点数(0〜10点)で見せる。勝率そのものは、能力・オッズ込みの2列だけ残す
    for c, name in factor_view.MODEL_FACTORS.items():
        cols.pop(c, None)
        if f"pt_{c}" in one:
            cols[f"pt_{c}"] = st.column_config.NumberColumn(
                name, format="%.1f/10", help=f"{name}の要素だけで見た勝率を、このレースの中で0〜10点にした点数(最高の馬が10点)。"
                                          "8点以上に緑の色がつきます")
    if "factor_total" in one:
        # 総合スコアは馬名のすぐ右に置く
        at = list(cols).index("horse_name") + 1
        cols = {**dict(list(cols.items())[:at]), "factor_total": st.column_config.NumberColumn(
            "総合スコア", format="%.1f/100", help="各要素の点数の平均を100点満点にしたもの。モデルの勝率そのものではありません"),
            **dict(list(cols.items())[at:])}
    pt_cols = [c for c in cols if c.startswith("pt_")]
    main_cols = [c for c in cols if c not in pt_cols]  # PC の表のはじめの表示は主要な列だけ(要素ごとの点数は畳んだ先)
    styled = one[[c for c in main_cols if c in one]].style.map(bracket_color, subset=["bracket"])
    if "mark" in one:
        styled = styled.map(mark_style, subset=["mark"])
    if "factor_total" in main_cols:
        styled = styled.map(total_style, subset=["factor_total"])
    if prediction is None:
        st.caption("出馬表の見方", help=TIPS["entry_table"])
    else:
        st.caption("印と各列の見方", help=TIPS["race_table"])
    if prediction is not None and "factor_total" in one and one["factor_total"].notna().any():
        st.caption("印は能力のみの勝率順です。総合スコアは要素ごとの点数の平均で、印とは別物です。")
        if "mark" in one and one["mark"].notna().any():
            top = one.loc[one["factor_total"].idxmax()]
            if pd.notna(top["number"]) and not (isinstance(top["mark"], str) and top["mark"]):
                st.info(f"総合スコア1位は {int(top['number'])}番 {top['horse_name']} ですが、"
                        "印は勝率(能力)の高い順に付けるため、この馬には印が付いていません。",
                        icon=":material/info:")
    # 馬名の列までは、横にスクロールしても動かさない
    pinned = main_cols[:main_cols.index("horse_name") + 1]
    with st.container(key="kb_table"):  # スマホ幅では style.css で隠し、下のカードと切り替える
        st.dataframe(styled, hide_index=True, width="stretch",
                     column_config={k: ({**v, "pinned": True} if k in pinned else v)
                                    for k, v in cols.items() if k in main_cols})
        if pt_cols:
            with st.expander("要素ごとの点数", icon=":material/fact_check:"):
                st.dataframe(one[["number", "horse_name", *pt_cols]].style.map(point_style, subset=pt_cols),
                             hide_index=True, width="stretch",
                             column_config={c: cols[c] for c in ["number", "horse_name", *pt_cols] if c in cols})
    values = _race_factor_values(conn, date, race_id) if date is not None and "mark" in one else None
    reviews = factor_view.race_reviews(one, points, values) if "mark" in one else []
    st.html(race_cards_html(one, reviews))
    if reviews:
        with st.container(key="kb_reviews"):  # スマホ幅ではカードの詳細に寄せるので、こちらは隠す
            _reviews_block(reviews, race_id)


def _race_factor_values(conn, date: dt.date, race_id: str | None):
    """このレースの各馬の要素の値(factor_values)。計算できなければ None(見解は点数だけになる)。

    race_id が None のときは計算だけして(保存と画面のメモリに残す)、何も返さない。
    """
    ped_bucket = conn.execute("SELECT COUNT(*) FROM pedigree").fetchone()[0] // 500
    stamp = f"{gui.entries_summary(conn, date.isoformat())['fetched_at']}/{ped_bucket}"
    try:
        with st.spinner("各要素の値を計算しています"):
            values = _factor_values(st.session_state["db_path"], date.isoformat(), stamp)
    except ValueError:
        return None
    return None if race_id is None else values[values["race_id"] == race_id]


def review_html(rv: dict) -> str:
    """1頭の見解。まず勝率と印の理由、その下に要素ごとの点数・評価・根拠を並べる。"""
    rows = "".join(
        f'<div class="kb-rv-row"><div class="kb-rv-name">{html.escape(f["name"])}</div>'
        f'<div class="kb-rv-pt {"kb-rv-hi" if f["pt"] >= factor_view.STRONG_PT else "kb-rv-lo" if f["pt"] <= factor_view.WEAK_PT else ""}">'
        + ("" if "fit" in rv else f'<div class="kb-rv-score"><b>{f["pt"]:.1f}</b><i>/10</i></div>') +
        f'<div class="kb-rv-grade">{html.escape(f["grade"])}</div></div>'
        f'<div class="kb-rv-text">{html.escape(f["text"])}</div></div>' for f in rv["rows"])
    return (f'<div class="kb-review"><p class="kb-rv-summary">{html.escape(rv["summary"])}</p>{rows}</div>')


def _card_value(v) -> float | None:
    """カードに出す数値。欠けている(None・NaN・数値でない)なら None。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def race_cards_html(one: pd.DataFrame, reviews: list[dict]) -> str:
    """スマホ幅で出す、1頭1枚の予想表のカード。広い画面では style.css で隠し、上の表と切り替える。

    常時見せるのは印・馬番・馬名・総合スコア・勝率・期待値・単勝オッズ。
    要素ごとの点数と見解は details に畳む。DB 由来の文字列(馬名・騎手)はすべてエスケープする。
    常時見せる部分は .kb-card-top で包み、スマホ幅では style.css でカードの先頭に固定して出す
    (詳細を開いて読み進めても、その馬の情報が画面の上に残る)。
    """
    by_number = {int(rv["number"]): rv for rv in reviews}
    cards = []
    for _, r in one.iterrows():
        n = int(r["number"])
        mark = html.escape(r["mark"]) if "mark" in one and isinstance(r.get("mark"), str) else ""
        star = "★" if "star" in one and r.get("star") == "★" else ""
        conf = "◆" if "conf_mark" in one and r.get("conf_mark") == "◆" else ""  # 本命感は◎の隣(◎◆)に出す
        bracket = _card_value(r.get("bracket")) if "bracket" in one else None
        bg, fg = BRACKET_COLORS.get(int(bracket), (None, None)) if bracket is not None else (None, None)
        chip = (f'<span class="kb-card-no" style="background:{bg};color:{fg}">{n}</span>' if bg
                else f'<span class="kb-card-no">{n}</span>')
        nums = []
        if (total := _card_value(r.get("factor_total"))) is not None:
            nums.append(f"<span><i>総合スコア</i>{total:.1f}</span>")
        if (pa := _card_value(r.get("p_win_ability"))) is not None:
            nums.append(f"<span><i>勝率(能力)</i>{pa:.0%}</span>")
        if (pm := _card_value(r.get("p_win_market"))) is not None:
            nums.append(f"<span><i>勝率(オッズ込)</i>{pm:.0%}</span>")
        ev = _card_value(r.get("ev_market")) if "ev_market" in one else None
        if ev is None:
            ev = _card_value(r.get("ev_ability")) if "ev_ability" in one else None
        if ev is not None:
            nums.append(f"<span><i>期待値</i>{ev:.2f}</span>")
        if (odds := _card_value(r.get("win_odds"))) is not None:
            nums.append(f"<span><i>単勝</i>{odds:.1f}倍</span>")
        if (pop := _card_value(r.get("popularity"))) is not None:
            nums.append(f"<span><i>人気</i>{int(pop)}</span>")
        if "jockey" in one and isinstance(r.get("jockey"), str) and r["jockey"]:
            nums.append(f"<span><i>騎手</i>{html.escape(r['jockey'])}</span>")
        more = []
        pts = [(name, _card_value(r.get(f"pt_{c}"))) for c, name in factor_view.MODEL_FACTORS.items()]
        pts = [(name, v) for name, v in pts if v is not None]
        if pts:
            more.append('<div class="kb-card-pts">' + "".join(
                f"<div><span>{html.escape(name)}</span><b>{v:.1f}</b><i>/10</i></div>"
                for name, v in pts) + "</div>")
        if n in by_number:
            more.append(review_html(by_number[n]))
        details = (f'<details class="kb-card-more"><summary>要素の点数と見解</summary>{"".join(more)}</details>'
                   if more else "")
        cards.append(
            f'<div class="kb-card"><div class="kb-card-top"><div class="kb-card-head">'
            f'<span class="kb-card-mark">{mark}{conf}</span>{chip}'
            f'<span class="kb-card-name">{html.escape(str(r["horse_name"]))}</span>'
            f'<span class="kb-card-star">{star}</span></div>'
            f'<div class="kb-card-nums">{"".join(nums)}</div></div>{details}</div>')
    return f'<div class="kb-cards">{"".join(cards)}</div>'


def _review_expander(rv: dict, expanded: bool | None = None) -> None:
    title = f"{rv['mark']} {rv['number']} {rv['name']}".strip()
    with st.expander(f"{title} ― {rv['sub']}" if rv["sub"] else title,
                     expanded=bool(rv["mark"]) if expanded is None else expanded):
        st.html(review_html(rv))


@st.fragment
def _reviews_block(reviews: list[dict], race_id: str) -> None:
    """予想の見解。印のある馬ははじめから出し、印のない馬は選んだときだけ描く。

    全頭分をはじめから描くと開くたびに重くなるので、印のない馬は選択式にした。見解の内容は変えていない。
    この中だけの操作では、画面全体は再実行されない(fragment)。
    """
    st.subheader("予想の見解", anchor=False)
    st.caption("要素ごとの点数と、その根拠(過去の成績など)を書いています。"
               "印のある馬が先で、印のない馬は総合スコアの高い順です。点数はこのレース内の相対評価で、勝率そのものではありません。")
    for rv in reviews:
        if rv["mark"]:
            _review_expander(rv)
    others = {f"{rv['number']} {rv['name']}": rv for rv in reviews if not rv["mark"]}
    if others:
        pick = st.selectbox("印のない馬の見解", ["選んでください", *others], key=f"review_pick_{race_id}")
        if pick in others:
            _review_expander(others[pick], expanded=True)


def point_style(v) -> str:
    """要素の点数のセルの色。10点に近いほど濃い緑。"""
    if v != v or v is None or v < factor_view.STRONG_PT:
        return ""
    return ("background-color: rgba(46, 158, 91, 0.45); font-weight: 700" if v >= 9.95
            else "background-color: rgba(46, 158, 91, 0.2)")


def total_style(v) -> str:
    return "font-weight: 700; background-color: rgba(46, 158, 91, 0.12)"


# ---------------------------------------------------------------- ファクター
STATE_ICON = {"ready": ":material/check_circle:", "partial": ":material/timelapse:", "missing": ":material/block:"}


@st.cache_data(show_spinner=False)
def _factor_values(db_path: str, date: str, stamp: str):
    return factor_view.factor_values_cached(db.connect(db_path), date)


def _factor_config(cols, frame=None) -> dict:
    """列の見出し・説明・書式。frame を渡すと、下の一覧にない数値の列も小数2桁で出す(54.200000 のようにしない)。"""
    out = {}
    for col, label in cols:
        info, good = factor_view.COLUMN_INFO.get(col, (None, None))
        help_ = f"{info}({factor_view.GOOD_LABEL[good]}。上位の馬に色がつきます)" if good else info
        if col.endswith("_rate") or col.endswith("_top3_rate"):
            out[col] = st.column_config.NumberColumn(label, format="percent", help=help_)
        elif col in ("early_pos_rel_3", "inner_pos", "weight_ratio", "l3f_rank_3", "track_front_bias", "track_inner_bias",
                     "jockey_roi", "pace_diff_3", "prev_pace_diff", "l3f_vs_lap_3", "time_diff_5", "avg_finish_5",
                     "bw_vs_avg", "weight_change", "win_odds"):
            out[col] = st.column_config.NumberColumn(label, format="%.2f", help=help_)
        elif col in ("jockey_rank", "jockey_wins_year", "pair_n", "tj_n", "n_front_runners", "number", "bracket", "age",
                     "popularity", "body_weight", "body_weight_diff", "days_since_last", "distance_change", "class_change",
                     "prev_pop_gap"):
            out[col] = st.column_config.NumberColumn(label, format="%d", help=help_)
        elif frame is not None and col in frame and pd.api.types.is_numeric_dtype(frame[col]):
            out[col] = st.column_config.NumberColumn(label, format="%.2f", help=help_)
        else:
            out[col] = st.column_config.TextColumn(label, help=help_)
    return out


OVERALL_COLUMNS = ["mark", "star", "p_win_market", "p_win_ability", "ev_market", "ev_ability"]
OVERALL_HIGH = {"p_win_market", "p_win_ability", "ev_market", "ev_ability", "score"}
SCORE_CONFIG = {
    "score_rank": st.column_config.NumberColumn(
        "点数順位", format="%d位", width="small",
        help="総合点のレース内の順位。予想の印(◎○▲)ではありません。印は右の「印」(モデルの勝率)を見てください"),
    "score": st.column_config.NumberColumn(
        "総合点", format="%.1f", help="下の各列を、同じレースの中で0〜10点にして平均した100点満点の点数。人気・オッズは入れていません"),
}


def _factor_table(one, cols, extra=None):
    """各列の良い値の上位の馬に色をつける。1位は濃く、ほかは薄く。extra の列(予想の勝率・期待値)は馬名の右に入れる。"""
    df = one[[c for c, _ in cols]].copy()
    for c in df.columns:  # 文字の列の欠けは空欄にする(「None」と出さない)
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object).where(df[c].notna(), "")
    if extra is not None:
        df = pd.concat([df.iloc[:, :2], extra, df.iloc[:, 2:]], axis=1)

    def paint(col):
        good = "high" if col.name in OVERALL_HIGH else factor_view.COLUMN_INFO.get(col.name, (None, None))[1]
        rank = factor_view.top_rank(col, good)
        return ["" if r != r else "background-color: rgba(46, 158, 91, 0.45); font-weight: 700" if r == 1
                else "background-color: rgba(46, 158, 91, 0.2)" for r in rank]
    return df.style.apply(paint)


def _factor_legend(cols) -> str:
    """各列の見方の一覧(ヘルプページ用)。"""
    items = []
    for col, label in cols:
        info, good = factor_view.COLUMN_INFO.get(col, (None, None))
        if not info:
            continue
        tag = (f'<span class="kb-fl-good">{factor_view.GOOD_LABEL[good]}</span>' if good
               else '<span class="kb-fl-none">良し悪しなし</span>')
        items.append(f"<li><b>{html.escape(label)}</b>{tag}<span>{html.escape(info)}</span></li>")
    return '<ul class="kb-factor-legend">' + "".join(items) + "</ul>"


def page_factors() -> None:
    header("Factors", "ファクター",
           "出走馬ごとの予想ファクターを、数字や成績のまま見られます。どれも過去の結果だけから作った値です。")
    conn = connection()
    status = factor_view.section_status(conn)
    st.html('<div class="kb-factor-status">' + "".join(
        f'<div class="kb-fs kb-fs-{s["state"]}"><b>{html.escape(s["name"])}</b><span>{html.escape(s["text"])}</span></div>'
        for s in status) + "</div>")

    today = dt.date.today()
    with st.container(border=True):
        date = shared_date("factor_date", gui.next_race_day(today))
        info = gui.entries_summary(conn, date.isoformat())
        if not info["races"]:
            st.caption(":material/info: この日の出馬表をまだ取得していません。「予想」ページで取得すると、ここで見られます。")
            return
        st.caption(f":material/check_circle: 取得済み {info['races']} レース・{info['horses']} 頭")
    races = gui.day_races(conn, date.isoformat())
    race, box = race_picker(races, key=f"factor_{date}")
    # 血統を取得している間も、500頭ふえるごとにだけ計算し直す(開くたびに全履歴の特徴量を作り直さないため)
    ped_bucket = conn.execute("SELECT COUNT(*) FROM pedigree").fetchone()[0] // 500
    if st.button("最新のデータで計算し直す", icon=":material/refresh:", help="血統などを取得したあと、すぐ反映したいときに押します"):
        _factor_values.clear()
    try:
        with st.spinner("ファクターを計算しています(同じ日は2回目から速くなります)"):
            values = _factor_values(st.session_state["db_path"], date.isoformat(), f"{info['fetched_at']}/{ped_bucket}")
    except ValueError as e:
        st.error(str(e))
        return
    one = values[values["race_id"] == race["race_id"]]
    with box:
        race_head(race)
        _show_race_flow(conn, race, one, date)
        _show_gate_bias(conn, race, date)
    tabs = st.tabs(["総合"] + [s["name"] for s in status])
    with tabs[0]:
        cols = [("number", "馬番"), ("horse_name", "馬名")] + factor_view.SUMMARY["cols"]
        cols = [c for c in cols if c[0] in one]
        cfg = {"number": st.column_config.NumberColumn("馬番", format="%d", pinned=True),
               "horse_name": st.column_config.TextColumn("馬名", pinned=True), **_factor_config(cols, one)}
        scored = factor_view.score_race(one)
        top = scored.sort_values("score", ascending=False, kind="stable").head(5)  # 点数の上位5頭(印ではない)
        st.html('<div class="kb-marks">' + "".join(
            f'<span class="kb-mark"><b>点数{int(scored.loc[i, "score_rank"])}位</b>{int(one.loc[i, "number"])} '
            f'{html.escape(str(one.loc[i, "horse_name"]))} {scored.loc[i, "score"]:.1f}</span>'
            for i in top.index) + "</div>")
        st.caption("表の見方と総合点", help=TIPS["factor_overall"])
        extra = scored[["score_rank", "score"]]
        cfg.update(SCORE_CONFIG)
        pred = get_prediction(conn, date)
        if pred is not None and pred[0] == date:
            got = pred[1].loc[pred[1]["race_id"] == race["race_id"], ["number", *OVERALL_COLUMNS]]
            got = got.dropna(axis=1, how="all")
            if len(got.columns) > 1:
                model = one[["number"]].merge(got, on="number", how="left").drop(columns=["number"])
                model.index = one.index
                extra = pd.concat([extra, model], axis=1)
                cfg.update({c: PRED_COLUMNS[c] for c in model.columns})
        st.dataframe(_factor_table(one, cols, extra), hide_index=True, width="stretch", column_config=cfg)
        with st.expander("点数の内訳", icon=":material/calculate:"):
            labels = dict(factor_view.score_columns())
            pts = scored[[c for c in scored if c.startswith("pt_")]].rename(columns=lambda c: labels.get(c[3:], c))
            st.dataframe(pd.concat([one[["number", "horse_name"]].rename(columns={"number": "馬番", "horse_name": "馬名"}),
                                    pts.round(1), scored[["score"]].rename(columns={"score": "総合点"})], axis=1)
                         .sort_values("総合点", ascending=False), hide_index=True, width="stretch")
    for i, (tab, section, st_) in enumerate(zip(tabs[1:], factor_view.SECTIONS, status)):
        with tab:
            if st_["state"] == "missing":
                st.warning(st_["text"], icon=":material/block:")
            elif st_["state"] == "partial":
                st.info(st_["text"], icon=":material/timelapse:")
            if not section["cols"]:
                continue
            cols = [("number", "馬番"), ("horse_name", "馬名")] + [c for c in section["cols"] if c[0] not in ("number", "jockey")]
            if section["name"] == "騎手・厩舎":
                cols.insert(2, ("jockey", "騎手"))
            cols = list(dict.fromkeys(c for c in cols if c[0] in one))
            cfg = {"number": st.column_config.NumberColumn("馬番", format="%d", pinned=True),
               "horse_name": st.column_config.TextColumn("馬名", pinned=True), **_factor_config(cols, one)}
            st.caption("表の見方", help=section["note"] + TIPS["factor_section"] + gui_help.link(f"factors-{i}"))
            st.dataframe(_factor_table(one, cols), hide_index=True, width="stretch", column_config=cfg)


# ---------------------------------------------------------------- 過去レース
def page_past_races() -> None:
    header("Past races", "過去レース",
           "出走馬ごとに過去走の評価をまとめ、そこから今回のレースでどう評価できるかの見込みを示します。"
           "どれも対象日より前の結果だけを使っています。")
    conn = connection()
    today = dt.date.today()
    with st.container(border=True):
        date = shared_date("past_date", gui.next_race_day(today))
        info = gui.entries_summary(conn, date.isoformat())
        if not info["races"]:
            st.caption(":material/info: この日の出馬表をまだ取得していません。「予想」ページで取得すると、ここで見られます。")
            return
        st.caption(f":material/check_circle: 取得済み {info['races']} レース・{info['horses']} 頭")
    races = gui.day_races(conn, date.isoformat())
    race, box = race_picker(races, key=f"past_{date}")
    with box:
        race_head(race)
    limit = st.select_slider("さかのぼる走数", [3, 5, 10, 20], value=5, key="past_limit")
    horses = past_races.horse_past_races(conn, race["race_id"], limit)
    ranked = sorted(horses, key=lambda h: (h["rank"] is None, h["rank"] or 0, h["number"]))
    st.html('<div class="kb-marks">' + "".join(
        f'<span class="kb-mark"><b>{h["rank"]}位</b>{h["number"]} {html.escape(str(h["horse_name"]))} {h["rating"]:.0f}点</span>'
        for h in ranked if h["rank"] is not None and h["rank"] <= 5) + "</div>")
    st.caption("今回の見込みの決め方", help=TIPS["past_eval"])
    outlook_cfg = {c: st.column_config.TextColumn(c, help=t) for c, t in gui_help.PAST_OUTLOOK_COLUMNS.items()}
    outlook_cfg["評価点"] = st.column_config.NumberColumn("評価点", help=gui_help.PAST_OUTLOOK_COLUMNS["評価点"], format="%.0f")
    st.dataframe(pd.DataFrame([{
        "順位": h["rank"], "馬番": h["number"], "馬名": h["horse_name"], "今回の見込み": h["outlook"],
        "評価点": h["rating"], "信頼度": h["confidence"], "対戦成績": h["h2h"],
        "上積み": "、".join(h["plus"]), "不安": "、".join(h["minus"])} for h in ranked]),
        hide_index=True, width="stretch", column_config=outlook_cfg)
    past_cfg = {c: st.column_config.TextColumn(c, help=t) for c, t in gui_help.PAST_COLUMNS.items()}
    past_cfg["評価"] = st.column_config.NumberColumn("評価", help=gui_help.PAST_COLUMNS["評価"], format="%.0f")
    past_cfg["今回への重み"] = st.column_config.NumberColumn("今回への重み", help=gui_help.PAST_COLUMNS["今回への重み"],
                                                       format="percent")
    for h in horses:
        runs = h["runs"]
        label = f"{h['number']} {h['horse_name']} ― {h['outlook']}"
        if h["rank"] is not None:
            label += f"({h['rank']}位・{h['rating']:.0f}点)"
        with st.expander(label, expanded=False):
            st.markdown(h["verdict"])
            if runs.empty:
                continue
            st.dataframe(runs[["日付", "レース", "条件", "結果", "上がり順", "人気", "評価", "kind", "重み"]]
                         .rename(columns={"kind": "今回との近さ", "重み": "今回への重み"}),
                         hide_index=True, width="stretch", column_config=past_cfg)
            for _, r in runs.iterrows():
                st.markdown(f"- **{r['日付']} {r['レース']}**({r['kind']}) {r['見解']}")


# ---------------------------------------------------------------- 相関図
@st.cache_data(show_spinner=False, max_entries=4)
def _kankei_runs(db_path: str, end: str, years: int, stamp: int):
    """stamp(結果の行数)が変われば読み直す。"""
    from keibaai import kankei
    with contextlib.closing(db.connect(db_path)) as conn:
        return kankei.load_runs(conn, end, years)


def _share(v) -> str:
    return "—" if v != v else f"{v:.1%}"


def page_kankei() -> None:
    from keibaai import kankei

    header("Relations", "相関図",
           "騎手・厩舎・馬主のつながりを、期間中の騎乗数から図にします。シェアは騎手側と厩舎側の両方から数えます。")
    conn = connection()
    first, last = gui.date_bounds(conn)
    if first is None:
        with st.container(border=True):
            st.markdown("#### まだデータがありません")
            st.page_link(PAGES["collect"], label="取得へ", icon=":material/arrow_forward:")
        return
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        kind_label = c1.segmented_control("中心", ["騎手", "調教師"], default="騎手", key="kk_kind") or "騎手"
        end = c2.date_input("集計の最終日", last, min_value=first, max_value=last, format="YYYY/MM/DD", key="kk_end")
        years = c3.selectbox("期間", [1, 2, 3], index=2, format_func=lambda y: f"過去{y}年", key="kk_years")
    kind = "jockey" if kind_label == "騎手" else "trainer"
    other_label = "調教師" if kind == "jockey" else "騎手"
    stamp = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    runs = _kankei_runs(st.session_state["db_path"], end.isoformat(), years, stamp)
    plist = kankei.people(runs, kind, end.isoformat())
    if plist.empty:
        st.info("この期間に該当する人がいません。", icon=":material/info:")
        return
    labels = dict(zip(plist["id"], [f"{n}({c:,})" for n, c in zip(plist["name"], plist["n"])]))
    pid = st.selectbox(f"{kind_label}を選ぶ(名前を打つと絞り込めます)", list(labels), format_func=labels.get,
                       key=f"kk_pick_{kind}")
    rel = kankei.relations(runs, kind, pid)
    note = f"期間中 {kankei.MIN_RIDES} 騎乗以上で、直近1年にも騎乗がある騎手" if kind == "jockey" else "直近1年に出走がある調教師"
    st.caption(f"{(end.replace(year=end.year - years) + dt.timedelta(days=1)):%Y/%m/%d}〜{end:%Y/%m/%d}"
               f"・取消と除外は除く・一覧は{note}({len(plist)}人)")
    stats = [("騎乗数" if kind == "jockey" else "出走数", f"{rel['n']:,}"), ("1着", f"{rel['wins']:,}"),
             ("3着内率", _share(rel["top3_rate"])), (f"組んだ{other_label}", f"{len(rel['inner'])}")]
    st.html('<div class="kb-stats">' + "".join(
        f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in stats) + "</div>")

    inner, outer = rel["inner"], rel["outer"]
    choices = [None] + [("inner", p) for p in inner.index] + [("outer", o) for o in outer.index]
    names = {("inner", p): f"{other_label}: {n}" for p, n in zip(inner.index, inner["name"])}
    names.update({("outer", o): f"馬主: {o}" for o in outer.index})
    left, right = st.columns([3, 2], gap="large")
    with right:
        pick = st.selectbox("強調するつながり", choices, format_func=lambda k: "(すべて表示)" if k is None else names[k],
                            key=f"kk_hl_{kind}_{pid}")
        if pick is not None:
            ring, key = pick
            r = (inner if ring == "inner" else outer).loc[key]
            side = other_label if ring == "inner" else "馬主"
            with st.container(border=True):
                st.markdown(f"**{html.escape(rel['name'])} × {html.escape(str(r['name']))}** {int(r['n']):,}回")
                st.html('<div class="kb-stats">' + "".join(
                    f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in [
                        (f"{kind_label}から見て・{int(r['rank_center'])}位", _share(r["share_center"])),
                        (f"{side}から見て・{int(r['rank_partner'])}位", _share(r["share_partner"])),
                        ("1着", f"{int(r['wins'])}"), ("3着内率", _share(r["top3_rate"]))]) + "</div>")
                st.caption(f"{rel['name']}の{'騎乗' if kind == 'jockey' else '出走'}のうち {_share(r['share_center'])} が"
                           f"この相手、{r['name']}の出走のうち {_share(r['share_partner'])} が{rel['name']}です。")
                parts = kankei.breakdown(runs, rel, pick)
                if not parts.empty:
                    st.caption("内訳(" + ("馬主別" if ring == "inner" else f"{other_label}別") + ")")
                    st.dataframe(parts, hide_index=True, width="stretch", column_config={
                        "name": st.column_config.TextColumn("相手"), "n": st.column_config.NumberColumn("回数", format="%d")})
        else:
            st.caption("上で選ぶと、そのつながりだけを図で濃く出し、両方向のシェアと内訳をここに出します。")
        st.html(kankei.legend_html())
    with left:
        st.html(kankei.diagram_img(rel, pick, "dark" if st.context.theme.type == "dark" else "light"))

    share_cfg = lambda label, t: st.column_config.NumberColumn(label, format="percent", help=t)
    rank_cfg = lambda label, t: st.column_config.NumberColumn(label, format="%d位", help=t)
    for title, table, side in [(f"{other_label}とのつながり", inner, other_label), ("馬主とのつながり", outer, "馬主")]:
        st.subheader(title, anchor=False)
        cols = ["name", "n", "share_center", "rank_center", "share_partner", "rank_partner", "wins", "top3_rate"]
        if side == "馬主":
            cols.insert(1, "group")
        st.dataframe(table[cols], hide_index=True, width="stretch", column_config={
            "name": st.column_config.TextColumn(side),
            "group": st.column_config.TextColumn("系統", help="馬主名から分けた目安"),
            "n": st.column_config.NumberColumn("回数", format="%d", help="期間中に組んだ回数"),
            "share_center": share_cfg(f"{kind_label}から見たシェア", f"{rel['name']}の全体のうち、この相手の割合"),
            "rank_center": rank_cfg("順位", f"{rel['name']}から見て、何番目に多い相手か"),
            "share_partner": share_cfg(f"{side}から見たシェア", f"この{side}の全出走のうち、{rel['name']}の割合"),
            "rank_partner": rank_cfg("順位 ", f"この{side}から見て、{rel['name']}が何番目に多いか(1位なら図に金の輪)"),
            "wins": st.column_config.NumberColumn("1着", format="%d"),
            "top3_rate": share_cfg("3着内率", "この組での3着以内の割合")})


# ---------------------------------------------------------------- 買い方(1レース)
ALLOCATIONS = ["ケリー基準で配分", "配分なし(同額)"]
KELLY_CHOICES = {"半分(おすすめ)": 0.5, "4分の1(控えめ)": 0.25, "全部(攻めすぎ注意)": 1.0}
BET_MODES = ["自分の印から", "AIにおまかせ"]


@st.fragment
def _bets_from_marks(date: dt.date, table) -> None:
    """買い方の「自分の印から」。この中だけの操作では、画面全体は再実行されない(fragment)。

    接続はこの中で開く。fragment の再実行は別のスレッドで走るので、外で開いた接続は使い回せない。
    """
    bets_from_marks(db.connect(st.session_state["db_path"]), date, table)


@st.fragment
def _bets_auto(date: dt.date, pred) -> None:
    """買い方の「AIにおまかせ」。この中だけの操作では、画面全体は再実行されない(fragment)。

    接続はこの中で開く(_bets_from_marks と同じ理由)。
    """
    bets_auto(db.connect(st.session_state["db_path"]), date, pred)


def page_bets() -> None:
    header("Bets", "買い方",
           "出馬表に自分で印を付けると、最新のオッズから、おすすめの券種・買い目と資金の配分を出します。"
           "AI の予想だけで期待値の高い買い目を出すこともできます。")
    conn = connection()
    today = dt.date.today()
    first = st.session_state.get("prediction")
    date = shared_date("bets_date", first[0] if first else gui.next_race_day(today))
    pred = get_prediction(conn, date)
    mode = st.segmented_control("出し方", BET_MODES, default=BET_MODES[0], key="bets_mode", width="stretch",
                                help="自分の印から: 付けた印で買い目を組み、資金の配分を出す。"
                                     "AIにおまかせ: 予想の勝率から、全券種で期待値の高い買い目を選ぶ") or BET_MODES[0]
    if mode == BET_MODES[0]:
        _bets_from_marks(date, pred[1] if pred and pred[0] == date else None)
    else:
        _bets_auto(date, pred)


def bets_from_marks(conn, date: dt.date, table) -> None:
    """出馬表に付けた印から、券種ごとの買い目と配分を出す。オッズはボタンを押したときに最新のものを取る。"""
    races = gui.day_races(conn, date.isoformat())
    if races.empty:
        with st.container(border=True):
            st.markdown("#### この日の出馬表がありません")
            st.caption("「予想」ページで、この日の出馬表を取得してから戻ってください。")
        return
    race, box = race_picker(races, key=f"marks_{date}")
    rid = race["race_id"]
    with box:
        race_head(race)
        marks = mark_editor(conn, rid, table)
        budget = st.number_input("このレースに使う金額(円)", 100, 1_000_000, 3_000, 100, key="marks_budget",
                                 help=TIPS["mark_alloc"])
    if list(marks.values()).count("◎") != 1:
        st.info("◎ を1頭付けると、買い目を出せます。○▲は2着候補、△☆は3着までの相手です(△☆は何頭でも)。",
                icon=":material/edit:")
        return

    st.subheader("最新オッズで計算", anchor=False)
    with st.container(border=True):
        store = st.session_state.setdefault("mark_odds", {})
        got = store.get(rid)
        label = "最新オッズを取り直して計算" if got else "最新オッズを取得して計算"
        if st.button(label, type="primary", icon=":material/refresh:"):
            try:
                with st.spinner("最新のオッズを取得しています(全券種。30秒ほど)"):
                    odds = gui.fetch_bet_odds(Fetcher(cache_dir=st.session_state["cache_dir"]), rid, conn=conn)
                if table is not None and rid in set(table["race_id"]):
                    blends = st.session_state.setdefault("blends", {})
                    if date not in blends:
                        with st.spinner("モデルとオッズの混ぜ方を決めています(初回だけ数分かかります)"):
                            blends[date] = gui.blend_for(conn, date)
                store[rid] = got = (odds, dt.datetime.now())
            except (ValueError, RuntimeError) as e:
                st.error(str(e))
        if not got:
            st.caption(":material/info: ボタンを押すと、このレースの全券種のオッズを取ってから計算します。"
                       "PC では JRA-VAN の速報オッズ、それ以外では netkeiba から取ります。")
            return
        odds, at = got
        blend = st.session_state.get("blends", {}).get(date)
        try:
            if table is not None and blend is not None and rid in set(table["race_id"]):
                probs = gui.mixed_probs(table, rid, odds, blend)
                source = "予想の勝率(オッズ込みのモデル)と、いまのオッズの確率を混ぜた勝率"
            else:
                probs = gui.market_probs(odds)
                source = "単勝オッズから出した勝率(この日を予想すると、モデルの勝率も混ぜます)"
            sums, prob = betting.mark_summaries([int(n) for n in probs["number"]], probs["p_win"].to_numpy(), odds,
                                                marks)
        except ValueError as e:
            st.warning(str(e), icon=":material/block:")
            return
        st.caption(f":material/schedule: オッズは {at:%H:%M} に取得しました。確率は{source}です。")
    if not sums:
        st.warning("印の買い目にオッズがありません(発売前の可能性があります)。", icon=":material/block:")
        return

    st.subheader("券種ごとの比較", anchor=False, help=TIPS["mark_kinds"])
    best = betting.recommend(sums)
    kinds = pd.DataFrame([{"おすすめ": "★" if i == best else "", "券種": s.kind, "点数": len(s.bets),
                           "的中確率": s.hit_prob, "合成オッズ": s.synthetic, "期待回収率": s.expected_return,
                           "外した点数": s.dropped, "金額": budget if i == best else 0} for i, s in enumerate(sums)])
    st.caption(f":material/edit: 「金額」の列に、券種ごとに買う金額を入れてください。はじめは、おすすめの券種(★)に{budget:,}円を入れています。")
    # 使う金額や券種が変わったら、金額の列をはじめの値に戻す
    edited = st.data_editor(kinds, hide_index=True, width="stretch", key=f"marks_kinds_{rid}_{budget}_{len(sums)}",
                            disabled=[c for c in kinds.columns if c != "金額"], column_config=KIND_COLUMNS)
    amounts = [int(a) if a == a and a is not None else 0 for a in edited["金額"]]
    chosen = [(s, a) for s, a in zip(sums, amounts) if a >= betting.UNIT]
    entered = sum(a for _, a in chosen)
    if entered > budget:
        st.warning(f"券種ごとの金額の合計({entered:,}円)が、このレースに使う金額({budget:,}円)を超えています。",
                   icon=":material/warning:")
    if not chosen:
        st.info("金額を入れた券種がありません(100円以上)。", icon=":material/edit:")
        return
    plan = betting.equal_payout_plan([s for s, _ in chosen], prob, budget, [a for _, a in chosen])
    st.subheader("買い目と金額", anchor=False)
    show_mark_plan(plan)


NO_MARK = "－"  # 印なし(空欄だと表に None と出るため)


def mark_editor(conn, race_id: str, table) -> dict[int, str]:
    """出馬表の印の欄を編集する。変えた印はすぐ DB に保存する。{馬番: 印} を返す。"""
    one = gui.race_entries(conn, race_id, table)
    saved = gui.load_user_marks(conn, race_id)
    ai = {int(n): m for n, m in zip(one["number"], one["mark"]) if m} if "mark" in one else {}
    df = pd.DataFrame({"mark": [saved.get(int(n), NO_MARK) for n in one["number"]]})
    df = pd.concat([df, one[[c for c in ["number", "bracket", "horse_name", "jockey", "win_odds", "popularity"]
                             if c in one]].reset_index(drop=True)], axis=1)
    if ai:
        df["ai_mark"] = [ai.get(int(n), "") for n in one["number"]]
    key = f"mark_edit_{race_id}"
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("AI の印を入れる", icon=":material/content_copy:", disabled=not ai, key=f"ai_{race_id}",
                 help="「予想」ページで予想した印を、自分の印としてそのまま入れます" if ai else "この日を予想すると使えます"):
        gui.save_user_marks(conn, race_id, ai)
        st.session_state.pop(key, None)
        st.rerun(scope="fragment")  # 編集欄だけ描き直す(買い方の fragment の中から呼ばれる)
    if c2.button("印を消す", icon=":material/backspace:", disabled=not saved, key=f"clear_{race_id}"):
        gui.save_user_marks(conn, race_id, {})
        st.session_state.pop(key, None)
        st.rerun(scope="fragment")  # 編集欄だけ描き直す(買い方の fragment の中から呼ばれる)
    edited = st.data_editor(
        df.style.map(bracket_color, subset=["bracket"]) if "bracket" in df else df, key=key, hide_index=True,
        width="stretch", height=35 * (len(df) + 1) + 3, disabled=[c for c in df.columns if c != "mark"],
        column_config={
            "mark": st.column_config.SelectboxColumn("印", options=[NO_MARK, *MARK_ORDER], width="small",
                                                     required=True, help=TIPS["user_marks"]),
            **{k: v for k, v in ENTRY_COLUMNS.items() if k in df},
            "ai_mark": st.column_config.TextColumn("AIの印", width="small", help="「予想」ページの印(参考)")})
    marks = {int(n): m for n, m in zip(edited["number"], edited["mark"]) if m in MARK_ORDER}
    if marks != saved:
        gui.save_user_marks(conn, race_id, marks)
    if marks:
        order = sorted(marks.items(), key=lambda x: (MARK_RANK[x[1]], x[0]))
        names = dict(zip(one["number"].astype(int), one["horse_name"]))
        st.html('<div class="kb-marks">' + "".join(
            f'<span class="kb-mark"><b>{m}</b>{n} {html.escape(str(names.get(n, "")))}</span>' for n, m in order) + "</div>")
    return marks


def show_mark_plan(plan) -> None:
    if not plan.bets:
        st.warning(plan.note, icon=":material/block:")
        if plan.top_ev:
            st.caption("参考: 期待値の高かった印の買い目")
            st.dataframe(gui.plan_table(plan.top_ev).drop(columns=["金額", "的中時の払戻"]), hide_index=True,
                         width="stretch", column_config=BET_COLUMNS)
        return
    pays = [b.stake * b.odds for b in plan.bets]
    pct = lambda x: f"{x:.0%}"
    stats = [("合計金額", f"{plan.total:,}円"), ("どれか的中", pct(plan.hit_prob)),
             ("当たったときの払戻", f"{min(pays):,.0f}〜{max(pays):,.0f}円"), ("期待回収率", pct(plan.expected_return))]
    st.html('<div class="kb-stats">' + "".join(
        f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in stats) + "</div>")
    if plan.note:
        st.caption(f":material/info: {plan.note}")
    if min(pays) < plan.total:
        st.caption(":material/warning: 払戻が合計金額に届かない買い目があります(当たってもトリガミ)。")
    st.dataframe(gui.plan_table(plan.bets), hide_index=True, width="stretch", column_config=BET_COLUMNS)


KIND_COLUMNS = {
    "おすすめ": st.column_config.TextColumn("", width="small",
                                         help="的中確率10%以上の券種のうち、期待回収率がいちばん高いもの"),
    "券種": st.column_config.TextColumn("券種"),
    "点数": st.column_config.NumberColumn("点数", format="%d", help="印から組んだ買い目のうち、オッズのある点数"),
    "的中確率": st.column_config.NumberColumn("的中確率", format="percent", help="どれか1つでも当たる確率"),
    "合成オッズ": st.column_config.NumberColumn("合成オッズ", format="%.2f",
                                           help="どれが当たっても同じ払戻になるように買ったときの、払戻 ÷ 合計金額。1未満はトリガミ"),
    "期待回収率": st.column_config.NumberColumn("期待回収率", format="percent",
                                           help="合成オッズ × 的中確率。確率が正しいときの、払戻の期待値 ÷ 合計金額"),
    "外した点数": st.column_config.NumberColumn("外した点数", format="%d", help="トリガミを避けるために外した、オッズの低い買い目の数"),
    "金額": st.column_config.NumberColumn("金額(円)", min_value=0, max_value=1_000_000, step=100, format="%d",
                                        help="この券種に使う金額。0なら買わない。どれが当たっても同じ払戻になるように、100円単位で配分します"),
}


def bets_auto(conn, date: dt.date, pred) -> None:
    """AI の予想の勝率から、全券種で期待値の高い買い目を選ぶ(これまでの買い方)。"""
    if pred is None or pred[0] != date:
        info = gui.entries_summary(conn, date.isoformat())
        with st.container(border=True):
            if not info["races"]:
                st.markdown("#### この日の出馬表がありません")
                st.caption("「予想」ページで、この日の出馬表とオッズを取得してから戻ってください。")
                return
            st.caption(f":material/info: 取得済み {info['races']} レース・{info['horses']} 頭。まだ予想していません。")
            if st.button("この日を予想する", type="primary", icon=":material/insights:"):
                if run_prediction(conn, date):
                    st.rerun(scope="app")  # fragment の中からは画面全体を回し直す(予想ができたので、買い方を作れる状態にする)
        return
    date, table = pred
    races = gui.day_races(conn, date.isoformat())
    races = races[races["race_id"].isin(set(table["race_id"]))]
    if races.empty:
        st.info("予想のあるレースがありません。")
        return
    single = st.segmented_control("範囲", SCOPES, default=SCOPES[0], key="bets_scope", width="stretch") == SCOPES[1]
    race = None
    if single:
        race, box = race_picker(races, key=f"bets_{date}")
        with box:
            race_head(race)
    c1, c2, c3 = st.columns(3)
    mode = st.segmented_control("資金配分", ALLOCATIONS, default=ALLOCATIONS[0], key="bets_alloc", width="stretch",
                                help="ケリー基準は、期待値の高い買い目ほど多く張る配分。配分なしは、期待値の高い順に、どの買い目も同じ金額ずつ買う") or ALLOCATIONS[0]
    equal = mode == ALLOCATIONS[1]
    bankroll = c1.number_input("使える資金(円)", 100, 10_000_000, 100_000, 100,
                               help="配分を決める元になる資金です。全レースのときは、1日で使う合計の上限になります")
    cap = c2.number_input("1レースの上限(円)", 100, 1_000_000, 10_000, 100,
                          help="1つのレースに使う金額の上限。全レースのときは、残りの資金をレース数で割った額も超えません")
    if equal:
        stake = c3.number_input("1点の金額(円)", 100, 1_000_000, 100, 100,
                                help="どの買い目にも同じ金額を張る。上限まで、期待値の高い買い目から買う")
        kelly = 0.5
    else:
        stake = 0
        kelly = KELLY_CHOICES[c3.selectbox("賭け方の強さ", list(KELLY_CHOICES),
                                           help="資金が長い目で最も増える配分(ケリー基準)を、どれだけ抑えるか")]
    n = 1 if single else len(races)
    st.caption(f":material/info: 1レースごとに全券種のオッズを取るので、6回アクセスします(30秒ほど)。"
               f"{'' if single else f'全{n}レースで約{n * 30 // 60 + 1}分かかります。'}初回は、混ぜ方を決めるのに数分かかります。")
    if st.button("買い方を出す" if single else "全レースの買い方を出す", type="primary", icon=":material/calculate:"):
        try:
            blends = st.session_state.setdefault("blends", {})
            if date not in blends:
                with st.spinner("モデルとオッズの混ぜ方を決めています(数分かかります)"):
                    blends[date] = gui.blend_for(conn, date)
            targets = races if single is False else races[races["race_id"] == race["race_id"]]
            plans = plan_races(table, targets, blends[date], bankroll, cap, kelly, stake)
            st.session_state["bet_plans"] = (date, single, plans, blends[date])
        except (ValueError, RuntimeError) as e:
            st.error(str(e))
    saved = st.session_state.get("bet_plans")
    if not saved or saved[0] != date or saved[1] != single:
        return
    _, _, plans, blend = saved
    if single:
        if race["race_id"] not in plans:
            return
        show_plan(plans[race["race_id"]], blend)
        return
    show_day_plans(races, plans, blend)


def plan_races(table, targets, blend, bankroll: int, cap: int, kelly: float, equal_stake: int = 0) -> dict:
    """レースごとの買い方を出す。{race_id: (買い方 または 理由の文字列, レース名)}。

    複数レースのときは、残りの資金をレース数で割った額を1レースの上限にして、合計が資金を超えないようにする。
    """
    out = {}
    remaining = bankroll
    bar = st.progress(0.0, text="オッズを取得しています")
    fetcher = Fetcher(cache_dir=st.session_state["cache_dir"])
    rows = list(targets.itertuples())
    for i, r in enumerate(rows):
        label = f"{r.venue}{int(r.round)}R"
        bar.progress(i / len(rows), text=f"{label} のオッズを取得しています({i + 1}/{len(rows)})")
        if remaining < betting.UNIT:
            out[r.race_id] = ("資金を使い切りました", label)
            continue
        share = max(betting.UNIT, remaining // (len(rows) - i) // betting.UNIT * betting.UNIT)
        try:
            odds = gui.fetch_bet_odds(fetcher, r.race_id, conn=connection())
            plan, _ = gui.bet_plan_for(table, r.race_id, odds, blend, bankroll, min(cap, share, remaining), kelly,
                                     equal_stake)
        except (ValueError, RuntimeError) as e:
            out[r.race_id] = (str(e), label)
            continue
        out[r.race_id] = (plan, label)
        remaining -= plan.total
    bar.empty()
    return out


def show_day_plans(races, plans: dict, blend) -> None:
    rows, total, expected = [], 0, 0.0
    for r in races.itertuples():
        got = plans.get(r.race_id)
        if got is None:
            continue
        plan, label = got
        if isinstance(plan, str):
            rows.append({"レース": label, "結果": plan, "合計金額": 0, "どれか的中": None, "期待回収率": None})
        elif not plan.bets:
            rows.append({"レース": label, "結果": "見送り", "合計金額": 0, "どれか的中": None, "期待回収率": None})
        else:
            total += plan.total
            expected += plan.expected_profit
            rows.append({"レース": label, "結果": f"{len(plan.bets)}点", "合計金額": plan.total,
                         "どれか的中": plan.hit_prob, "期待回収率": plan.expected_return})
    stats = [("買うレース", f"{sum(1 for r in rows if r['合計金額'])}/{len(rows)}"), ("合計金額", f"{total:,}円"),
             ("期待収支", f"{expected:+,.0f}円")]
    st.html('<div class="kb-stats">' + "".join(
        f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in stats) + "</div>")
    st.caption("この表の見方", help=TIPS["day_plans"])
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "レース": st.column_config.TextColumn("レース", help="競馬場とレース番号"),
        "結果": st.column_config.TextColumn("結果", help="買う点数。見送りは、期待値が1を超え的中確率が3%以上の買い目がなかったレース"),
        "合計金額": st.column_config.NumberColumn("合計金額(円)", format="%d", help="そのレースで買う金額の合計"),
        "どれか的中": st.column_config.NumberColumn("どれか的中", format="percent", help="買った買い目のどれか1つでも当たる確率"),
        "期待回収率": st.column_config.NumberColumn("期待回収率", format="percent", help="予想が当たっている前提の、払戻の期待値 ÷ 買った金額")})
    for r in races.itertuples():
        got = plans.get(r.race_id)
        if got is None or isinstance(got[0], str) or not got[0].bets:
            continue
        with st.expander(f"{got[1]}  {gui.text_or_blank(r.name)}  {got[0].total:,}円"):
            show_plan(got, blend)


def show_plan(got, blend) -> None:
    plan, _ = got
    if isinstance(plan, str):
        st.warning(plan, icon=":material/block:")
        return
    if not plan.bets:
        st.warning(plan.note, icon=":material/block:")
        if plan.top_ev:
            st.caption("参考: 期待値の高かった買い目(どれも的中確率3%未満か、期待値1未満)")
            st.dataframe(gui.plan_table(plan.top_ev).drop(columns=["金額", "的中時の払戻"]), hide_index=True,
                         width="stretch", column_config=BET_COLUMNS)
        return
    pct = lambda x: f"{x:.0%}"
    stats = [("合計金額", f"{plan.total:,}円"), ("どれか的中", pct(plan.hit_prob)),
             ("期待回収率", pct(plan.expected_return)), ("期待収支", f"{plan.expected_profit:+,.0f}円"),
             ("全部外れたとき", f"{plan.worst:,}円")]
    st.html('<div class="kb-stats">' + "".join(
        f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in stats) + "</div>")
    if plan.note:
        st.caption(f":material/info: {plan.note}")
    st.caption("期待値と確率の出し方", help=TIPS["bet_plan"].format(a=blend.a, b=blend.b))
    st.dataframe(gui.plan_table(plan.bets), hide_index=True, width="stretch", column_config=BET_COLUMNS)


BET_COLUMNS = {
    "券種": st.column_config.TextColumn("券種", help="馬券の種類(単勝・複勝・馬連・ワイド・馬単・三連複・三連単)"),
    "買い目": st.column_config.TextColumn("買い目", help="買う馬番の組み合わせ。馬単・三連単は着順どおり、他は順不同"),
    "オッズ": st.column_config.NumberColumn("オッズ", format="%.1f",
                                         help="当日のオッズ(倍)。複勝とワイドは幅のある下限で計算"),
    "的中確率": st.column_config.NumberColumn("的中確率", format="percent",
                                          help="この買い目が当たる確率。混ぜた勝率から、1〜3着の組み合わせをハーヴィルの式で出したもの"),
    "期待値": st.column_config.NumberColumn("期待値", format="%.2f",
                                         help="的中確率 × オッズ。1を超えると、確率が正しければ長い目で得になる目安"),
    "金額": st.column_config.NumberColumn("金額(円)", format="%d", help="この買い目に張る金額(100円単位)"),
    "的中時の払戻": st.column_config.NumberColumn("的中時の払戻(円)", format="%d", help="当たったときの払い戻し(金額 × オッズ)"),
}


# ---------------------------------------------------------------- 回顧
def page_review() -> None:
    from keibaai import race_review, weekly

    header("Review", "回顧", "発走前に保存した予想と、レースの結果を照らし合わせます。毎週の処理(keibaai weekly)で予想が溜まります。")
    conn = connection()
    days = gui.review_dates(conn)
    if not days:
        with st.container(border=True):
            st.markdown("#### 保存された予想がまだありません")
            st.caption("PC で `keibaai weekly` を実行すると、今週末の予想が保存されます。")
        return
    day = st.selectbox("開催日", days)
    late = weekly.saved_after_results(conn, day)
    if late:
        st.caption(f":material/info: この日のうち {late} レースの予想は、結果が出たあとに出したものです(自動の予想・"
                   "発走前に保存しそびれた分)。学習はその日より前の結果だけですが、オッズは確定後のものです。")
    r = weekly.review_day(conn, day, views=False)  # レースの見解は、選んだレースだけ作る
    if not r.summary["races"]:
        st.info("この日の結果はまだ取得されていません。取得したあとに表示されます。", icon=":material/hourglass_empty:")
        return
    s = r.summary
    pct = lambda x: "—" if x != x else f"{x:.0f}%"
    stats = [("予想したレース", f"{s['races']}"), ("◎が1着", f"{s['honmei_wins']}"), ("◎の回収率", pct(s["honmei_roi"])),
             ("期待値≧1の回収率", pct(s["ev_roi"])), ("★の頭数", f"{s['star_bets']}"), ("★の回収率", pct(s["star_roi"]))]
    st.html('<div class="kb-stats">' + "".join(
        f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>' for k, v in stats) + "</div>")
    st.caption("数字の見方", help=TIPS["review"])
    scope = st.segmented_control("印ごとの成績の範囲", ["この日", "保存済みの全期間"], default="この日", key="review_scope") or "この日"
    marks = r.marks
    if scope != "この日":  # 1日だと頭数が少ないので、結果の出ている全部の日をまとめて出す
        marks = weekly.mark_stats(pd.concat([weekly.review_day(conn, d, views=False).horses for d in days], ignore_index=True))
    if marks is not None and not marks.empty:
        st.subheader("印ごとの成績", anchor=False)
        pct = lambda label, t: st.column_config.NumberColumn(label, format="percent", help=t)
        st.dataframe(marks.drop(columns=["top3"]).style.map(mark_style, subset=["mark"]), hide_index=True,
                     width="stretch", column_config={
            "mark": st.column_config.TextColumn("印", width="small",
                                                 help="★はオッズ込みのモデルの印で、◎○▲△☆の馬と重なることがある"),
            "n": st.column_config.NumberColumn("頭数", format="%d", help="その印を付けて、走った馬の数(取消・除外は除く)"),
            "wins": st.column_config.NumberColumn("1着", format="%d", help="勝った頭数"),
            "win_rate": pct("勝率", "1着の割合"), "top2_rate": pct("連対率", "2着以内の割合"),
            "top3_rate": pct("馬券内率", "3着以内の割合"),
            "roi": pct("単勝回収率", "その印の馬の単勝を100円ずつ買った場合の、払戻 ÷ 投資(確定オッズ)")})

    with st.expander("前走の勝ち方・負け方ごとの次走の成績(負け方を学習に生かせるかの確かめ)"):
        st.caption("前走で各印(展開・枠の恵み・不利、上がり上位で届かず)が付いた馬が、次走でどれだけ勝ったか(2019年〜)。"
                   "実績÷見込み は、次走の勝ち数 ÷ 次走の単勝オッズから出した見込みの勝ち数。1.0 から離れていれば市場が見落としている。"
                   "これらの印は能力モデル・オッズ込みのモデルに足しても当たりやすさが変わらなかった(前走の上がり順位や位置取りから、すでに学べている)。")
        with st.spinner("集計しています…"):
            st.dataframe(race_review.next_run_table(race_review.next_run_rates(conn, day)), hide_index=True, width="stretch")

    st.subheader("レースごと", anchor=False)
    races = (r.races.assign(_code=r.races["race_id"].str[4:6]).sort_values(["_code", "round"])  # 場コード順(ほかのページと同じ)
             .drop(columns="_code").reset_index(drop=True))
    race, box = race_picker(races, key=f"review_{day}")
    heads = gui.day_races(conn, day).set_index("race_id")
    with box:
        if race["race_id"] in heads.index:
            race_head(heads.loc[race["race_id"]])
        else:
            st.markdown(f"#### {race['venue']}{int(race['round'])}R {gui.text_or_blank(race['race_name'])}")
        g = r.horses[r.horses["race_id"] == race["race_id"]]
        with st.spinner("レースの見解をまとめています…"):
            view = race_review.race_view(conn, race["race_id"], g)
        review_race(g, race, (r.reviews or {}).get(race["race_id"]), view, (r.full or {}).get(race["race_id"]))


def review_view(view: dict) -> None:
    """レースの見解: 流れ、人気馬の結果と敗因の候補、過去の傾向、予想の振り返り。"""
    from keibaai.race_review import SECTIONS

    st.subheader("レースの見解", anchor=False)
    st.caption("結果と過去のデータから機械的にまとめています。敗因は断定せず、前走からの条件の変化を候補として挙げ、"
               "同じ条件の人気馬が過去にオッズの見込みどおり走ったか(実際の勝ち数 ÷ 見込みの勝ち数)を添えます。")
    with st.container(border=True):
        for key, title in SECTIONS.items():
            lines = view.get(key) or []
            if not lines:
                continue
            if key in ("favorites", "horses", "trends"):
                st.markdown(f"**{title}**\n\n" + "\n".join(f"- {t}" for t in lines))
            else:
                st.markdown(f"**{title}** " + "".join(lines))


def review_fit(horses: list[dict]) -> None:
    """馬ごとの条件(参考): 馬番順に、条件ごとの向き・不向きを1つの表で見せ、くわしい理由は馬ごとに畳む。"""
    st.subheader("馬ごとの条件(参考)", anchor=False)
    st.caption("そのレースの展開・枠・馬場状態・コース・距離に、各馬が向いていたかを、結果と過去の成績から機械的に判定しています。"
               "向いたは緑、向かなかったは赤みで示します。馬番順です。",
               help=gui_help.REVIEW_COLUMNS["flow"][1])
    names = ["展開", "枠", "馬場", "コース", "距離"]
    grid = pd.DataFrame([{"number": rv["number"], "mark": rv["mark"], "name": rv["name"], "place": rv["place"],
                          **{r["name"]: r["grade"] for r in rv["rows"]}, "fit": rv["fit"]} for rv in horses])

    def grade_style(v) -> str:
        return ("background-color: rgba(46, 158, 91, 0.25)" if v == "向いた"
                else "background-color: rgba(214, 69, 65, 0.2)" if v == "向かなかった" else "")

    cfg = {"number": PRED_COLUMNS["number"], "mark": PRED_COLUMNS["mark"], "name": PRED_COLUMNS["horse_name"],
           "place": st.column_config.TextColumn("着順"),
           **{n: st.column_config.TextColumn(n, width="small") for n in names},
           "fit": st.column_config.TextColumn("総評")}
    cols = ["number", "mark", "name", "place", *[n for n in names if n in grid], "fit"]
    st.dataframe(grid[cols].style.map(mark_style, subset=["mark"]).map(grade_style, subset=[n for n in names if n in grid]),
                 hide_index=True, width="stretch", column_config=cfg)
    st.caption("馬ごとの理由(開くと条件ごとの根拠が出ます)")
    for rv in horses:
        title = f"{rv['number']} {rv['mark']} {rv['name']}".replace("  ", " ")
        with st.expander(f"{title} ― {rv['sub']}", expanded=False):
            st.html(review_html(rv))


def review_full(full: dict) -> None:
    """全頭の振り返り: 予想時の印・勝率・市場比・強み弱み(要素のレース内順位)と結果、予想とのずれ(着順の順)。"""
    st.subheader("全頭の振り返り", anchor=False)
    st.caption("発走前の予想(要素ごとの勝率のレース内順位で強み・弱み)と結果を、着順の順に並べています。"
               "市場比は、能力の勝率 ÷ 確定オッズから出した勝率。強み・弱みは順位で決めただけで、勝ち負けの原因とは限りません。")
    if full.get("summary"):
        st.markdown(full["summary"])
    with st.container(border=True):
        st.markdown("\n".join(f"- {r['text']}" for r in full["rows"]))


def review_race(g, race=None, reviews=None, view=None, full=None) -> None:
    """1レースの回顧: レースの見解、全馬の着順表(印の列つき)、全頭の振り返り、馬ごとの条件。"""
    from keibaai import weekly

    if view:
        review_view(view)
    if race is not None and race.get("flow"):  # 発走前の展開予想と、結果から出した実際の展開
        with st.container(border=True):  # 展開の予想・実際・馬場を、1つの枠にまとめる
            if race.get("forecast"):
                st.markdown(f"**展開の予想** {race['forecast']}", help=gui_help.REVIEW_COLUMNS["flow"][1])
            st.markdown(f"**実際の展開** {race['flow']}")
            if race.get("track"):
                st.markdown(f"**馬場・枠** {race['track']}")

    def place_style(v) -> str:
        return "font-weight: 700; background-color: rgba(46, 158, 91, 0.2)" if v == v and v is not None and v <= 3 else ""

    g = g.assign(finish_text=[weekly.finish_text(f, s) for f, s in zip(g["finish"], g.get("status", [None] * len(g)))])
    cols = {"finish_text": st.column_config.TextColumn("着順", help="取消・除外の馬は理由を出します"),
            "mark": PRED_COLUMNS["mark"], "number": PRED_COLUMNS["number"], "horse_name": PRED_COLUMNS["horse_name"],
            "final_pop": st.column_config.NumberColumn("人気", format="%d", help="確定の単勝人気"),
            "odds": st.column_config.NumberColumn("単勝", format="%.1f", help="確定の単勝オッズ(なければ予想時のもの)"),
            "p_win_ability": st.column_config.NumberColumn("勝率(能力)", format="percent", help="発走前に出した、オッズを見ない勝率")}
    allh = g.sort_values(["finish", "number"], na_position="last")  # 着順どおり。取消・除外は最後
    st.caption("着順(3着以内に色をつけています。印は発走前に付けたもの)")
    st.dataframe(allh[list(cols)].style.map(mark_style, subset=["mark"]).apply(
        lambda c: [place_style(allh.at[i, "finish"]) for i in c.index], subset=["finish_text"]),
        hide_index=True, width="stretch", column_config=cols)
    if full and full.get("rows"):
        review_full(full)
    if reviews and reviews["horses"]:
        review_fit(reviews["horses"])


# ---------------------------------------------------------------- 買い方の検証
def page_backtest() -> None:
    header("Simulation", "馬券シミュレーション",
           "過去のレースで「こう買っていたら」を再現します。学習は開始日より前だけ、買うのは開始日以後のレースだけです。")
    conn = connection()
    first, last = gui.date_bounds(conn)
    if first is None:
        with st.container(border=True):
            st.markdown("#### まだデータがありません")
            st.page_link(PAGES["collect"], label="取得へ", icon=":material/arrow_forward:")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
        bt_earliest, _ = gui.eval_start_bounds(first, last)
        start = c1.date_input("買う期間の開始日", max(bt_earliest, last - dt.timedelta(days=90)), min_value=bt_earliest,
                              max_value=last, format="YYYY/MM/DD",
                              help=f"開始日より前のレースで学習するので、選べるのは {bt_earliest:%Y/%m/%d} 以降です")
        model = c2.selectbox("勝率のモデル", ["能力のみ", "オッズ込み", "オッズと混ぜる"],
                             help="「オッズと混ぜる」は、モデルの勝率と市場の確率を、開始日の前の1年で決めた割合で混ぜます")
        stake = c3.number_input("1点の金額(円)", 100, 100000, 100, step=100)
        c4, c5, c6 = st.columns([2, 2, 1], vertical_alignment="bottom")
        ev_min = c4.slider("期待値の基準", 0.5, 3.0, 1.0, 0.1, help="これ以上の馬だけ買うルールの基準です")
        cap = c5.number_input("オッズの上限(倍・0で無制限)", 0.0, 1000.0, 0.0, step=10.0,
                              help="大穴は期待値が大きく出やすいので、上限をつけて試せます")
        run = c6.button("再現する", type="primary", icon=":material/play_arrow:", width="stretch")
    if run:
        try:
            with st.spinner("学習して買い方を再現しています(数分かかります)"):
                st.session_state["backtest"] = (start, gui.backtest_run(
                    conn, start.isoformat(), model == "オッズ込み", ev_min, cap or None, int(stake),
                    blend=model == "オッズと混ぜる"))
        except ValueError as e:
            st.error(str(e))

    if "backtest" not in st.session_state:
        return
    when, (n_races, table, settled) = st.session_state["backtest"]
    st.subheader("結果", anchor=False, help=TIPS["backtest_result"])
    st.caption(f"{when:%Y/%m/%d} 以降の {n_races:,} レース。単勝のみ、確定オッズで計算しています。")
    best = table["roi"].max()
    for col, (_, r) in zip(st.container(key="rules").columns(len(table), gap="small"), table.iterrows()):
        with col.container(border=True, height="stretch"):
            badge = " :green-badge[回収率 最高]" if r["roi"] == best and r["n_bets"] else ""
            st.markdown(f"**{r['rule']}**{badge}")
            hit = "—" if r["hit_rate"] != r["hit_rate"] else f"{r['hit_rate']:.1%}"
            stats = [("回収率", f"{r['roi']:.1f}%" if r["n_bets"] else "—"), ("的中率", hit),
                     ("収支", f"{r['profit']:+,}円"), ("買い目数", f"{r['n_bets']:,}")]
            st.html('<div class="kb-stats">' + "".join(
                f'<div><div class="kb-stat-label">{k}</div><div class="kb-stat-value">{v}</div></div>'
                for k, v in stats) + "</div>")

    from keibaai.backtest import balance_by_date

    # 全頭買いは大きく負けて縦軸を占領するので、推移のグラフには出さない
    curves = pd.concat([balance_by_date(s).rename(name) for name, s in settled.items() if not name.startswith("全頭")], axis=1).sort_index().ffill().fillna(0)
    long = curves.reset_index().melt("date", var_name="ルール", value_name="収支(円)")
    st.altair_chart(alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y/%m")), y=alt.Y("収支(円):Q", title=None), color=alt.Color("ルール:N", title=None),
        tooltip=["date:T", "ルール:N", "収支(円):Q"]).properties(height=280), width="stretch")
    with st.expander("すべての指標", icon=":material/table:"):
        from keibaai.backtest import COLUMNS
        st.dataframe(table.rename(columns=COLUMNS), hide_index=True, width="stretch",
                     column_config={c: st.column_config.Column(help=t) for c, t in gui_help.BACKTEST_COLUMNS.items()})


# ---------------------------------------------------------------- ヘルプ
def _column_list(columns: dict) -> str:
    """st.column_config の辞書から、見出しと説明の一覧(_factor_legend と同じ見た目)を作る。"""
    items = [f"<li><b>{html.escape(c.get('label') or k)}</b><span>{html.escape(c['help'])}</span></li>"
             for k, c in columns.items() if isinstance(c, dict) and c.get("help")]
    return '<ul class="kb-factor-legend">' + "".join(items) + "</ul>"


def page_help() -> None:
    header("Help", "ヘルプ", "各ページの数字と表の見方です。画面の ? にマウスを乗せると、ここの要点が出ます。")
    with st.container(border=True):
        st.markdown("##### 目次")
        st.markdown(" ・ ".join(f"[{title}](#{anchor})" for anchor, title, _ in gui_help.HELP))
    for anchor, title, body in gui_help.HELP:
        st.subheader(title, anchor=anchor)
        st.markdown(body)
        if anchor == "predict":
            with st.expander("出馬表と予想の列", icon=":material/table:"):
                st.html(_column_list({**ENTRY_COLUMNS, **PRED_COLUMNS}))
        elif anchor == "bets":
            with st.expander("買い目の表の列", icon=":material/table:"):
                st.html(_column_list(BET_COLUMNS))
        elif anchor == "factors-score":  # 区分ごとの列の説明は、ファクターの表と同じ一覧から作る
            for i, section in enumerate(factor_view.SECTIONS):
                st.subheader(f"ファクター:{section['name']}", anchor=f"factors-{i}")
                st.markdown(section["note"])
                st.html(_factor_legend(section["cols"]))


# ---------------------------------------------------------------- 設定
def page_settings() -> None:
    header("Settings", "設定", "データの保存場所です。ふつうは変更不要です。")
    with st.container(border=True):
        # 入力欄の状態は画面を移ると消えるので、確定した値を別のキーに写しておく
        for key, label in [("db_path", "DB ファイル"), ("cache_dir", "保存済みページのフォルダ")]:
            st.text_input(label, st.session_state[key], key=f"_{key}",
                          on_change=lambda k=key: st.session_state.update({k: st.session_state[f"_{k}"]}))
        st.caption(f":material/folder: 作業フォルダ: `{Path.cwd()}`")


PAGES = {
    "overview": st.Page(page_overview, title="データ", icon=":material/dashboard:"),
    "collect": st.Page(page_collect, title="取得", icon=":material/download:", url_path="collect"),
    "predict": st.Page(page_predict, title="予想", icon=":material/sports_score:", url_path="predict", default=True),
    "bets": st.Page(page_bets, title="買い方", icon=":material/calculate:", url_path="bets"),
    "factors": st.Page(page_factors, title="ファクター", icon=":material/tune:", url_path="factors"),
    "past": st.Page(page_past_races, title="過去レース", icon=":material/manage_search:", url_path="past"),
    "kankei": st.Page(page_kankei, title="相関図", icon=":material/hub:", url_path="kankei"),
    "results": st.Page(page_results, title="成績", icon=":material/insights:", url_path="results"),
    "review": st.Page(page_review, title="回顧", icon=":material/history:", url_path="review"),
    "backtest": st.Page(page_backtest, title="シミュレーション", icon=":material/payments:", url_path="backtest"),
    "settings": st.Page(page_settings, title="設定", icon=":material/settings:", url_path="settings"),
    "help": st.Page(page_help, title="ヘルプ", icon=":material/help:", url_path="help"),
}
st.navigation({
    "当日": [PAGES["predict"], PAGES["bets"]],
    "確認": [PAGES["results"], PAGES["review"], PAGES["factors"], PAGES["past"], PAGES["kankei"], PAGES["backtest"]],
    "データ": [PAGES["overview"], PAGES["collect"]],
    "その他": [PAGES["settings"], PAGES["help"]],
}, position="top").run()
