"""Build the PPT report (report/report.pptx) from result files. Usage: python scripts/build_deck.py"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from scipy import stats

from atrl.data import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"
GITHUB = "https://github.com/im-insanis/accessible-taxi-rl"
FONT = "맑은 고딕"
NAVY, TEAL, ORANGE = "1F2A44", "1F2A44", "8C2D19"
LIGHT, TEXT, MUTED, WHITE = "F4F5F7", "1B1F23", "5B6770", "FFFFFF"
PANEL_LINE = "D9DCE1"
W, H, M = 13.333, 7.5, 0.6

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


# ------------------------------------------------------------------ helpers
def ko(r):
    """Mark a run as Korean with an East-Asian typeface so PowerPoint wraps by word, not syllable."""
    rPr = r._r.get_or_add_rPr()
    rPr.set("lang", "ko-KR")
    rPr.set("altLang", "en-US")
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)
    return r


def text(slide, x, y, w, h, runs, size=15, color=TEXT, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str | list of paragraphs; a paragraph is str or list of (text, {bold,color,size})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4)
        p._p.get_or_add_pPr().set("eaLnBrk", "0")     # do not break Korean words mid-word
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size = FONT, Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = rgb(o.get("color", color))
            r._r.get_or_add_rPr().set("lang", "ko-KR")
            ea = r._r.get_or_add_rPr().find(qn("a:ea"))
            if ea is None:
                ea = r._r.get_or_add_rPr().makeelement(qn("a:ea"), {})
                r._r.get_or_add_rPr().append(ea)
            ea.set("typeface", FONT)
    return tb


def bullets(slide, x, y, w, h, items, size=15, color=TEXT, gap=6):
    """items: list of str or (str, level) or list-of-runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        level = 0
        if isinstance(it, tuple):
            it, level = it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("eaLnBrk", "0")
        indent = 0.28 + 0.3 * level
        pPr.set("marL", str(int(Inches(indent))))
        pPr.set("indent", str(int(-Inches(0.22))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"})
        buclr = pPr.makeelement(qn("a:buClr"), {})
        clr = buclr.makeelement(qn("a:srgbClr"), {"val": TEAL})
        buclr.append(clr)
        pPr.append(buclr)
        pPr.append(bu)
        for t, o in ([(it, {})] if isinstance(it, str) else it):
            r = p.add_run()
            r.text = t
            r.font.name, r.font.size = FONT, Pt(o.get("size", size - 1 * level))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = rgb(o.get("color", color if level == 0 else MUTED))
            ko(r)
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.RECTANGLE, radius=0.06):
    """Plain rectangular panel. Light panels get a thin grey border instead of a coloured fill."""
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    panel = fill in (LIGHT, "FDE7DA")
    s.fill.fore_color.rgb = rgb(LIGHT if panel else fill)
    if panel or line:
        s.line.color.rgb = rgb(line or PANEL_LINE)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def card(slide, x, y, w, h, head, body, fill=LIGHT, head_color=TEAL, size=13):
    box(slide, x, y, w, h, fill)
    text(slide, x + 0.2, y + 0.15, w - 0.4, 0.4, head, size=size + 2, bold=True, color=head_color)
    if isinstance(body, list):
        bullets(slide, x + 0.15, y + 0.6, w - 0.3, h - 0.7, body, size=size, gap=3)
    else:
        text(slide, x + 0.2, y + 0.6, w - 0.4, h - 0.7, body, size=size, color=TEXT)


def stat(slide, x, y, w, number, label, color=TEAL, size=40):
    text(slide, x, y + 0.15, w, 0.8, number, size=min(size, 30), bold=True, color=color)
    text(slide, x, y + 0.85, w, 0.6, label, size=12, color=MUTED)


TAG_LABELS = {"real": "실제 데이터", "sim": "시뮬레이션 결과", "both": "실제 데이터 + 시뮬레이션", "design": "설계"}


def tag_width(kind):
    lab = TAG_LABELS[kind]
    n_ko = sum(1 for ch in lab if ord(ch) > 0x1100)
    return 0.45 + 0.2 * n_ko + 0.09 * (len(lab) - n_ko)


def tag(slide, kind):
    """Source label (real data vs simulation), plain text at the top right."""
    text(slide, W - M - 3.2, 0.52, 3.2, 0.3, "[" + TAG_LABELS[kind] + "]", size=11,
         color=ORANGE if kind == "sim" else MUTED, align=PP_ALIGN.RIGHT)


def image(slide, path, x, y, w=None, h=None):
    iw, ih = Image.open(path).size
    if w and h:                       # fit inside box, keep aspect
        s = min(w / iw, h / ih)
        w2, h2 = iw * s, ih * s
        x, y = x + (w - w2) / 2, y + (h - h2) / 2
        w, h = w2, h2
    elif w:
        h = w * ih / iw
    else:
        w = h * iw / ih
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


EQ_DIR = FIG / "eq"
EQ_DIR.mkdir(exist_ok=True)
_eq_n = [0]


def eq(slide, tex, x, y, pt=16, max_w=None, color=TEXT, center_w=None):
    """Typeset a LaTeX-style formula (matplotlib mathtext, Computer Modern) and place it at its
    natural size for `pt` points. Scaled down if wider than max_w; centred in center_w if given.
    Returns (width, height) in inches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _eq_n[0] += 1
    path = EQ_DIR / f"eq{_eq_n[0]:02d}.png"
    dpi = 400
    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${tex}$", fontsize=pt, color="#" + color)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02, transparent=True)
        plt.close(fig)
    iw, ih = Image.open(path).size
    w, h = iw / dpi, ih / dpi
    if max_w and w > max_w:
        h, w = h * max_w / w, max_w
    if center_w:
        x += (center_w - w) / 2
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return w, h


def legend(slide, x, y, rows, sym_w=0.9, pt=12, size=11, row_h=0.36, w=3.5, color=MUTED):
    """Symbol legend: each row is (latex symbol, Korean description)."""
    for i, (tex, desc) in enumerate(rows):
        eq(slide, tex, x, y + i * row_h, pt=pt, color=color)
        text(slide, x + sym_w, y + i * row_h + 0.02, w - sym_w, row_h, desc, size=size, color=color)


def table(slide, x, y, w, rows, col_w=None, size=11, row_h=0.36, header_fill=NAVY, highlight=()):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    if col_w:
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = rgb("E3E6EA")
            elif i in highlight:
                cell.fill.fore_color.rgb = rgb("EEF1F5")
            else:
                cell.fill.fore_color.rgb = rgb(WHITE if i % 2 else "FAFAFB")
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p._p.get_or_add_pPr().set("eaLnBrk", "0")
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name, r.font.size = FONT, Pt(size)
            r.font.bold = i == 0 or (i in highlight and j == 0)
            r.font.color.rgb = rgb(TEXT)
            ko(r)
    return gt


def new_slide(title, msg=None, kind=None, notes=None):
    s = prs.slides.add_slide(BLANK)
    tw = W - 2 * M - (tag_width(kind) + 0.3 if kind else 0)
    text(s, M, 0.42, tw, 0.55, title, size=24, bold=True, color=NAVY, name="Title")
    ln = s.shapes.add_connector(1, Inches(M), Inches(0.99), Inches(W - M), Inches(0.99))
    ln.line.color.rgb = rgb("9AA1AB")
    ln.line.width = Pt(0.75)
    if msg:
        text(s, M, 1.1, W - 2 * M, 0.5, msg, size=14, color=MUTED)
    if kind:
        tag(s, kind)
    n = len(prs.slides)
    text(s, W - M - 0.5, H - 0.42, 0.5, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def dark_slide():
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY)
    return s


# ------------------------------------------------------------------ data
summ = pd.read_csv(RES / "summary.csv").set_index("policy")
ev = pd.read_csv(RES / "test_eval.csv")
val = pd.read_csv(RES / "sim_validation.csv")
sel = pd.read_csv(RES / "static_selection.csv")
best0, best2 = sel.policy.iloc[0], sel.policy.iloc[1]


def g(p, k):
    return summ.loc[p, k], summ.loc[p, k + "_ci"]


def paired(p, ref, k):
    a = ev[ev.policy == p].set_index(["seed", "date"])[k]
    b = ev[ev.policy == ref].set_index(["seed", "date"])[k]
    d = (a - b).dropna().groupby(level=0).mean().to_numpy()
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), h


def fmt(p, k, pct=False):
    m, h = g(p, k)
    return f"{m*100:.1f}% ±{h*100:.1f}" if pct else (f"{m:,.0f}" if m >= 1000 else f"{m:.1f} ±{h:.1f}")


RL = ["DQN", "Double DQN", "Fair DDQN (λ=2)"]

# ================================================================== slides
# 1. title -------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
text(s, M, 1.2, W - 2 * M, 0.4, "서강대학교 강화학습 프로젝트 보고서", size=14, color=MUTED)
text(s, M, 1.9, W - 2 * M, 1.5, "실제 장애인콜택시 이용 데이터를 활용한\n형평성 중심 강화학습 배차 최적화",
     size=32, bold=True, color=NAVY)
text(s, M, 3.55, W - 2 * M, 0.5,
     "Fairness-Aware Reinforcement Learning for Accessible Taxi Dispatch Using Real-World Trip Data",
     size=15, color=MUTED)
ln = s.shapes.add_connector(1, Inches(M), Inches(4.35), Inches(W - M), Inches(4.35))
ln.line.color.rgb = rgb("9AA1AB"); ln.line.width = Pt(0.75)
text(s, M, 4.65, W - 2 * M, 0.5, "120260276  이지은  (1인 팀)", size=20, bold=True, color=TEXT)
text(s, M, 5.3, W - 2 * M, 0.4, "GitHub:  " + GITHUB, size=15, color=TEXT)
text(s, M, 5.95, W - 2 * M, 0.9, ["데이터: 서울시설공단 장애인콜택시 2025년 탑승내역 (1,729,476건)",
                                 "방법: 이산사건 시뮬레이션, DQN / Double DQN, 테스트 61일 × 5 seeds, 95% 신뢰구간"],
     size=12, color=MUTED)
s.notes_slide.notes_text_frame.text = "제목, 학번/이름, GitHub 저장소 주소."

# 2. problem & RQ ------------------------------------------------------
s = new_slide("1. 연구 배경과 연구 질문",
              "서울 장애인콜택시(특장차)의 평균 대기는 39분이며, 운행의 17.6%는 60분 넘게 대기함 (2025년)", "real",
              notes="실제 2025년 데이터 기준. 평균만 보면 놓치는 장시간 대기와 지역 격차가 문제의식.")
stat(s, M, 1.9, 3.6, "39.2분", "평균 대기 (특장차 완료 운행, 2025)")
stat(s, M + 3.9, 1.9, 3.6, "17.6%", "60분 넘게 기다린 운행 비율", color=ORANGE)
stat(s, M + 7.8, 1.9, 4.2, "30.7 – 52.7분", "출발 자치구별 평균 대기 범위")
box(s, M, 3.65, W - 2 * M, 2.9, fill=LIGHT)
text(s, M + 0.3, 3.85, 6, 0.4, "연구 질문", size=17, bold=True, color=TEAL)
bullets(s, M + 0.25, 4.35, W - 2 * M - 0.6, 2.4, [
    [("RQ1  ", {"bold": True, "color": NAVY}), ("강화학습 배차 정책이 기존 휴리스틱보다 평균 대기시간을 줄일 수 있는가?", {})],
    [("RQ2  ", {"bold": True, "color": NAVY}), ("평균 대기시간을 최소화하는 정책이 일부 이용자의 장시간 대기를 악화시키는가?", {})],
    [("RQ3  ", {"bold": True, "color": NAVY}), ("형평성을 고려한 보상함수가 효율성과 형평성의 균형을 개선하는가?", {})],
    [("목표  ", {"bold": True, "color": NAVY}),
     ("실제 호출 기록으로 검증된 시뮬레이터에서, 평균 대기와 장시간 대기를 함께 평가하는 배차 정책 학습", {})],
], size=15, gap=8)

# 3. data & preprocessing ----------------------------------------------
s = new_slide("2. 데이터셋과 전처리", "공공데이터 3종 + 행정동 경계, 원본 이용 기록은 저장소에 게시하지 않음", "real",
              notes="OA-13550 일별 현황은 서비스 종료로 사용 불가 → 탑승내역에서 차량 규모를 직접 추정.")
table(s, M, 1.75, 6.3, [
    ["데이터", "규모", "용도"],
    ["장애인콜택시 탑승내역 2025", "1,729,476건 · 15열", "수요 재생, 운행시간, 보정"],
    ["시간대별 대기시간 2025", "8,718행", "대기시간 정의 검증"],
    ["시간대별 탑승건수 2025", "8,718행", "수요 집계 검증"],
    ["행정동 경계 (2025-07)", "서울·경기·인천", "출발·도착 좌표"],
    ["일별 이용 현황 (OA-13550)", "서비스 종료", "사용 불가"],
], col_w=[2.5, 1.75, 2.05], size=12, row_h=0.72)
steps = [("1", "특장차 완료 운행 1,167,494건", "휠체어 리프트 차량, 전체의 81%, 24시간 운영"),
         ("2", r"$t_i^{\mathrm{avail}} = \max\left(t_i^{\mathrm{req}},\; t_i^{\mathrm{sched}}\right)$",
          "탑승 가능 시각 = max(접수, 예정). 예약 호출(11.9%)은 예정 전 배차 불가"),
         ("3", r"$w_i = t_i^{\mathrm{pick}} - t_i^{\mathrm{avail}}$",
          "대기시간 = 승차 − 탑승 가능 시각. 공식 시간대별 평균과 상관 0.98"),
         ("4", "행정동 → 중심 좌표 (km)", "동 단위 매칭 출발 99.4%, 도착 98.6%"),
         ("5", "날짜 분할", "학습 1~8월 243일 · 검증 9~10월 61일 · 테스트 11~12월 61일"),
         ("6", "장애유형은 사용하지 않음", "차량 종류와 무관(임차택시 비중 19~36%), 차별 방지")]
for i, (n, head, sub) in enumerate(steps):
    y = 1.75 + i * 0.82
    text(s, 7.3, y, 0.5, 0.35, n + ".", size=14, bold=True, color=NAVY)
    if head.startswith("$"):
        eq(s, head.strip("$"), 7.9, y - 0.02, pt=15, max_w=4.8)
    else:
        text(s, 7.9, y, 4.8, 0.35, head, size=14, bold=True, color=TEXT)
    text(s, 7.9, y + 0.36, 4.8, 0.35, sub, size=11, color=MUTED)

# 4. EDA ---------------------------------------------------------------
s = new_slide("3. 탐색적 데이터 분석", "출퇴근·오후 시간대에 대기가 늘고, 대기 분포는 오른쪽으로 긴 꼬리를 가짐", "real",
              notes="(b) 공식값은 임차택시 포함 전체, 재구성은 특장차만 → 일부 시간대 차이.")
image(s, FIG / "eda_overview.png", M, 1.65, w=W - 2 * M)
bullets(s, M, 5.35, W - 2 * M, 1.6, [
    "평일 수요는 7~8시, 12시, 14시에 정점이며 주말은 평일의 약 40% 수준",
    "탑승내역으로 재구성한 대기시간이 공식 시간대별 통계와 같은 모양을 보임 → 시뮬레이터의 평가 지표로 사용",
    "평균(39분)보다 긴 꼬리가 문제임: 60분 초과 17.6%, 일부는 2~3시간 대기",
], size=14)

# 5. simulator -----------------------------------------------------------
s = new_slide("4. 시뮬레이션 환경",
              "관측된 값은 그대로 사용하고, 관측되지 않은 값은 가정으로 명시함", "both",
              notes="차량 ID가 공개되지 않아 차량 이동 이력은 복원 불가 → A1~A4 가정을 공개.")
table(s, M, 1.7, 7.6, [
    ["구성 요소", "실제 데이터", "가정 · 추정"],
    ["호출 시각 · 출발지 · 목적지", "그대로 재생", "위치는 행정동 중심점"],
    ["운행시간 (승차→하차)", "관측값", "—"],
    ["빈차 이동시간", "—", "A1 시간대별 선형 모형 (학습기간 적합)"],
    ["근무 차량 수", "—", "A2 실제 동시운행 대수 × α (α=0.85)"],
    ["차량 투입 위치", "—", "A3 전후 1시간 호출 출발지에서 표본"],
    ["취소", "—", "A4 완료 운행만 사용"],
], col_w=[2.3, 1.6, 3.7], size=11, row_h=0.47)
card(s, 8.6, 1.7, 4.13, 2.15, "사건 흐름", [
    "호출 발생 → 빈 차가 있으면 가장 가까운 차 배차",
    "빈 차가 없으면 대기열에 추가",
    "하차 → 차량이 비면 대기열에서 다음 호출 선택  ← 정책의 결정",
    "30분마다 근무 차량 수 조정",
], size=12)
box(s, 8.6, 4.0, 4.13, 1.75, fill=LIGHT)
text(s, 8.8, 4.12, 3.7, 0.3, "가정 A1 · A2", size=14, bold=True, color=TEAL)
eq(s, r"\hat{T}_h(d) = a_h + b_h\, d", 8.8, 4.5, pt=14, max_w=1.75)
text(s, 10.75, 4.5, 1.9, 0.5, "시간대별 빈차 이동시간(분), 직선거리 d km의 선형 모형", size=10, color=MUTED)
eq(s, r"N_k = \left\lceil \alpha \cdot B_k \right\rceil", 8.8, 5.08, pt=14, max_w=1.75)
text(s, 10.75, 5.08, 1.9, 0.5, "30분 구간의 근무 차량 수 = 실제 최대 동시운행 대수 × α", size=10, color=MUTED)
card(s, 8.6, 5.9, 4.13, 0.95, "규모 · 속도", "", size=12)
text(s, 10.3, 6.0, 2.35, 0.8, "하루 약 3,200건 · 최대 약 320대\n하루 시뮬레이션 0.1~0.4초", size=10, color=TEXT)
text(s, M, 5.15, 7.6, 1.6, [
    [("FCFS = Longest Waiting  ", {"bold": True, "color": NAVY}),
     ("빈 차가 호출을 고르는 구조에서는 가장 먼저 온 호출이 가장 오래 기다린 호출이므로 두 규칙은 같다. "
      "세 번째 베이스라인으로 Threshold60(평소 Nearest, 60분 초과자 우선)을 사용.", {"size": 12})]], size=12)

# 6. validation --------------------------------------------------------
vm = val.mean(numeric_only=True)
s = new_slide("5. 시뮬레이터 검증",
              "α는 학습기간에서만 보정하고, 검증기간(9~10월)에서 실제 데이터와 비교", "both",
              notes="테스트 기간은 보정에 쓰지 않음. 저녁 시간대 과소추정은 한계로 보고.")
image(s, FIG / "sim_validation.png", M, 1.6, w=W - 2 * M)
table(s, M, 5.05, 6.6, [
    ["검증기간 61일 (Nearest, α=0.85)", "시뮬레이션", "실제"],
    ["평균 대기 (분)", f"{vm.sim_mean:.1f}", f"{vm.real_mean:.1f}"],
    ["P90 대기 (분)", f"{vm.sim_p90:.1f}", f"{vm.real_p90:.1f}"],
    ["60분 초과 비율", f"{vm.sim_over60*100:.1f}%", f"{vm.real_over60*100:.1f}%"],
], col_w=[3.4, 1.6, 1.6], size=11, row_h=0.4)
card(s, 7.5, 5.05, 5.23, 1.75, "한계",
     "일별 상관 0.28, 시간대별 상관 0.60. 특히 18~23시 실제 대기가 15~25분 더 길다. "
     "저녁 근무 교대·휴식 등 관측되지 않은 운영 요인으로 추정.", fill="FDE7DA", head_color=ORANGE, size=12)

# 7. reward design -----------------------------------------------------
s = new_slide("6. 보상 설계",
              "보상의 합이 목적함수와 일치하도록 설계하고 단위 테스트로 확인함", "design",
              notes="배차 시점 과금은 '미룰수록 이득'인 편향이 생겨 형평성에 반함 → 누적 과금.")
box(s, M, 1.6, W - 2 * M, 2.95, fill=LIGHT)
for i, (lab, tex) in enumerate([
    ("비용률", r"c(t) \;=\; \sum_{i \in \mathcal{W}(t)} \left[\; 1 + \lambda\, \mathbf{1}\{\, w_i(t) > \tau \,\} \;\right]"),
    ("목적함수", r"J_\lambda \;=\; \int_0^{T} c(t)\, dt \;=\; \sum_{i=1}^{N} \left[\; w_i + \lambda\, \max(0,\; w_i - \tau) \;\right]"),
    ("보상", r"r_k \;=\; -\,\dfrac{1}{\kappa} \int_{t_k}^{t_{k+1}} c(t)\, dt \qquad \Longrightarrow \qquad \sum_{k}\, r_k \;=\; -\,\dfrac{J_\lambda}{\kappa}"),
]):
    yy = 1.72 + i * 0.93
    text(s, M + 0.3, yy + 0.25, 1.3, 0.4, lab, size=15, bold=True, color=TEAL)
    eq(s, tex, M + 1.6, yy, pt=19, max_w=6.6)
legend(s, 9.15, 1.8, [
    (r"\mathcal{W}(t)", "시각 t에 대기 중인 호출의 집합"),
    (r"w_i(t),\; w_i", "호출 i의 현재 · 최종 대기시간(분)"),
    (r"\tau", "장시간 대기 기준 (기본 60분)"),
    (r"\lambda", "형평성 가중치 (0이면 평균 대기만)"),
    (r"t_k", "k번째 결정 시각"),
    (r"\kappa", "보상 스케일 상수"),
    (r"N,\; T", "하루의 호출 수, 하루의 끝 시각"),
], sym_w=0.95, w=3.5, pt=12, size=11, row_h=0.37)
card(s, M, 4.75, 3.3, 2.05, "λ = 0 (효율)", "평균 대기시간 최소화.\n모든 대기 1분의 비용이 같음.", size=14)
card(s, M + 3.5, 4.75, 3.3, 2.05, "λ > 0 (형평)", "τ분을 넘긴 대기는 1분마다 비용이 (1+λ)배.\n장시간 대기를 줄이도록 유도.",
     size=14)
card(s, M + 7.0, 4.75, 5.13, 2.05, "누적 과금을 쓰는 이유", [
    "탑승 시점에 대기를 과금하면, 오래 기다린 사람을 뒤로 미룰수록 비용이 늦게(할인되어) 들어옴",
    "따라서 장기 대기자 방치를 학습하는 편향",
    "누적 과금은 방치 자체가 즉시 비용",
    "테스트: 보상 합 = 목적함수 (오차 1e-6)",
], size=12, fill="FDE7DA", head_color=ORANGE)

# 8. formulation A -----------------------------------------------------
pa = "Direct DDQN (A)"
s = new_slide("7. 정식화 A: 호출 직접 선택 (학습 실패)",
              f"테스트 평균 대기 {g(pa,'mean_wait')[0]:.1f}분 vs Nearest {g('Nearest','mean_wait')[0]:.1f}분 (5 seeds)",
              "sim", notes="7가지 설정을 진단했으나 모두 불안정. 실패도 결과로 보고.")
card(s, M, 1.75, 5.0, 2.35, "MDP", [
    [("결정  ", {"bold": True}), ("차량이 비고 대기 호출이 있을 때 (하루 약 3천 회)", {})],
    [("행동  ", {"bold": True}), ("후보 8건 중 하나 (가까운 4 + 오래 기다린 4)", {})],
    [("상태  ", {"bold": True}), ("전역 8차원 + 후보별 8차원", {})],
    [("모델  ", {"bold": True}), ("후보 공유 MLP, Double DQN + Dueling", {})],
], size=12)
card(s, M, 4.3, 5.0, 2.5, "실패 원인 분석", [
    "보상은 도시 전체 대기자의 비용 → 한 번의 결정 효과보다 잡음이 훨씬 큼",
    "잘못된 선택 몇 번이 대기열 폭주로 이어지고, 폭주 상태의 데이터가 학습을 지배",
    "탐색은 원인 아님: Nearest+ε=0.1도 45분",
], size=12, fill="FDE7DA", head_color=ORANGE)
image(s, FIG / "learning_curves_A.png", 5.9, 1.75, w=6.8, h=5.05)

# 9. diagnosis -> formulation B ------------------------------------------
s = new_slide("8. 정식화 B: 우선순위 가중치 제어",
              "'접근시간 − β×대기시간' 규칙에서 작은 β가 평균과 꼬리를 동시에 개선", "sim",
              notes="β=0은 Nearest. β가 크면 FCFS처럼 붕괴. RL이 상황별로 β를 고르게 함.")
rx = pd.read_csv(RES / "rule_exploration.csv")
rr = rx[rx.kind == "score_rule"].groupby("param")[["mean_wait", "p95_wait", "max_wait"]].mean()
rows = [["β (검증 8일)", "평균 대기", "P95", "최대"]] + \
       [[f"{b:g}" + (" (Nearest)" if b == 0 else ""), f"{r.mean_wait:.1f}", f"{r.p95_wait:.0f}", f"{r.max_wait:.0f}"]
        for b, r in rr.iterrows()]
table(s, M, 1.75, 5.2, rows, col_w=[1.9, 1.1, 1.1, 1.1], size=11, row_h=0.4, highlight=(2, 5))
card(s, 6.2, 1.75, 6.53, 2.6, "정식화 B (주 실험)", [
    [("결정  ", {"bold": True}), ("15분마다 (하루 약 96회)", {})],
    [("행동  ", {"bold": True}), ("우선순위 가중치 β를 6개 값 중에서 선택. 모든 빈 차가 왼쪽 아래 배차 규칙을 따름", {})],
    [("상태  ", {"bold": True}),
     ("12차원: 시각, 주말, 대기열 길이, 평균·최대 대기, τ 초과 비율, 근무 차량, 30분 뒤 차량 변화, 최근 호출 수, 빈 차, 직전 β", {})],
    [("보상  ", {"bold": True}), ("15분 구간의 누적 비용에 음수를 취한 값(보상 설계 슬라이드의 정의), 분당 할인율 γ를 구간 길이만큼 적용", {})],
], size=12)
box(s, M, 5.5, 5.2, 1.3, fill=LIGHT)
text(s, M + 0.2, 5.58, 2.0, 0.3, "배차 규칙", size=13, bold=True, color=TEAL)
eq(s, r"j^{*} \;=\; \arg\min_{j \,\in\, \mathcal{C}_v} \left(\, d_{vj} - \beta\, w_j \,\right)", M + 1.5, 5.6, pt=16, max_w=3.5)
eq(s, r"d_{vj}", M + 0.2, 6.2, pt=11, color=MUTED)
text(s, M + 0.55, 6.2, 2.4, 0.25, "빈 차 v → 호출 j 접근시간(분)", size=10, color=MUTED)
eq(s, r"w_j", M + 0.2, 6.48, pt=11, color=MUTED)
text(s, M + 0.55, 6.48, 2.4, 0.25, "호출 j의 현재 대기시간(분)", size=10, color=MUTED)
eq(s, r"\beta \in \{0,\, 0.05,\, 0.1,\, 0.2,\, 0.3,\, 0.5\}", M + 2.9, 6.3, pt=11, color=MUTED, max_w=2.2)
card(s, 6.2, 4.55, 6.53, 2.25, "정식화 B를 택한 이유", [
    "행동 하나의 효과가 크고(도시 전체 15분), 잡음이 작음",
    "모든 행동이 합리적인 규칙 → 탐색해도 시스템이 붕괴하지 않음",
    "해석 가능: '언제 효율을, 언제 오래 기다린 사람을 우선하는가'",
], size=12)

# 10. algorithms -------------------------------------------------------
s = new_slide("9. 알고리즘과 하이퍼파라미터", "DQN 계열을 직접 구현 (src/atrl/dqn.py), 두 정식화가 같은 코드를 공유", "design",
              notes="Double DQN은 타깃에서 행동 선택(온라인망)과 평가(타깃망)를 분리해 과대추정을 줄임.")
table(s, M, 1.7, 6.9, [
    ["항목", "정식화 B (주 실험)", "정식화 A"],
    ["Q-네트워크", "f([상태, onehot(행동)]) 64-64", "후보 공유 MLP 128-128"],
    ["알고리즘", "DQN · Double DQN · 형평성 DDQN", "Double DQN + Dueling"],
    ["할인 γ", "0.993 / 분 (15분당 0.90)", "0.9 / 분"],
    ["학습률 · 배치 · 버퍼", "3e-4 · 64 · 100k", "1e-4 · 256 · 300k"],
    ["타깃망 갱신", "500 업데이트마다", "2,000 업데이트마다"],
    ["탐색 ε", "1.0 → 0.05 (50% 구간)", "0.05 → 0.01 + 시연 10일"],
    ["학습량", "1,000일 (약 9.6만 결정)", "60일 (약 18만 결정)"],
    ["손실 · 안정화", "Huber · 기울기 노름 10", "Huber · 기울기 노름 10"],
    ["모델 선택", "검증 10일 greedy 목적함수", "동일"],
], col_w=[1.75, 2.9, 2.25], size=11, row_h=0.43)
box(s, 7.7, 1.7, 5.03, 5.1, fill=LIGHT)
text(s, 7.95, 1.83, 4.5, 0.35, "학습 타깃과 손실 (SMDP)", size=15, bold=True, color=TEAL)
yy = 2.35
for lab, tex in [
    ("DQN", r"y \;=\; r + \gamma^{\Delta t}\, \max_{a'}\, Q_{\bar{\theta}}(s',\, a')"),
    ("Double DQN", r"y \;=\; r + \gamma^{\Delta t}\; Q_{\bar{\theta}}\!\left(s',\; \arg\max_{a'}\, Q_{\theta}(s',\, a')\right)"),
    ("손실 (Huber)", r"\mathcal{L}(\theta) \;=\; \mathrm{E}_{(s,\,a,\,r,\,s',\,\Delta t)\, \sim\, \mathcal{D}} \left[\; \ell_{\delta}\!\left(\, y - Q_{\theta}(s,\, a) \,\right) \;\right]"),
]:
    text(s, 7.95, yy, 4.5, 0.28, lab, size=12, bold=True, color=NAVY)
    _, hh = eq(s, tex, 7.95, yy + 0.32, pt=15, max_w=4.55)
    yy += 0.32 + hh + 0.22
legend(s, 7.95, yy + 0.05, [
    (r"\theta,\; \bar{\theta}", "온라인망 · 타깃망의 가중치"),
    (r"\Delta t", "결정 사이 경과 시간(분). 간격이 일정하지 않은 SMDP"),
    (r"\mathcal{D},\; \ell_\delta", "리플레이 버퍼, Huber 손실"),
], sym_w=0.75, w=4.6, pt=12, size=11, row_h=0.34)
text(s, 7.95, yy + 1.15, 4.55, 0.6, "형평성 DDQN = Double DQN + 보상의 λ=2, τ=60.  n-step · Dueling은 민감도 실험에서 비교",
     size=11, color=TEXT)

# 11. experimental setup ------------------------------------------------
s = new_slide("10. 실험 설정", "학습·모델 선택·튜닝은 모두 1~10월, 테스트 11~12월은 마지막에 한 번만 평가", "design",
              notes="휴리스틱의 고정 β도 검증기간에서 고름 → RL과 같은 정보 조건.")
for i, (lab, span, col) in enumerate([("학습 1~8월 · 243일", 7, TEAL), ("검증 9~10월 · 61일", 2.5, "6B7280"),
                                      ("테스트 11~12월 · 61일", 2.5, ORANGE)]):
    x0 = M + sum([7, 2.5, 2.5][:i]) * (W - 2 * M) / 12
    b = box(s, x0, 1.75, span * (W - 2 * M) / 12 - 0.06, 0.55, fill=col, radius=0.2)
    tf = b.text_frame
    r = tf.paragraphs[0].add_run(); r.text = lab
    r.font.size, r.font.bold, r.font.name = Pt(12), True, FONT; r.font.color.rgb = rgb(WHITE)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
card(s, M, 2.5, 3.9, 3.05, "비교 정책", [
    "FCFS (= Longest Waiting)", "Nearest", "Threshold60",
    f"고정 β 규칙 (검증 튜닝: λ=0 → {best0.split('=')[1]}, λ=2 → {best2.split('=')[1]})",
    "DQN · Double DQN · 형평성 DDQN", "정식화 A (Direct DDQN)",
], size=12)
card(s, M + 4.1, 2.5, 3.9, 3.05, "평가 지표", [
    "효율: 평균 대기, 빈차 접근시간", "꼬리: P95 · 최대 대기, 60분 초과 비율, 60분 초과분 평균",
    "지역: 자치구 평균 대기의 최댓값 · 변동계수", "목적함수: 요청당 평균 비용 (아래 식, λ=2, τ=60분)",
], size=12)
card(s, M + 8.2, 2.5, 3.93, 3.05, "통계", [
    "5 seeds × 테스트 61일", "RL: 학습 seed 5개, 휴리스틱: 시뮬레이션 seed 5개",
    "날짜별 시뮬레이션 seed는 모든 정책 공통", "95% 신뢰구간: seed 평균 5개의 t-분포 (아래 식)",
    "정책 비교: 같은 (seed, 날짜) 쌍대 차이의 신뢰구간",
], size=12)
box(s, M, 5.7, W - 2 * M, 1.15, fill=LIGHT)
text(s, M + 0.3, 6.13, 2.0, 0.3, "목적함수", size=13, bold=True, color=TEAL)
eq(s, r"\bar{J}_\lambda \;=\; \dfrac{1}{N} \sum_{i=1}^{N} \left[\; w_i + \lambda\, \max(0,\; w_i - \tau) \;\right]", M + 1.5, 5.93, pt=15, max_w=5.2)
text(s, M + 7.1, 6.13, 2.0, 0.3, "95% 신뢰구간", size=13, bold=True, color=TEAL)
eq(s, r"\bar{x} \;\pm\; t_{0.975,\; n-1}\; \dfrac{s}{\sqrt{n}}\,, \qquad n = 5", M + 8.9, 6.0, pt=15, max_w=3.1)

# 12. main results table -----------------------------------------------
order = ["FCFS", "Threshold60", "Nearest", best0, best2] + RL + [pa]
order = [p for p in dict.fromkeys(order) if p in summ.index]
rows = [["정책", "평균 대기", "P95", "최대", "60분 초과", "최악 자치구", "목적(λ=2)"]]
for p in order:
    lab = p.replace("Static β=", "고정 β=")
    if p == best0:
        lab += " (λ=0 튜닝)"
    if p == best2:
        lab += " (λ=2 튜닝)"
    rows.append([lab, fmt(p, "mean_wait"), fmt(p, "p95_wait"), fmt(p, "max_wait"), fmt(p, "share_over_60", True),
                 fmt(p, "gu_worst_mean"), fmt(p, "objective_l2")])
hl = tuple(i for i, p in enumerate(order, 1) if p in RL)
s = new_slide("결과 1. 테스트 기간 주요 지표", "분 단위, 평균 ±95% CI (5 seeds × 61일) · 시뮬레이션 결과", "sim",
              notes="FCFS·Threshold60은 혼잡 시 대기열이 폭주. RL은 Nearest와 비슷한 평균, 더 짧은 꼬리.")
table(s, M, 1.65, W - 2 * M, rows, col_w=[3.3, 1.45, 1.55, 1.55, 1.45, 1.45, 1.38], size=11, row_h=0.43,
      highlight=hl)
text(s, M, 1.65 + 0.43 * len(rows) + 0.2, W - 2 * M, 0.8,
     "FCFS와 Threshold60은 가장 오래 기다린 사람을 도시 반대편에서도 태우러 가 빈차 이동이 2배 이상 늘고, "
     "혼잡 시간대에 대기열이 폭주한다. '단순한 공정 규칙'이 모두를 더 기다리게 만든다.", size=13, color=MUTED)

# 13. trade-off figure --------------------------------------------------
s = new_slide("결과 2. 효율–형평 트레이드오프", "회색 선 = 고정 β 규칙의 경계, 점 = RL 정책 (95% CI)", "sim",
              notes="RQ2: β=0(Nearest)은 경계의 끝점. 평균을 거의 늘리지 않고 P95를 크게 줄일 수 있음.")
image(s, FIG / "tradeoff.png", M, 1.6, w=7.4, h=5.3)
d_n = {p: paired(p, "Nearest", "p95_wait") for p in RL}
d_m = {p: paired(p, "Nearest", "mean_wait") for p in RL}
card(s, 8.3, 1.6, 4.43, 5.3, "그림 해석", [
    "왼쪽 아래로 갈수록 좋음 (평균↓, P95↓)",
    f"Nearest(β=0)는 평균 최소화에 가깝지만 P95가 가장 큼 → 효율만 보면 꼬리가 길어짐 (RQ2)",
    f"β=0.1~0.2: 평균 +{g(best2,'mean_wait')[0]-g('Nearest','mean_wait')[0]:.1f}분 이내로 "
    f"P95 −{g('Nearest','p95_wait')[0]-g(best2,'p95_wait')[0]:.0f}분",
    "Nearest 대비 쌍대 차이:",
    *[(f"{p}: 평균 {d_m[p][0]:+.2f}±{d_m[p][1]:.2f}, P95 {d_n[p][0]:+.1f}±{d_n[p][1]:.1f}", 1) for p in RL],
], size=12)

# 14. paired differences ------------------------------------------------
s = new_slide("결과 3. 통계적 비교 (쌍대 차이, 95% CI)", "같은 날짜·같은 seed에서의 차이. 0을 포함하면 유의하지 않음", "sim",
              notes="RL vs 검증 튜닝된 고정 규칙이 가장 엄격한 비교.")
rows = [["정책 − 기준", "Δ평균 대기", "ΔP95", "Δ60분 초과분", "Δ목적(λ=2)"]]
for p, ref in [(x, "Nearest") for x in RL] + [(x, best0) for x in RL[:2]] + [(RL[2], best2)]:
    c = [paired(p, ref, k) for k in ("mean_wait", "p95_wait", "excess_over_60", "objective_l2")]
    rows.append([f"{p} − {ref.replace('Static β=', '고정 β=')}"] + [f"{m:+.2f} ±{h:.2f}" for m, h in c])
table(s, M, 1.65, 8.2, rows, col_w=[3.4, 1.2, 1.2, 1.2, 1.2], size=11, row_h=0.45)
txt = []
for p in RL:
    m, h = paired(p, "Nearest", "mean_wait")
    txt.append(f"{p}: 평균 대기 Nearest 대비 {'유의하지 않음' if abs(m) < h else ('유의하게 감소' if m < 0 else '유의하게 증가')}")
bullets(s, 9.1, 1.65, 3.63, 4.5, txt + ["튜닝된 고정 규칙 대비로는 세 RL 모두 목적함수가 같거나 나쁨"], size=14)
card(s, M, 5.15, 8.2, 1.5, "해석", [
    "RL은 Nearest보다 장시간 대기(P95)를 10~20분 줄였지만, 평균 대기는 줄이지 못함",
    "검증기간에 튜닝한 고정 β 규칙이 평균·형평 목적 모두에서 RL과 같거나 더 좋음",
], size=14)

# 14b. per-metric comparison on its own slide
s = new_slide("결과 4. 지표별 비교", "점 = 5 seeds 평균, 막대 = 95% CI · 시뮬레이션 결과", "sim",
              notes="평균은 거의 같고, 꼬리·지역 지표에서 차이가 큼.")
image(s, FIG / "main_bars.png", M, 1.6, w=W - 2 * M, h=5.3)

# 15. learning curves --------------------------------------------------
s = new_slide("결과 5. 학습 곡선", "정식화 B는 안정적이지만(±1분), 학습으로 얻는 개선은 작다", "sim",
              notes="검증 10일 greedy 평가. 음영은 5 seeds 범위.")
image(s, FIG / "learning_curves_B.png", M, 1.6, w=W - 2 * M, h=4.6)
text(s, M, 6.35, W - 2 * M, 0.6, "기준선은 같은 검증 10일·같은 seed로 계산. λ=0 에이전트는 Nearest와 ±1분 범위에서 진동하고, "
     "λ=2 에이전트는 Nearest보다 크게 낫지만 고정 β 규칙에는 못 미침. 정식화 A의 50~900분 진동과 대조적.", size=13, color=MUTED)

# 16. hyperparameters --------------------------------------------------
s = new_slide("결과 6. 하이퍼파라미터 민감도", "λ는 트레이드오프 위의 위치를 바꾸고, 다른 설정의 영향은 작다 (3 seeds)", "sim",
              notes="λ=0.5~5, τ=45/60/90, 학습률, 결정 간격, n-step, Dueling.")
image(s, FIG / "hparam.png", M, 1.5, w=W - 2 * M, h=4.7)
bullets(s, M, 6.25, W - 2 * M, 0.9, [
    "λ↑ → P95↓·평균↑: RL 정책이 고정 β 경계를 따라 이동. 보상함수가 효율–형평 위치를 조절 (RQ3)",
    "결정 간격 30분·4-step return은 평균 39.2~39.4분으로 최적 고정 규칙 수준 (n=3, df=2라 CI가 넓음)"], size=12, gap=2)

# 17. policy interpretation --------------------------------------------
s = new_slide("결과 7. 학습된 정책의 시간대별 우선순위", "시간대별로 선택한 β의 평균 (테스트 61일)", "sim",
              notes="수요 피크와 β의 관계를 해석.")
image(s, FIG / "policy_beta_by_hour.png", M, 1.6, w=7.6, h=5.2)
bp = {}
for lab, pre in json.loads((RES / "main_runs.json").read_text(encoding="utf-8")).items():
    f = RES / f"beta_by_hour_{pre}.csv"
    if f.exists():
        bp[lab] = pd.read_csv(f, index_col=0).iloc[0]
items = []
for lab, prof in bp.items():
    prof.index = prof.index.astype(int)
    day = prof.loc[7:18].mean()
    night = pd.concat([prof.loc[0:5], prof.loc[20:23]]).mean()
    items.append(f"{lab}: 주간(7~18시) 평균 β {day:.2f}, 야간 {night:.2f}")
card(s, 8.5, 1.6, 4.23, 5.2, "해석", items + [
    "λ=0 에이전트도 수요 피크(8~16시)에는 β를 낮춰 효율을, 한산한 밤·저녁에는 β를 높여 오래 기다린 사람을 우선",
    "따라서 여유가 있을 때 형평성에 투자하는 전략을 보상만으로 스스로 학습",
    "λ=2 에이전트는 낮에도 높은 β 유지"], size=12)

# 17b. upper bound (hindsight oracle) --------------------------------------
ob = pd.read_csv(RES / "oracle_bound.csv").set_index(["objective", "policy"])


def ob_cell(t, p):
    r = ob.loc[(t, p)]
    return f"{r.value:.2f}  ({r.diff_vs_fixed:+.2f} ±{r.diff_ci:.2f})"


s = new_slide("결과 8. β 제어로 얻을 수 있는 이득의 상한", "그날 결과를 미리 아는 오라클과 비교. 어떤 RL 기법이든 이 값을 넘을 수 없다", "sim",
              notes="scripts/oracle_bound.py. 오라클은 6개 결과 중 최솟값을 고르므로 낙관적으로 편향된 상한.")
rows = [["정책", "평균 대기 (λ=0)\n값 (고정 β=0.1 대비)", "목적함수 (λ=2)\n값 (고정 β=0.2 대비)"],
        ["검증기간에 튜닝한 고정 β", ob_cell("l0", "고정 β=0.1"), ob_cell("l2", "고정 β=0.2")],
        ["하루 오라클 (날짜별 최적 β)", ob_cell("l0", "하루 오라클"), ob_cell("l2", "하루 오라클")],
        ["시간대 오라클 (4구간별 최적 β)", ob_cell("l0", "시간대 오라클"), ob_cell("l2", "시간대 오라클")],
        ["학습된 RL (DDQN / Fair DDQN)", ob_cell("l0", "Double DQN"), ob_cell("l2", "Fair DDQN (λ=2)")]]
table(s, M, 1.65, 8.2, rows, col_w=[3.0, 2.6, 2.6], size=12, row_h=0.62, highlight=(4,))
lo, l2 = ob.loc[("l0", "시간대 오라클")], ob.loc[("l2", "시간대 오라클")]
stat(s, 9.1, 1.6, 3.6, f"{lo.diff_vs_fixed:+.1f}분", "평균 대기 상한 (미리 알아도)", color=TEAL, size=36)
stat(s, 9.1, 3.0, 3.6, f"{l2.diff_vs_fixed:+.1f}", "형평 목적함수 상한", color=ORANGE, size=36)
eq(s, r"J^{\mathrm{oracle}} \;=\; \dfrac{1}{D} \sum_{d=1}^{D}\; \min_{\beta \,\in\, \mathcal{B}}\, J_d(\beta)", 9.1, 4.1, pt=13, max_w=3.6)
card(s, M, 5.0, W - 2 * M, 1.45, "해석", [
    f"답을 미리 알아도 평균 대기는 고정 규칙보다 약 {abs(lo.diff_vs_fixed) / ob.loc[('l0', '고정 β=0.1')].value:.0%}, "
    f"형평 목적함수는 약 {abs(l2.diff_vs_fixed) / ob.loc[('l2', '고정 β=0.2')].value:.0%}만 개선. 그날 결과를 모르는 실제 정책은 이보다 적게 얻음",
    "따라서 PPO 등 다른 RL 기법을 써도 β 제어 구조에서는 이득이 작다. 의미 있는 개선에는 행동 공간 확장(예: 빈 차 재배치)이 필요",
], size=13)

# 18. RQ answers ---------------------------------------------------------
m_dd, h_dd = paired("Double DQN", "Nearest", "mean_wait")
m_b, h_b = paired("Double DQN", best0, "mean_wait")
p_f, ph_f = paired(RL[2], "Nearest", "p95_wait")
o_f, oh_f = paired(RL[2], best2, "objective_l2")
s = new_slide("연구 질문에 대한 답", "시뮬레이션 결과이며 실제 운영 효과와는 구분해야 함", "sim")
for i, (q, ans, body) in enumerate([
    ("RQ1", "아니오",
     f"Double DQN 평균 대기 Nearest 대비 {m_dd:+.2f}±{h_dd:.2f}분, 튜닝된 고정 규칙 대비 {m_b:+.2f}±{h_b:.2f}분. "
     "평균 효율에서 RL의 이점은 확인되지 않음. 정식화 A는 오히려 크게 악화."),
    ("RQ2", "예",
     f"Nearest는 붕괴하지 않는 규칙 중 P95(116분)·최대 대기가 가장 길다. 반면 β=0.1은 평균(−0.37±0.08분)과 P95(−16.3분)를 동시에 개선 "
     "따라서 효율 중심 정책은 장시간 대기를 불필요하게 악화시킨다. 순수 공정 규칙(FCFS)은 대기열 폭주로 모두를 악화."),
    ("RQ3", "부분적으로 예. 보상의 λ로 트레이드오프를 조절, 튜닝된 규칙을 넘지는 못함",
     f"형평성 DDQN은 Nearest 대비 P95 {p_f:+.1f}±{ph_f:.1f}분. 튜닝된 고정 β 대비 목적함수 차이 {o_f:+.2f}±{oh_f:.2f}. "
     "λ = 0→0.5→1→2→5에 따라 P95가 106→102→101→96→94분으로 단조 감소."),
]):
    y = 1.7 + i * 1.7
    box(s, M, y, W - 2 * M, 1.5, fill=LIGHT)
    text(s, M + 0.3, y + 0.2, 1.2, 0.6, q, size=26, bold=True, color=TEAL)
    text(s, M + 1.6, y + 0.18, 10.4, 0.4, ans, size=16, bold=True, color=NAVY)
    text(s, M + 1.6, y + 0.62, 10.4, 0.85, body, size=13, color=TEXT)

# 19. discussion ---------------------------------------------------------
s = new_slide("토의: 한계와 개선 방향", "결과를 해석할 때 유의할 점과 후속 과제", "design")
card(s, M, 1.7, 5.95, 5.1, "한계", [
    "시뮬레이터 재현성: 저녁 시간대 대기를 15~25분 과소추정, 일별 상관 0.28",
    "차량 ID 부재 → 근무 차량 수·투입 위치·빈차 이동은 가정(A1~A3)",
    "취소 호출 제외 → 대기를 포기한 이용자가 빠져 있음",
    "동 중심점 근사, 임차택시 차량군은 범위 밖",
    "RL의 평균 효율 이득은 튜닝된 단순 규칙과 구별되지 않음",
], size=15, fill="FDE7DA", head_color=ORANGE)
card(s, M + 6.15, 1.7, 5.98, 5.1, "개선 방향", [
    "운영 데이터(차량 교대·휴식) 확보 시 시간대별 공급 재보정",
    "취소 모형(대기 인내 시간 분포) 추가 → 포기 이용자까지 형평성 평가",
    "지역별 β (다중 행동) 또는 정식화 A의 분산 감소(반사실 기준선, 행동 의존 보상 분해)",
    "행동 공간 확장: 빈 차 재배치 (β 제어만으로는 오라클 상한도 1분 남짓)",
    "최대 대기·자치구 격차를 직접 제약하는 제약형 RL",
], size=15)

# 20. conclusion ---------------------------------------------------------
s = new_slide("결론")
bullets(s, M, 1.5, W - 2 * M, 4.0, [
    "특장차 실제 완료 운행 117만 건(전체 173만 건 중)을 재생하고, 실제 대기시간으로 보정·검증한 장애인콜택시 배차 시뮬레이터를 구축하였다.",
    "후보 호출을 직접 고르는 DQN(정식화 A)은 학습에 실패하였고, 우선순위 가중치를 제어하는 DQN(정식화 B)은 안정적으로 학습되었다.",
    "평균 대기에서 RL의 이점은 유의하지 않았으나, 장시간 대기(P95)는 Nearest보다 짧았다.",
    f"사후 오라클로 잰 상한도 고정 규칙 대비 평균 대기 {lo.diff_vs_fixed:+.1f}분에 그쳐, 이 구조에서는 알고리즘보다 행동 공간이 제약 요인이다.",
    "대기시간에 작은 가중치(β≈0.1~0.2)를 주는 것만으로 평균 손실 없이 장시간 대기를 크게 줄일 수 있었다.",
    "이상은 모두 시뮬레이션 결과이며 실제 운영 효과와는 구분해야 한다.",
], size=16, gap=12)
text(s, M, 6.3, W - 2 * M, 0.4, "코드 · 학습된 모델 · 재현 방법:  " + GITHUB, size=14, color=TEXT)

out = ROOT / "report" / "report.pptx"
out.parent.mkdir(exist_ok=True)
prs.save(out)
print("saved", out, len(prs.slides), "slides")
