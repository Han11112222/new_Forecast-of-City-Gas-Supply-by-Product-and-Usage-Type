# app.py — 도시가스 공급량·판매량 예측
# Tab 1: 학습 기간 추천 (기온 학습 기간 + Poly-3 학습 기간)
# Tab 2: 공급량 예측 (Poly-3 + Normal/Best/Conservative)
# Tab 3: 판매량 예측 (냉방용) — 동절기/하절기 분리 모델(Ver1/Ver2/Ver3) + 계획 비교
# ──────────────────────────────────────────────
import re
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import requests
from io import StringIO, BytesIO
import plotly.graph_objects as go
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

st.set_page_config(page_title="도시가스 공급량·판매량 예측", page_icon="📊", layout="wide")

# ══════════════════════════════════════════════
# 접속 비밀번호 (첫 화면 로그인)
# ══════════════════════════════════════════════
APP_PASSWORD = "cbm1234"

if not st.session_state.get("authenticated", False):
    st.title("🔒 도시가스 공급량·판매량 예측")
    st.caption("대성에너지(주) 마케팅본부 · 접속하려면 비밀번호를 입력하세요.")
    with st.form("login_form"):
        _pw_input = st.text_input("비밀번호", type="password", key="login_pw")
        _login_clicked = st.form_submit_button("로그인", type="primary")
    if _login_clicked:
        if _pw_input == APP_PASSWORD:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")
    st.stop()

# ══════════════════════════════════════════════
# 상수
# ══════════════════════════════════════════════
# ── 구글 스프레드시트 ID ──
SHEET1_ID = "1gIhArPlLBJ9fwlaqXtZWxiKlSK9hbRuz6HcDw_Yf7Is"   # 상품별 공급량 실적
SHEET2_ID = "13HrIz6OytYDykXeXzXJ02I6XbaKin1YaKBoO2kBd6Bs"   # 일별 기온/공급량
SHEET3_ID = "1-8RIPIkjnVXxoh5QJs6598nnHkWOGmrO655jr3b3g04"   # 상품별 판매량 실적
SHEET4_ID = "1a_3OgmZxJvKw2GxsH_QIXdGNqWcwgpZPb2sKUQAI0vE"   # 사업계획 실적 추정(2026년)
SUPPLY_PLAN_SHEET_ID = "1PSzKts5lL_zNNi_vfKlW1CdNZasTA-jBj_UCNEtu-x0"   # 상품별공급량계획 (2026 추정실적 포함)

SHEET1_URL = f"https://docs.google.com/spreadsheets/d/{SHEET1_ID}/export?format=csv&gid=0"
SHEET2_URL = f"https://docs.google.com/spreadsheets/d/{SHEET2_ID}/export?format=csv&gid=0"
SHEET3_URL = f"https://docs.google.com/spreadsheets/d/{SHEET3_ID}/export?format=csv&gid=0"
SHEET4_URL = f"https://docs.google.com/spreadsheets/d/{SHEET4_ID}/export?format=csv&gid=0"
SUPPLY_PLAN_SHEET_URL = f"https://docs.google.com/spreadsheets/d/{SUPPLY_PLAN_SHEET_ID}/export?format=csv&gid=0"
SUPPLY_PLAN_UNIT_TO_MJ = 1000  # 상품별공급량계획 시트 단위: GJ → MJ 변환

# ── 상품 목록 (Sheet 1 기준) ──
HOUSING_PRODUCTS = ["취사용", "개별난방용", "중앙난방용", "자가열전용"]
OTHER_PRODUCTS   = ["일반용", "냉난방공조용", "업무난방용", "산업용",
                    "수송용", "열병합용", "연료전지용", "열전용설비용", "주한미군"]
PRODUCT_LIST     = HOUSING_PRODUCTS + OTHER_PRODUCTS
N_HOUSING = len(HOUSING_PRODUCTS)
N_OTHER   = len(OTHER_PRODUCTS)
BIO_SKIP_AFTER_N_OTHER = 5   # 수송용 다음에 BIO가스 행 건너뛰기
DATA_START_COL  = 3           # 상품별분배 데이터 시작열 (D열=3)

# ── 테이블 제목 검색 키워드 (Sheet 1) ──
SUPPLY_TITLE_VARIANTS = ["상품별 분배", "상품별분배"]

# ── 판매량 상품 매핑 (Sheet 3 → Sheet 1 이름) ──
SALES_TO_SUPPLY_NAME = {"냉방용": "냉난방공조용"}  # Sheet 3에서 '냉방용' = Sheet 1 '냉난방공조용'

# ── 공급량 → 판매량 상품 매핑 (Sheet 1 이름 → Sheet 3 이름) ──
SUPPLY_TO_SALES_NAME = {
    "취사용": "취사용",
    "개별난방용": "개별난방용",
    "중앙난방용": "중앙난방용",
    "자가열전용": "자가열전용",
    "일반용": "일반용",
    "냉난방공조용": "냉방용",
    "업무난방용": "업무난방용",
    "산업용": "산업용",
    "수송용": "수송용(CNG)",
    "열병합용": "열병합용",
    "연료전지용": "연료전지용",
    "열전용설비용": "열전용설비용",
    "주한미군": "주한미군",
}

MONTH_KR = [f"{m}월" for m in range(1, 13)]

# ══════════════════════════════════════════════
# 스타일
# ══════════════════════════════════════════════
st.markdown("""
<style>
h1 { color: #1a3c5e; border-bottom: 3px solid #1F5FBF; padding-bottom: 0.3rem; }
.sub { font-size:1.05rem; font-weight:600; color:#2c5f8a; margin:1rem 0 0.3rem 0; }
.info-box {
    background:#f4f8fc; border-radius:8px; padding:0.9rem 1.4rem;
    margin-bottom:1rem; border-left:4px solid #2c5f8a;
    font-size:0.92rem; line-height:1.8;
}
table.centered-table { width:100%; table-layout:fixed; }
table.centered-table th, table.centered-table td { text-align:center !important; }
table.centered-table.gray-head thead th { background:#E5E7EB !important; }
/* 사이드바 메뉴 스타일 */
section[data-testid="stSidebar"] .stRadio > label { font-weight: 600; }
section[data-testid="stSidebar"] .stRadio > div { gap: 0.2rem; }
/* 예측 연도 multiselect chip 스타일 (푸른색) */
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background-color: #E8F1FD !important;
    border: 1.5px solid #5B96E8 !important;
    color: #1F4E8C !important;
    border-radius: 16px !important;
    font-weight: 600 !important;
}
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] span {
    color: #1F4E8C !important;
}
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] svg {
    fill: #1F4E8C !important;
}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #1F5FBF !important; border-color: #1F5FBF !important; color: #fff !important;
}
button[data-testid="stBaseButton-primary"] p { color: #fff !important; }
</style>
""", unsafe_allow_html=True)


# ── 공통 그래프 레이아웃 ──
CHART_LAYOUT = dict(
    font=dict(family="Pretendard, -apple-system, sans-serif", size=13),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=50, b=50, l=60, r=30),
    hovermode="x unified",
    legend=dict(
        orientation="h", yanchor="bottom", y=-0.18,
        xanchor="center", x=0.5,
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="rgba(0,0,0,0.1)", borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        showgrid=False, showline=True,
        linecolor="rgba(0,0,0,0.15)", linewidth=1,
        tickfont=dict(size=12),
    ),
    yaxis=dict(
        showgrid=True, gridcolor="rgba(0,0,0,0.06)", gridwidth=1,
        showline=False, zeroline=False,
        tickfont=dict(size=12),
    ),
)

# ══════════════════════════════════════════════
# 데이터 로드 함수
# ══════════════════════════════════════════════

DEFAULT_TRAIN_YEAR_MIN, DEFAULT_TRAIN_YEAR_MAX = 2019, 2025

def default_train_years(years):
    """학습 연도 multiselect 공통 기본값: 2019~2025년 (해당 연도가 없으면 최근 3개년)."""
    ys = [y for y in years if DEFAULT_TRAIN_YEAR_MIN <= y <= DEFAULT_TRAIN_YEAR_MAX]
    if ys: return ys
    return list(years[-3:]) if len(years) >= 3 else list(years)


def _find_row_containing(raw, text_variants, search_cols=(0, 1, 2, 3)):
    """raw(DataFrame, header=None)에서 텍스트 포함 행 찾기"""
    max_col = min(raw.shape[1], max(search_cols) + 1)
    for r in range(len(raw)):
        for c in range(max_col):
            val = raw.iat[r, c]
            if pd.isna(val):
                continue
            for t in text_variants:
                if t in str(val):
                    return r
    return None


def _extract_supply_table(raw):
    title_idx = _find_row_containing(raw, SUPPLY_TITLE_VARIANTS)
    if title_idx is None:
        return None, "상품별 분배 테이블을 찾을 수 없습니다."
    header_idx = title_idx + 1
    housing_rows = [header_idx + i for i in range(1, N_HOUSING + 1)]
    subtotal1_row = header_idx + N_HOUSING + 1
    other_before = [subtotal1_row + i for i in range(1, BIO_SKIP_AFTER_N_OTHER + 1)]
    bio_row = subtotal1_row + BIO_SKIP_AFTER_N_OTHER + 1
    n_after = N_OTHER - BIO_SKIP_AFTER_N_OTHER
    other_after = [bio_row + i for i in range(1, n_after + 1)]
    other_rows = other_before + other_after
    data_rows = housing_rows + other_rows
    dates = pd.to_datetime(raw.iloc[header_idx, DATA_START_COL:], errors="coerce")
    valid_cols = [i for i, d in enumerate(dates) if pd.notna(d)]
    dates_valid = dates.iloc[valid_cols]
    if len(valid_cols) == 0:
        return None, "헤더 행에서 날짜를 인식하지 못했습니다."
    result = {}
    for idx, row_i in enumerate(data_rows):
        if row_i >= len(raw):
            continue
        product = PRODUCT_LIST[idx]
        vals = pd.to_numeric(
            raw.iloc[row_i, DATA_START_COL:].iloc[valid_cols]
            .astype(str).str.replace(",", ""), errors="coerce"
        ).values
        result[product] = vals
    df = pd.DataFrame(result, index=dates_valid)
    df.index.name = "날짜"
    return df, None


@st.cache_data(ttl=1800)
def load_sheet1_supply():
    try:
        resp = requests.get(SHEET1_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None)
    except Exception as e:
        return None, f"Sheet 1 로드 실패: {e}"
    df, err = _extract_supply_table(raw)
    if err:
        return None, err
    return df, None


@st.cache_data(ttl=1800)
def load_sheet2_temperature():
    try:
        resp = requests.get(SHEET2_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception as e:
        return None, f"Sheet 2 로드 실패: {e}"
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = None
    for c in raw.columns:
        if c in ["일자", "날짜", "date", "Date"]:
            date_col = c; break
    if date_col is None:
        return None, "Sheet 2에서 '일자' 열을 찾을 수 없습니다."
    temp_col = None
    for c in raw.columns:
        if "평균기온" in c or "기온" in c:
            temp_col = c; break
    if temp_col is None:
        return None, "Sheet 2에서 '평균기온' 열을 찾을 수 없습니다."
    supply_col = None
    for c in raw.columns:
        if "공급량" in c and "MJ" in c:
            supply_col = c; break
    df = pd.DataFrame()
    df["일자"] = pd.to_datetime(raw[date_col], errors="coerce")
    df["평균기온"] = pd.to_numeric(
        raw[temp_col].astype(str).str.replace(",", ""), errors="coerce")
    if supply_col:
        df["공급량_MJ"] = pd.to_numeric(
            raw[supply_col].astype(str).str.replace(",", ""), errors="coerce")
    for label in ["최저", "최고"]:
        for c in raw.columns:
            if label in c:
                df[label] = pd.to_numeric(
                    raw[c].astype(str).str.replace(",", ""), errors="coerce")
                break
    df = df.dropna(subset=["일자", "평균기온"]).sort_values("일자").reset_index(drop=True)
    df["연"] = df["일자"].dt.year
    df["월"] = df["일자"].dt.month
    df["일"] = df["일자"].dt.day
    return df, None


@st.cache_data(ttl=1800)
def load_sheet3_sales():
    try:
        resp = requests.get(SHEET3_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception as e:
        return None, f"Sheet 3 로드 실패: {e}"
    raw.columns = [str(c).strip() for c in raw.columns]
    if "연" not in raw.columns and "년" in raw.columns:
        raw.rename(columns={"년": "연"}, inplace=True)
    for c in raw.columns:
        if c not in ["일자", "날짜", "date"]:
            raw[c] = pd.to_numeric(
                raw[c].astype(str).str.replace(",", ""), errors="coerce")
    if "날짜" not in raw.columns and "일자" not in raw.columns:
        if "연" in raw.columns and "월" in raw.columns:
            raw["날짜"] = pd.to_datetime(
                raw["연"].astype(int).astype(str) + "-" +
                raw["월"].astype(int).astype(str) + "-01", errors="coerce")
    raw = raw.dropna(subset=["연", "월"]).reset_index(drop=True)
    raw["연"] = raw["연"].astype(int)
    raw["월"] = raw["월"].astype(int)
    return raw, None


@st.cache_data(ttl=1800)
def load_sheet4_plan_actuals():
    """사업계획 실적 추정(2026년) 스프레드시트에서 상품별 월별 실적 로드"""
    try:
        resp = requests.get(SHEET4_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None)
    except Exception as e:
        return None, f"Sheet 4 (사업계획 실적) 로드 실패: {e}"
    # 스프레드시트 구조 (CSV 열 인덱스):
    # col0=빈열(A), col1=비고(B), col2=상품(C), col3~14=1~12월(D~O), col15=소계(P)
    # 비고 열은 병합 셀이라 개별난방용 등 하위 행은 비어있음 → 상품명은 col2 사용
    result = {}  # {상품명: {월: 값}}
    for _, row in raw.iterrows():
        prod_name = str(row.iloc[2]).strip() if len(row) > 2 and pd.notna(row.iloc[2]) else ""
        if not prod_name or prod_name in ("상품", "소 계", "합 계", "소계", "합계"):
            continue
        monthly = {}
        for m in range(1, 13):
            col_idx = m + 2  # column 3=1월(D), column 4=2월(E), ..., column 14=12월(O)
            if col_idx < len(row):
                val = row.iloc[col_idx]
                if pd.notna(val):
                    try:
                        monthly[m] = float(str(val).replace(",", ""))
                    except ValueError:
                        pass
        if monthly:
            result[prod_name] = monthly
    return result, None


@st.cache_data(ttl=1800)
def load_plan_actual_est_2026():
    """상품별공급량계획 스프레드시트에서 '4. 2026년 추정실적' 섹션의 월별 데이터 로드
    구조: A열=그룹(병합셀), B열=상품명, C~N열=1~12월 (단위 GJ → ×1000 → MJ)
    반환: {상품명: {월: 값(MJ)}}, 에러메시지
    """
    try:
        resp = requests.get(SUPPLY_PLAN_SHEET_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None, dtype=str, keep_default_na=False)
    except Exception as e:
        return None, f"상품별공급량계획 시트 로드 실패: {e}"

    # '2026년 추정실적' 섹션 찾기 — 마지막(가장 아래) 매치 사용
    start_idx = None
    for i in range(len(raw)):
        found = False
        for j in range(min(5, raw.shape[1])):
            cell = str(raw.iat[i, j])
            if "2026" in cell and "추정실적" in cell:
                found = True
                break
        if not found:
            row_text = " ".join(str(raw.iat[i, j]) for j in range(min(5, raw.shape[1])))
            if "2026" in row_text and "추정실적" in row_text:
                found = True
        if found:
            start_idx = i

    if start_idx is None:
        return None, "'2026년 추정실적' 섹션을 찾을 수 없습니다."

    # '구분' 헤더 행 찾기 (start_idx 이후 5행 이내, A열 또는 B열)
    header_idx = start_idx
    for i in range(start_idx, min(start_idx + 5, len(raw))):
        col_a = str(raw.iat[i, 0]).strip()
        col_b = str(raw.iat[i, 1]).strip() if raw.shape[1] > 1 else ""
        if col_b == "구분" or col_a == "구분":
            header_idx = i
            break

    # 데이터 행: header_idx+1 부터 '합계' 행까지
    # A열(col0)=그룹(병합셀), B열(col1)=상품명, C~N열(col2~col13)=1~12월
    result = {}
    for i in range(header_idx + 1, len(raw)):
        col_a = str(raw.iat[i, 0]).strip()
        prod_name = str(raw.iat[i, 1]).strip() if raw.shape[1] > 1 else ""

        # 합계 행 감지
        if col_a == "합계" or prod_name == "합계":
            break
        if not prod_name and not col_a:
            continue
        # 소계 행 스킵
        if col_a == "소계" or prod_name == "소계":
            continue

        if not prod_name:
            # 독립 상품(산업용, 열병합용, 연료전지 등)은 A열에만 이름이 있고 B열이 비어있음
            prod_name = col_a

        # 상품명에서 "용" 뒤의 숫자 제거 (일반용1 → 일반용 등은 그대로 유지)
        # 소계/합계가 아닌 빈 행 스킵
        if not prod_name:
            continue

        monthly = {}
        for m in range(1, 13):
            col_idx = m + 1  # col2=C=1월, col3=D=2월, ..., col13=N=12월
            if col_idx < raw.shape[1]:
                val_str = str(raw.iat[i, col_idx]).replace(",", "").strip()
                try:
                    val = float(val_str)
                    if val != 0:
                        monthly[m] = val * SUPPLY_PLAN_UNIT_TO_MJ  # GJ → MJ
                except ValueError:
                    pass

        if monthly:
            # 상품명 정규화: forecast_app.py의 상품명과 매칭
            # 스프레드시트: "개별난방" → forecast_app: "개별난방용"
            name_map = {
                "취사": "취사용",
                "개별난방": "개별난방용",
                "중앙난방": "중앙난방용",
                "업무난방": "업무난방용",
                "냉난방": "냉난방공조용",
                "냉방": "냉난방공조용",
                "연료전지": "연료전지용",
                "CNG": "수송용",
                "BIO": "수송용",
            }
            # "일반용1", "일반용2" 등 → "일반용"
            if prod_name.startswith("일반용"):
                mapped = "일반용"
            else:
                mapped = name_map.get(prod_name, prod_name)
                # "용"이 이미 붙어있는 경우 그대로 사용
                if prod_name.endswith("용") and prod_name not in name_map:
                    mapped = prod_name

            # 같은 상품명으로 매핑되는 경우 월별 합산 (CNG+BIO → 수송용, 일반용1+일반용2 → 일반용)
            if mapped in result:
                for m, v in monthly.items():
                    result[mapped][m] = result[mapped].get(m, 0) + v
            else:
                result[mapped] = monthly

    return result, None


def get_monthly_avg_temp(temp_daily: pd.DataFrame) -> pd.DataFrame:
    return (
        temp_daily.groupby(["연", "월"])["평균기온"]
        .mean().reset_index()
        .rename(columns={"평균기온": "월평균기온"})
    )


def get_cooling_period_temp(temp_daily: pd.DataFrame) -> pd.DataFrame:
    """
    검침 기간 평균기온: 전월 16일~말일 + 당월 1일~15일.
    반환: DataFrame(columns=[연, 월, 검침기온])
    """
    rows = []
    for (y, m), _ in temp_daily.groupby(["연", "월"]):
        cur_half = temp_daily[
            (temp_daily["연"] == y) & (temp_daily["월"] == m) & (temp_daily["일"] <= 15)
        ]["평균기온"]
        if m == 1:
            py, pm = y - 1, 12
        else:
            py, pm = y, m - 1
        prev_half = temp_daily[
            (temp_daily["연"] == py) & (temp_daily["월"] == pm) & (temp_daily["일"] >= 16)
        ]["평균기온"]
        combined = pd.concat([prev_half, cur_half])
        if len(combined) >= 5:
            rows.append({"연": int(y), "월": int(m), "검침기온": combined.mean()})
    return pd.DataFrame(rows)


def get_cooling_period_daily_temps(temp_daily: pd.DataFrame) -> dict:
    """
    검침기간별 일별 기온 목록 (일별합산 예측용).
    반환: {(연, 월): np.array([일별 평균기온])}
    """
    result = {}
    for (y, m), _ in temp_daily.groupby(["연", "월"]):
        cur_half = temp_daily[
            (temp_daily["연"] == y) & (temp_daily["월"] == m) & (temp_daily["일"] <= 15)
        ]["평균기온"].dropna().values
        if m == 1:
            py, pm = y - 1, 12
        else:
            py, pm = y, m - 1
        prev_half = temp_daily[
            (temp_daily["연"] == py) & (temp_daily["월"] == pm) & (temp_daily["일"] >= 16)
        ]["평균기온"].dropna().values
        combined = np.concatenate([prev_half, cur_half])
        if len(combined) >= 5:
            result[(int(y), int(m))] = combined
    return result


def merge_supply_and_temp(supply_df, temp_monthly):
    flat = supply_df.copy()
    flat["연"] = flat.index.year
    flat["월"] = flat.index.month
    flat = flat.reset_index(drop=True)
    merged = flat.merge(temp_monthly, on=["연", "월"], how="inner")
    product_cols = [c for c in merged.columns if c in PRODUCT_LIST]
    merged = merged[merged[product_cols].sum(axis=1) > 0].reset_index(drop=True)
    return merged


# ══════════════════════════════════════════════
# Poly-3 모델 함수
# ══════════════════════════════════════════════

def fit_poly3(x_train, y_train, x_pred):
    m = (~np.isnan(x_train)) & (~np.isnan(y_train))
    x_tr, y_tr = x_train[m], y_train[m]
    x_pred = np.asarray(x_pred, dtype=float)
    if len(x_tr) < 4:
        return np.full_like(x_pred, np.nan, dtype=float), 0.0, None, None
    poly = PolynomialFeatures(degree=3, include_bias=False)
    Xtr = poly.fit_transform(x_tr.reshape(-1, 1))
    model = LinearRegression().fit(Xtr, y_tr)
    r2 = model.score(Xtr, y_tr)
    y_pred = np.full_like(x_pred, np.nan, dtype=float)
    valid = ~np.isnan(x_pred)
    if valid.any():
        y_pred[valid] = model.predict(poly.transform(x_pred[valid].reshape(-1, 1)))
    return y_pred, r2, model, poly


def poly_eq_text(model):
    if model is None:
        return ""
    c = model.coef_
    c1, c2, c3 = (c[0] if len(c) > 0 else 0,
                   c[1] if len(c) > 1 else 0,
                   c[2] if len(c) > 2 else 0)
    d = model.intercept_
    return f"y = {c3:+,.4f}x³ {c2:+,.4f}x² {c1:+,.4f}x {d:+,.4f}"


def predict_daily_avg(model, poly, daily_temps):
    if model is None or poly is None or daily_temps is None or len(daily_temps) == 0:
        return np.nan
    X = poly.transform(daily_temps.reshape(-1, 1))
    preds = model.predict(X)
    return float(np.mean(preds))


def recommend_train_ranges(merged_df, product, end_year=None):
    if end_year is None:
        end_year = int(merged_df["연"].max())
    min_year = int(merged_df["연"].min())
    actual = merged_df[merged_df["연"] == end_year][["월", "월평균기온", product]].dropna()
    if actual.empty or len(actual) < 3:
        return pd.DataFrame()
    x_actual = actual["월평균기온"].values.astype(float)
    y_actual = actual[product].values.astype(float)
    rows = []
    for sy in range(min_year, end_year):
        n_years = end_year - sy
        train = merged_df[
            (merged_df["연"] >= sy) & (merged_df["연"] < end_year)
        ][["월평균기온", product]].dropna()
        if len(train) < 12:
            rows.append({"시작연도": sy, "종료연도": end_year - 1,
                "기간": f"{sy}~{end_year - 1}", "추천연도": f"최근 {n_years}년", "R2": np.nan})
            continue
        x_tr = train["월평균기온"].values.astype(float)
        y_tr = train[product].values.astype(float)
        y_pred, _, _, _ = fit_poly3(x_tr, y_tr, x_actual)
        ss_res = np.sum((y_actual - y_pred) ** 2)
        ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rows.append({"시작연도": sy, "종료연도": end_year - 1,
            "기간": f"{sy}~{end_year - 1}", "추천연도": f"최근 {n_years}년",
            "R2": float(r2) if not np.isnan(r2) else np.nan})
    df = pd.DataFrame(rows)
    df = df.sort_values("R2", ascending=False, na_position="last").reset_index(drop=True)
    return df


def recommend_temp_period(merged_df, product, temp_daily, end_year=None,
                          fixed_train_years=3):
    if end_year is None:
        end_year = int(merged_df["연"].max())
    train_start = end_year - fixed_train_years
    train = merged_df[
        (merged_df["연"] >= train_start) & (merged_df["연"] < end_year)
    ][["월평균기온", product]].dropna()
    if len(train) < 12:
        return pd.DataFrame()
    x_tr = train["월평균기온"].values.astype(float)
    y_tr = train[product].values.astype(float)
    actual = merged_df[merged_df["연"] == end_year][["월", product]].dropna()
    if actual.empty or len(actual) < 3:
        return pd.DataFrame()
    y_actual = actual[product].values.astype(float)
    temp_by_ym = temp_daily.groupby(["연", "월"])["평균기온"].mean().reset_index()
    periods = [1, 2, 3, 5]
    results = []
    for n_years in periods:
        past_years = list(range(end_year - n_years, end_year))
        period_str = f"{min(past_years)}~{max(past_years)}" if len(past_years) > 1 else str(past_years[0])
        rec_label = f"과거 {n_years}년평균"
        past_temps = temp_by_ym[temp_by_ym["연"].isin(past_years)]
        if past_temps.empty:
            results.append({"기간": period_str, "추천연도": rec_label, "R2": np.nan}); continue
        avg_by_month = past_temps.groupby("월")["평균기온"].mean().reset_index()
        avg_by_month.rename(columns={"평균기온": "예측기온"}, inplace=True)
        compare = actual[["월"]].merge(avg_by_month, on="월", how="inner")
        if len(compare) < 3 or len(compare) != len(y_actual):
            results.append({"기간": period_str, "추천연도": rec_label, "R2": np.nan}); continue
        x_pred = compare["예측기온"].values.astype(float)
        y_pred, _, _, _ = fit_poly3(x_tr, y_tr, x_pred)
        ss_res = np.sum((y_actual - y_pred) ** 2)
        ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        results.append({"기간": period_str, "추천연도": rec_label, "R2": float(r2)})
    return pd.DataFrame(results)


# ══════════════════════════════════════════════
# 유틸
# ══════════════════════════════════════════════

def render_centered_table(df, float_cols=None, int_cols=None, pct_cols=None, index=False, extra_class=""):
    float_cols = float_cols or []; int_cols = int_cols or []; pct_cols = pct_cols or []
    show = df.copy()
    for c in float_cols:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{x:.2f}")
    for c in int_cols:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{int(round(x)):,}")
    for c in pct_cols:
        if c in show.columns:
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{x:.4f}")
    st.markdown(show.to_html(index=index, classes=f"centered-table {extra_class}".strip()), unsafe_allow_html=True)


def _render_highlight_table(df, headers=None, pct_cols=None):
    pct_cols = pct_cols or []
    cols = list(df.columns)
    if headers is None:
        headers = cols
    html_rows = ""
    for _, row in df.iterrows():
        rank = row.iloc[0]
        if rank == 1:
            style = ' style="background-color:#e8f4fd; font-weight:bold;"'
        else:
            style = ""
        html_rows += f"<tr{style}>"
        for c in cols:
            v = row[c]
            if c in pct_cols:
                v = "" if pd.isna(v) else f"{float(v):.4f}"
            html_rows += f"<td>{v}</td>"
        html_rows += "</tr>"
    header_html = "".join(f"<th>{h}</th>" for h in headers)
    st.markdown(f"""
    <table class="centered-table">
    <thead><tr>{header_html}</tr></thead>
    <tbody>{html_rows}</tbody>
    </table>""", unsafe_allow_html=True)


def _make_scatter_chart(x_train, y_train, title, xlab, ylab, r2):
    _v = (~np.isnan(x_train)) & (~np.isnan(y_train))
    xv, yv = x_train[_v], y_train[_v]
    xx = np.linspace(xv.min() - 2, xv.max() + 2, 200)
    yy, _, _, _ = fit_poly3(xv, yv, xx)
    pred_tr, _, _, _ = fit_poly3(xv, yv, xv)
    resid_std = np.std(yv - pred_tr) if len(yv) > 1 else 0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xv, y=yv, mode="markers", name="학습 샘플",
        marker=dict(size=6, opacity=0.6, color="#3b82f6"),
        hovertemplate=f"{xlab}=%{{x:.1f}}<br>{ylab}=%{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", name="Poly-3 회귀",
        line=dict(color="#e8501a", width=2.5)))
    if resid_std > 0:
        fig.add_trace(go.Scatter(
            x=np.concatenate([xx, xx[::-1]]),
            y=np.concatenate([yy + 1.96 * resid_std, (yy - 1.96 * resid_std)[::-1]]),
            fill="toself", fillcolor="rgba(232,80,26,0.10)",
            line=dict(width=0), name="95% 신뢰구간"))
    fig.update_layout(**CHART_LAYOUT)
    fig.update_layout(
        title=dict(text=f"{title} (R²={r2:.4f})", font=dict(size=14, color="#1f2937")),
        xaxis_title=xlab, yaxis_title=ylab,
        margin=dict(t=50, b=70, l=60, r=30),
        legend=dict(orientation="h", yanchor="top", y=-0.13,
                    xanchor="center", x=0.5, font=dict(size=10)),
        height=420)
    return fig


def _poly3_eq_T(model):
    """Poly-3 모델 식을 'y = a·T³ - b·T² - c·T + d' 형태로 (천단위 콤마, 소수 1자리)."""
    c1, c2, c3 = model.coef_[0], model.coef_[1], model.coef_[2]
    d = model.intercept_
    eq = f"y = {'-' if c3 < 0 else ''}{abs(c3):,.1f}·T³"
    for v, sfx in ((c2, "·T²"), (c1, "·T"), (d, "")):
        eq += f" {'-' if v < 0 else '+'} {abs(v):,.1f}{sfx}"
    return eq


def md_safe_corr(text):
    """Streamlit 마크다운에서 '~' 두 개 사이가 취소선이 되지 않도록 이스케이프."""
    return str(text).replace("~", "\\~")


def fmt_years_corr(years):
    ys = sorted(int(y) for y in years)
    if len(ys) > 1 and ys == list(range(ys[0], ys[-1] + 1)):
        return f"{ys[0]}~{ys[-1]}년"
    return "·".join(str(y) for y in ys) + "년"


def make_temp_supply_corr_chart(x, y, xlab="기온(℃)", ylab="공급량(MJ)", ci_level=0.90, height=460,
                                marker_size=7):
    """
    기온–공급량 상관 산점도 + Poly-3 회귀선 + 신뢰구간(기본 90%) 밴드.
    신뢰구간은 회귀선(평균 예측값)의 구간: se = sqrt(s² · x0ᵀ(XᵀX)⁻¹x0), t분포 사용.
    반환: (fig, r2, 식 문자열)
    """
    m = (~np.isnan(x)) & (~np.isnan(y))
    xv, yv = np.asarray(x, float)[m], np.asarray(y, float)[m]
    if len(xv) < 5:
        return None, np.nan, ""
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X = poly.fit_transform(xv.reshape(-1, 1))
    model = LinearRegression().fit(X, yv)
    r2 = model.score(X, yv)

    xx = np.linspace(xv.min(), xv.max(), 200)
    XX = poly.transform(xx.reshape(-1, 1))
    yy = model.predict(XX)

    # 회귀선 신뢰구간 (OLS)
    n, k = X.shape[0], X.shape[1] + 1
    Xd = np.column_stack([np.ones(n), X])
    XXd = np.column_stack([np.ones(len(xx)), XX])
    resid = yv - model.predict(X)
    dof = max(n - k, 1)
    s2 = float(resid @ resid) / dof
    try:
        from scipy.stats import t as _t
        tval = float(_t.ppf(0.5 + ci_level / 2, dof))
    except Exception:
        tval = 1.645 if ci_level == 0.90 else 1.96
    cov = np.linalg.pinv(Xd.T @ Xd)
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", XXd, cov, XXd) * s2, 0))
    lo, hi = yy - tval * se, yy + tval * se

    ci_txt = f"{int(round(ci_level * 100))}% CI"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xv, y=yv, mode="markers", name="샘플",
        marker=dict(size=marker_size, opacity=0.55, color="#2f6fa8"),
        hovertemplate=f"{xlab}=%{{x:.1f}}<br>{ylab}=%{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=np.concatenate([xx, xx[::-1]]), y=np.concatenate([hi, lo[::-1]]),
        fill="toself", fillcolor="rgba(147,197,253,0.35)", line=dict(width=0),
        name=ci_txt, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=xx, y=yy, mode="lines", name="Poly-3",
        line=dict(color="#2ca02c", width=3),
        hovertemplate=f"{xlab}=%{{x:.1f}}<br>Poly-3=%{{y:,.0f}}<extra></extra>"))
    fig.update_layout(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=20, b=60, l=20, r=20),
        xaxis=dict(title=xlab, showline=True, linecolor="#333", zeroline=False,
                   gridcolor="rgba(0,0,0,0)", ticks="outside"),
        yaxis=dict(title=dict(text=ylab, standoff=12), tickformat=",", automargin=True,
                   showline=True, linecolor="#333",
                   zeroline=False, gridcolor="rgba(0,0,0,0)", rangemode="tozero", ticks="outside"),
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.01, font=dict(size=12)),
        hovermode="closest",
        dragmode="pan",   # 휠 확대 후 드래그로 이동
    )
    return fig, r2, _poly3_eq_T(model)


def _make_line_chart(traces_data, title, xlab, ylab, height=420):
    fig = go.Figure()
    for t in traces_data:
        line_kw = dict(color=t.get("color", "#2563eb"), width=t.get("width", 2.5))
        if t.get("dash"):
            line_kw["dash"] = t["dash"]
        scatter_kw = dict(
            x=t["x"], y=t["y"], name=t["name"],
            mode="lines+markers", line=line_kw,
            marker=dict(size=t.get("marker_size", 7)),
        )
        if t.get("customdata") is not None:
            scatter_kw["customdata"] = t["customdata"]
            extra = t.get("hover_extra", "")
            scatter_kw["hovertemplate"] = f"%{{x}} %{{y:,.0f}}{extra}<extra></extra>"
        else:
            scatter_kw["hovertemplate"] = f"%{{x}} %{{y:,.0f}}<extra></extra>"
        fig.add_trace(go.Scatter(**scatter_kw))
    fig.update_layout(**CHART_LAYOUT)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#1f2937")),
        xaxis_title=xlab, yaxis_title=ylab,
        yaxis_rangemode="tozero",
        margin=dict(t=50, b=70, l=60, r=30),
        legend=dict(orientation="h", yanchor="top", y=-0.13,
                    xanchor="center", x=0.5, font=dict(size=10)),
        height=height, dragmode="pan")
    return fig


# ══════════════════════════════════════════════
# 냉방용 사용량 분석 심화ver — Tab 3 전용
# ══════════════════════════════════════════════

LINE_COLORS = {
    '실제_공급량합계':     "#1f4e9c",
    '방법1_예측(정밀)':    "#2ecc71",
    '방법2_예측(단순)':    "#f39c12",
    '판매량_실적':       "#dc2626",
    '예측_판매량_v1':         "#66b2ff",
    '예측_판매량_v2':      "#f39c12",
    '예측_판매량_v3':      "#8e44ad",
    '판매량_계획':         "#f1948a",
    '검침기온':           "#059669",
}

SERIES_LABELS = {
    '판매량_실적':  '실적',
    '예측_판매량_v1':    '기존 단일 3차식',
    '예측_판매량_v2': '분리·3차식(참고)',
    '예측_판매량_v3': '분리·2차식',
    '판매량_계획':    '판매량 계획',
}



def render_line_chart(df, x_col, y_cols, height=420, title=None,
                      secondary_col=None, secondary_name=None, secondary_suffix="℃",
                      show_hdd_cdd=False):
    fig = go.Figure()
    for col in y_cols:
        if col not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[col], mode="lines+markers",
            name=SERIES_LABELS.get(col, col),
            line=dict(color=LINE_COLORS.get(col), width=2.2),
            marker=dict(size=5),
        ))
    has_secondary = secondary_col is not None and secondary_col in df.columns
    if has_secondary:
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[secondary_col], mode="lines+markers",
            name=secondary_name or secondary_col,
            line=dict(color=LINE_COLORS.get(secondary_col, "#059669"), width=2, dash="dot"),
            marker=dict(size=5, symbol="diamond"),
            yaxis="y2",
        ))
    layout_kwargs = dict(
        height=height,
        margin=dict(t=40 if title else 10, b=10, l=50, r=80 if (has_secondary and show_hdd_cdd) else (50 if has_secondary else 20)),
        hovermode="x unified",
        yaxis=dict(rangemode="tozero", tickformat=","),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    if has_secondary:
        layout_kwargs["yaxis2"] = dict(
            overlaying="y", side="right", showgrid=False,
            ticksuffix=secondary_suffix, title=None,
        )
    if title:
        layout_kwargs["title"] = title
    fig.update_layout(**layout_kwargs)

    if show_hdd_cdd and has_secondary:
        fig.add_shape(
            type="rect", xref="paper", yref="y2",
            x0=0, x1=1, y0=WINTER_T, y1=SUMMER_T,
            fillcolor="rgba(251, 191, 36, 0.10)",
            line=dict(width=0), layer="below",
        )
        fig.add_shape(
            type="line", xref="paper", yref="y2",
            x0=0, x1=1, y0=WINTER_T, y1=WINTER_T,
            line=dict(color="rgba(37, 99, 235, 0.55)", width=1.8, dash="dash"),
            layer="above",
        )
        fig.add_shape(
            type="line", xref="paper", yref="y2",
            x0=0, x1=1, y0=SUMMER_T, y1=SUMMER_T,
            line=dict(color="rgba(220, 38, 38, 0.55)", width=1.8, dash="dash"),
            layer="above",
        )
        fig.add_annotation(
            xref="paper", yref="y2", x=1.01, y=WINTER_T,
            text=f"HDD {WINTER_T:.0f}℃", showarrow=False,
            font=dict(size=10, color="rgba(37, 99, 235, 0.85)", family="sans-serif"),
            xanchor="left", yanchor="bottom",
        )
        fig.add_annotation(
            xref="paper", yref="y2", x=1.01, y=SUMMER_T,
            text=f"CDD {SUMMER_T:.0f}℃", showarrow=False,
            font=dict(size=10, color="rgba(220, 38, 38, 0.85)", family="sans-serif"),
            xanchor="left", yanchor="bottom",
        )
        mid_temp = (WINTER_T + SUMMER_T) / 2
        fig.add_annotation(
            xref="paper", yref="y2", x=0.5, y=mid_temp,
            text="⚠ 예측 불확실 구간",
            showarrow=False,
            font=dict(size=11, color="rgba(180, 130, 20, 0.7)", family="sans-serif"),
            bgcolor="rgba(255, 255, 255, 0.6)",
            borderpad=3,
        )

    st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))


def render_r2_mae_card(col, label, r2, mae, delta_r2=None):
    delta_html = ""
    if delta_r2 is not None:
        color = "#16a34a" if delta_r2 >= 0 else "#dc2626"
        arrow = "↑" if delta_r2 >= 0 else "↓"
        sign = "+" if delta_r2 >= 0 else ""
        delta_html = (f'<span style="font-size:0.82rem;color:{color};margin-left:0.4rem;">'
                      f'{arrow} {sign}{delta_r2:.4f}</span>')
    col.markdown(f"""
<div style="font-size:0.8rem;color:#666;margin-bottom:2px;">{label}</div>
<div style="font-size:1.9rem;font-weight:700;color:#1f2937;line-height:1.2;">
  {r2:.4f}{delta_html}
</div>
<div style="margin-top:4px;">
  <span style="font-size:1.4rem;font-weight:700;color:#166534;background-color:#dcfce7;
               padding:0.1em 0.5em;border-radius:0.4em;">MAE {mae:,.0f}</span>
</div>
""", unsafe_allow_html=True)


SALES_SHEET_URL = "https://docs.google.com/spreadsheets/d/1-8RIPIkjnVXxoh5QJs6598nnHkWOGmrO655jr3b3g04/export?format=csv&gid=0"
PLAN_SHEET_URL = "https://docs.google.com/spreadsheets/d/1zu2R21_P6z6yCeWz7yX1K6IYhj541hcr3IvCAaHLEQ8/export?format=csv&gid=0"

WINTER_T = 18.0
SUMMER_T = 26.0

@st.cache_data
def load_daily_temp_for_cooling():
    sheet_url = "https://docs.google.com/spreadsheets/d/13HrIz6OytYDykXeXzXJ02I6XbaKin1YaKBoO2kBd6Bs/export?format=csv&gid=0"
    try:
        df = pd.read_csv(sheet_url)
    except Exception as e:
        st.error(f"❌ 일별기온 구글시트 로드 오류: {e}")
        st.stop()

    col_list = df.columns.tolist()
    date_cols = [c for c in col_list if '날짜' in c or 'date' in c.lower() or 'Date' in c]
    DATE_COL = date_cols[0] if date_cols else col_list[0]
    temp_cols = [c for c in col_list if '평균기온' in c] or \
                [c for c in col_list if '기온' in c or 'temp' in c.lower()]
    TEMP_COL = temp_cols[0] if temp_cols else col_list[1]

    df['Date'] = pd.to_datetime(df[DATE_COL], errors='coerce')
    df = df.dropna(subset=['Date'])
    df['Year']  = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day']   = df['Date'].dt.day
    df[TEMP_COL] = pd.to_numeric(df[TEMP_COL], errors='coerce')
    df = df.dropna(subset=[TEMP_COL])
    return df[['Date', 'Year', 'Month', 'Day', TEMP_COL]].rename(columns={TEMP_COL: 'Avg_Temp'})


def compute_meter_reading_temp(daily_df):
    rows = []
    for (y, m), _ in daily_df.groupby(['Year', 'Month']):
        cur_half = daily_df[(daily_df['Year'] == y) & (daily_df['Month'] == m) &
                             (daily_df['Day'] <= 15)]['Avg_Temp']
        py, pm = (y - 1, 12) if m == 1 else (y, m - 1)
        prev_half = daily_df[(daily_df['Year'] == py) & (daily_df['Month'] == pm) &
                              (daily_df['Day'] >= 16)]['Avg_Temp']
        combined = pd.concat([prev_half, cur_half]).dropna()
        if len(combined) >= 5:
            rows.append({'Year': int(y), 'Month': int(m), '검침기온': combined.mean()})
    return pd.DataFrame(rows)


@st.cache_data
def load_cooling_sales():
    try:
        df = pd.read_csv(SALES_SHEET_URL)
    except Exception as e:
        st.error(f"❌ 판매량 구글시트 로드 오류: {e}")
        st.stop()

    col_list = df.columns.tolist()
    cooling_col = None
    for c in col_list:
        if '냉방' in c:
            cooling_col = c; break
    if cooling_col is None:
        st.error("판매량 시트에서 '냉방용' 컬럼을 찾을 수 없습니다.")
        st.stop()

    year_col  = '연' if '연' in col_list else ('Year' if 'Year' in col_list else col_list[1])
    month_col = '월' if '월' in col_list else ('Month' if 'Month' in col_list else col_list[2])

    out = df.rename(columns={year_col: 'Year', month_col: 'Month'})[['Year', 'Month', cooling_col]].copy()
    out[cooling_col] = pd.to_numeric(
        out[cooling_col].astype(str).str.replace(r'[^\d.\-]', '', regex=True), errors='coerce')
    out['Year']  = pd.to_numeric(out['Year'], errors='coerce')
    out['Month'] = pd.to_numeric(out['Month'], errors='coerce')
    out = out.dropna(subset=['Year', 'Month', cooling_col])
    out['Year']  = out['Year'].astype(int)
    out['Month'] = out['Month'].astype(int)
    out = out[out[cooling_col] > 0].reset_index(drop=True)
    return out.rename(columns={cooling_col: '판매량_실적'})


@st.cache_data
def load_cooling_plan():
    try:
        df = pd.read_csv(PLAN_SHEET_URL)
    except Exception as e:
        st.sidebar.warning(f"⚠️ 판매량 계획 시트 로드 실패: {e} (계획 비교 생략)")
        return None

    col_list = df.columns.tolist()
    plan_col = None
    for c in col_list:
        if '냉방' in c:
            plan_col = c; break
    if plan_col is None:
        st.sidebar.warning("판매량 계획 시트에서 '냉방용' 컬럼을 찾을 수 없어 계획 비교를 생략합니다.")
        return None

    year_col  = '연' if '연' in col_list else ('Year' if 'Year' in col_list else col_list[1])
    month_col = '월' if '월' in col_list else ('Month' if 'Month' in col_list else col_list[2])

    out = df.rename(columns={year_col: 'Year', month_col: 'Month'})[['Year', 'Month', plan_col]].copy()
    out[plan_col] = pd.to_numeric(
        out[plan_col].astype(str).str.replace(r'[^\d.\-]', '', regex=True), errors='coerce')
    out['Year']  = pd.to_numeric(out['Year'], errors='coerce')
    out['Month'] = pd.to_numeric(out['Month'], errors='coerce')
    out = out.dropna(subset=['Year', 'Month', plan_col])
    out['Year']  = out['Year'].astype(int)
    out['Month'] = out['Month'].astype(int)
    return out.rename(columns={plan_col: '판매량_계획'})


def fit_piecewise_seasonal_models(train_df, x_col='검침기온', y_col='판매량_실적', degree=3):
    winter_data = train_df[train_df[x_col] <= WINTER_T]
    summer_data = train_df[train_df[x_col] >= SUMMER_T]

    models = {'winter': None, 'summer': None}
    min_pts = degree + 1
    if len(winter_data) >= min_pts:
        mw = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())
        mw.fit(winter_data[[x_col]], winter_data[y_col])
        models['winter'] = mw
    if len(summer_data) >= min_pts:
        ms = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())
        ms.fit(summer_data[[x_col]], summer_data[y_col])
        models['summer'] = ms
    return models, winter_data, summer_data


def predict_piecewise_seasonal(models, x_values):
    x_arr = np.asarray(x_values, dtype=float)
    mw, ms = models.get('winter'), models.get('summer')
    w_at_boundary = float(mw.predict([[WINTER_T]])[0]) if mw is not None else None
    s_at_boundary = float(ms.predict([[SUMMER_T]])[0]) if ms is not None else None

    preds = np.full_like(x_arr, np.nan, dtype=float)
    for i, x in enumerate(x_arr):
        if np.isnan(x):
            continue
        if x <= WINTER_T:
            preds[i] = float(mw.predict([[x]])[0]) if mw is not None else np.nan
        elif x >= SUMMER_T:
            preds[i] = float(ms.predict([[x]])[0]) if ms is not None else np.nan
        else:
            if w_at_boundary is not None and s_at_boundary is not None:
                frac = (x - WINTER_T) / (SUMMER_T - WINTER_T)
                preds[i] = w_at_boundary * (1 - frac) + s_at_boundary * frac
            elif w_at_boundary is not None:
                preds[i] = w_at_boundary
            elif s_at_boundary is not None:
                preds[i] = s_at_boundary
    return preds


def poly_eq_str(coefs, intercept):
    n = len(coefs)
    parts = []
    for power in range(n, 0, -1):
        c = coefs[power - 1]
        parts.append(f"{c:+.2f}x^{power}" if power > 1 else f"{c:+.2f}x")
    parts.append(f"{intercept:+.0f}")
    eq = " ".join(parts)
    if eq.startswith("+"):
        eq = eq[1:]
    return f"y = {eq}"


def _dynamic_fmt(df, x_col):
    fmt = {}
    for c in df.columns:
        if c == x_col:
            continue
        if '오차율' in c or 'MAPE' in c:
            fmt[c] = "{:.1f}%"
        elif '기온' in c:
            fmt[c] = "{:.1f}℃"
        else:
            fmt[c] = "{:,.0f}"
    return fmt


def _apply_mae_toggle(df, x_col, use_abs):
    if not use_abs:
        return df
    out = df.copy()
    rename_map = {}
    for c in out.columns:
        if c == x_col:
            continue
        if '차이' in c:
            out[c] = out[c].abs()
            rename_map[c] = c.replace('차이', 'MAE')
        elif '오차율' in c:
            out[c] = out[c].abs()
            rename_map[c] = c.replace('오차율(%)', 'MAPE(%)')
    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def _ensure_baseline_cols(selected, target_col, plan_col='판매량_계획', has_plan=False):
    others = [c for c in selected if c not in (plan_col, target_col)]
    result = [plan_col] if has_plan else []
    result.append(target_col)
    result += others
    return result


_DIFF_TABLE_CSS = """
<style>
.difftbl-wrap { overflow-x:auto; border:1px solid #e2e8f0; border-radius:6px; margin-bottom:0.8rem; }
.difftbl { border-collapse:collapse; font-size:0.82rem;
           font-family:'Segoe UI','Noto Sans KR',sans-serif; }
.difftbl th {
    background:#f8fafc; color:#334155; padding:6px 10px; text-align:center;
    border:1px solid #e2e8f0; font-weight:600; white-space:normal;
    word-break:keep-all; min-width:120px; max-width:150px; line-height:1.3;
}
.difftbl td { padding:5px 10px; text-align:right; border:1px solid #eef1f5; white-space:nowrap; }
.difftbl th.difftbl-x, .difftbl td.difftbl-x { background:#eef2f7 !important; font-weight:600; }
.difftbl td.difftbl-x { text-align:center; }
.difftbl th.difftbl-target, .difftbl td.difftbl-target { background:#dbeafe !important; font-weight:600; }
.difftbl tr:hover td { background:#f8fafc; }
</style>
"""


def _fmt_diff_value(col, val):
    if val is None or val == "" or (isinstance(val, float) and pd.isna(val)):
        return "-"
    if '오차율' in col or 'MAPE' in col:
        return f"{val:.1f}%"
    if '\n기온' in col or col in ('월평균기온', '예상기온', '검침기온', '실제기온', '기온'):
        return f"{val:.1f}℃"
    try:
        return f"{val:,.0f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_x_value(val):
    if isinstance(val, float) and val == int(val):
        return str(int(val))
    return str(val)


def render_html_diff_table(df, x_col, target_col=None):
    cols = list(df.columns)

    def _cls(c):
        if c == x_col:
            return ' class="difftbl-x"'
        if target_col and c == target_col:
            return ' class="difftbl-target"'
        return ""

    hdr = "".join(f"<th{_cls(c)}>{c.replace(chr(10), '<br>')}</th>" for c in cols)
    body = ""
    for _, row in df.iterrows():
        cells = "".join(
            f"<td{_cls(c)}>{_fmt_x_value(row[c]) if c == x_col else _fmt_diff_value(c, row[c])}</td>" for c in cols)
        body += f"<tr>{cells}</tr>"

    st.markdown(f"""{_DIFF_TABLE_CSS}
<div class="difftbl-wrap">
<table class="difftbl">
<thead><tr>{hdr}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>""", unsafe_allow_html=True)


def _render_temp_table(df, x_col):
    """기온 전용 테이블 — 월 컬럼을 소수점 1자리로 표시."""
    cols = list(df.columns)

    def _cls(c):
        if c == x_col:
            return ' class="difftbl-x"'
        return ""

    def _fmt_temp(c, val):
        if c == x_col:
            return _fmt_x_value(val)
        if val is None or val == "" or (isinstance(val, float) and pd.isna(val)):
            return "-"
        try:
            return f"{float(val):.1f}"
        except (TypeError, ValueError):
            return str(val)

    hdr = "".join(f"<th{_cls(c)}>{c}</th>" for c in cols)
    body = ""
    for _, row in df.iterrows():
        cells = "".join(
            f"<td{_cls(c)}>{_fmt_temp(c, row[c])}</td>" for c in cols)
        body += f"<tr>{cells}</tr>"

    st.markdown(f"""{_DIFF_TABLE_CSS}
<div class="difftbl-wrap">
<table class="difftbl">
<thead><tr>{hdr}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>""", unsafe_allow_html=True)


def render_diff_table(df, x_col, target_col=None, key_prefix="tbl", show_mae=True):
    if show_mae:
        use_mae = st.checkbox("📌 차이를 절대값(MAE)으로 표시", key=f"{key_prefix}_mae_toggle")
        disp = _apply_mae_toggle(df, x_col, use_mae)
    else:
        disp = df
    render_html_diff_table(disp, x_col, target_col=target_col)


def render_yearly_diff_table(monthly_raw_df, target_col, selected_cols, key_prefix="tbl", target_label=None, show_mae=True):
    use_mae = False
    if show_mae:
        use_mae = st.checkbox("📌 차이를 절대값(MAE)으로 표시 — 월별 오차를 먼저 절대값화한 뒤 연평균",
                              key=f"{key_prefix}_mae_toggle")

    tmp = monthly_raw_df.copy()
    if 'Year' not in tmp.columns:
        tmp['Year'] = tmp['Year_Month'].str[:4].astype(int)

    cols = [c for c in selected_cols if c in tmp.columns]
    has_target = target_col in cols
    label = target_label or SERIES_LABELS.get(target_col, target_col)

    yearly_raw = tmp.groupby('Year')[cols].sum().reset_index()

    monthly_diff, monthly_pct = {}, {}
    if has_target:
        for c in cols:
            if c == target_col:
                continue
            monthly_diff[c] = tmp[c] - tmp[target_col]
            with np.errstate(divide='ignore', invalid='ignore'):
                monthly_pct[c] = np.where(tmp[c] != 0, (tmp[target_col] / tmp[c] - 1) * 100, np.nan)

    out = pd.DataFrame({'Year': yearly_raw['Year']})
    pending, target_seen = [], False

    def add_diff(c):
        if use_mae:
            out[f'{c}\n{label}대비MAE'] = pd.Series(monthly_diff[c], index=tmp.index).abs() \
                .groupby(tmp['Year']).mean().values
            out[f'{c}\n{label}대비MAPE(%)'] = pd.Series(monthly_pct[c], index=tmp.index).abs() \
                .groupby(tmp['Year']).mean().values
        else:
            diff_val = yearly_raw[c] - yearly_raw[target_col]
            out[f'{c}\n{label}대비차이'] = diff_val
            with np.errstate(divide='ignore', invalid='ignore'):
                out[f'{c}\n{label}대비오차율(%)'] = np.where(
                    yearly_raw[c] != 0, (yearly_raw[target_col] / yearly_raw[c] - 1) * 100, np.nan)

    for c in cols:
        out[c] = yearly_raw[c]
        if c == target_col:
            target_seen = True
            for pc in pending:
                add_diff(pc)
            continue
        if not has_target:
            continue
        if not target_seen:
            pending.append(c)
        else:
            add_diff(c)

    # 컬럼명을 SERIES_LABELS로 치환 (예측_판매량_v1 → 기존 단일 3차식 등)
    rename_map = {}
    for col_name in out.columns:
        new_name = col_name
        for raw_key, nice_label in SERIES_LABELS.items():
            if raw_key in new_name:
                new_name = new_name.replace(raw_key, nice_label)
        if new_name != col_name:
            rename_map[col_name] = new_name
    out_display = out.rename(columns=rename_map)
    target_display = SERIES_LABELS.get(target_col, target_col)
    render_html_diff_table(out_display, 'Year', target_col=target_display if target_display in out_display.columns else None)
    return out


def _build_diff_table(df, x_col, target_col, selected_cols, target_label=None):
    cols = [c for c in selected_cols if c in df.columns]
    has_target = target_col in cols
    label = target_label or SERIES_LABELS.get(target_col, target_col)

    out = pd.DataFrame({x_col: df[x_col]})
    pending_before_target = []
    target_seen = False

    def _add_diff(colname):
        out[f'{colname}\n{label}대비차이'] = df[colname] - df[target_col]
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f'{colname}\n{label}대비오차율(%)'] = np.where(
                df[colname] != 0, (df[target_col] / df[colname] - 1) * 100, np.nan)

    for c in cols:
        out[c] = df[c]
        if c == target_col:
            target_seen = True
            for pc in pending_before_target:
                _add_diff(pc)
            continue
        if not has_target:
            continue
        if not target_seen:
            pending_before_target.append(c)
        else:
            _add_diff(c)
    # 컬럼명을 SERIES_LABELS로 치환
    rename_map = {}
    for col_name in out.columns:
        new_name = col_name
        for raw_key, nice_label in SERIES_LABELS.items():
            if raw_key in new_name:
                new_name = new_name.replace(raw_key, nice_label)
        if new_name != col_name:
            rename_map[col_name] = new_name
    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def render_cooling_analysis():
    st.header("🧊 냉방용 사용량 분석 심화ver")
    st.markdown("- 전월16일부터 당월15일까지의 실제기온 평균 적용 (세 가지 모델 모두 공통)")

    with st.spinner("냉방용 데이터를 불러오는 중입니다..."):
        daily_temp_df = load_daily_temp_for_cooling()
        meter_temp_df = compute_meter_reading_temp(daily_temp_df)
        sales_df = load_cooling_sales()
        plan_df = load_cooling_plan()
        merged_cool = pd.merge(meter_temp_df, sales_df, on=['Year', 'Month'], how='inner')
        # GJ → MJ 변환 (×1000)
        merged_cool['판매량_실적'] = merged_cool['판매량_실적'] * 1000
        if plan_df is not None and '판매량_계획' in plan_df.columns:
            plan_df['판매량_계획'] = plan_df['판매량_계획'] * 1000
        merged_cool['Year_Month'] = merged_cool.apply(
            lambda r: f"{int(r['Year'])}-{int(r['Month']):02d}", axis=1)

    if merged_cool.empty:
        st.warning("실제기온과 판매량 데이터의 겹치는 기간이 없습니다.")
        st.stop()

    TARGET = '판매량_실적'
    all_years_cool = sorted(merged_cool['Year'].unique())

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🧊 냉방용 분석 설정**")
    train_years_c = st.sidebar.multiselect(
        "1. AI 학습 연도 선택 (냉방용)", options=all_years_cool,
        default=default_train_years(all_years_cool), key="cool_train_years")
    eval_years_c = st.sidebar.multiselect(
        "2. 과거 적합도 검증 연도 (냉방용)", options=all_years_cool,
        default=all_years_cool[-2:], key="cool_eval_years")
    max_year_c = int(merged_cool['Year'].max())
    future_year_options_c = list(range(max_year_c, max_year_c + 6))
    future_years_c = st.sidebar.multiselect(
        "3. 미래 시나리오 추정 연도 (냉방용)",
        options=future_year_options_c,
        default=[max_year_c + 1], key="cool_future_years")
    y_years_c = st.sidebar.slider(
        "4. 미래 예측기온 추정 기준 (최근 Y년 평균, 냉방용)",
        min_value=1, max_value=10, value=3, step=1, key="cool_y_years")

    if not train_years_c or not eval_years_c:
        st.warning("👈 좌측 패널에서 냉방용 학습/검증 연도를 선택해주세요.")
        st.stop()

    train_df_c = merged_cool[merged_cool['Year'].isin(train_years_c)]
    x_train_c = train_df_c[['검침기온']]
    y_train_c = train_df_c[TARGET]

    model_base = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), LinearRegression())
    model_base.fit(x_train_c, y_train_c)
    cb = model_base.named_steps['linearregression'].coef_
    ib = model_base.named_steps['linearregression'].intercept_

    models_cubic, winter_data_c3, summer_data_c3 = fit_piecewise_seasonal_models(
        train_df_c, x_col='검침기온', y_col=TARGET, degree=3)
    has_cubic_split_eq = models_cubic['winter'] is not None and models_cubic['summer'] is not None
    if has_cubic_split_eq:
        cw3 = models_cubic['winter'].named_steps['linearregression'].coef_
        iw3 = models_cubic['winter'].named_steps['linearregression'].intercept_
        cs3 = models_cubic['summer'].named_steps['linearregression'].coef_
        is3 = models_cubic['summer'].named_steps['linearregression'].intercept_

    st.markdown("---")
    item2_eq = ""
    if has_cubic_split_eq:
        item2_eq = f"동절기: ${poly_eq_str(cw3, iw3)}$  \n하절기: ${poly_eq_str(cs3, is3)}$"
    st.markdown(f"""
**1. 일반적인 3차 다항식 적용**
(여름, 겨울철 패턴 학습시 과대예측 발생 가능)
${poly_eq_str(cb, ib)}$

**2. 동절기/하절기 분리 (HDD {WINTER_T:.0f}℃ / CDD {SUMMER_T:.0f}℃ 기준온도 참고)**
{item2_eq}

**3. 추가 모델 (2차식)**
하절기는 학습 표본이 적어, 3차식 계수 불안정
""")

    models_final, winter_data_f, summer_data_f = fit_piecewise_seasonal_models(
        train_df_c, x_col='검침기온', y_col=TARGET, degree=2)

    if models_final['winter'] is None or models_final['summer'] is None:
        st.warning(
            f"동절기(≤{WINTER_T:.0f}℃, n={len(winter_data_f)}) 또는 "
            f"하절기(≥{SUMMER_T:.0f}℃, n={len(summer_data_f)}) 학습 데이터가 3건 미만이라 "
            "모델을 만들 수 없습니다. 학습 연도를 늘려주세요."
        )
        st.stop()

    cw = models_final['winter'].named_steps['linearregression'].coef_
    iw = models_final['winter'].named_steps['linearregression'].intercept_
    cs = models_final['summer'].named_steps['linearregression'].coef_
    isu = models_final['summer'].named_steps['linearregression'].intercept_
    r2_w = r2_score(winter_data_f[TARGET], models_final['winter'].predict(winter_data_f[['검침기온']]))
    r2_s = r2_score(summer_data_f[TARGET], models_final['summer'].predict(summer_data_f[['검침기온']]))

    col_w, col_s = st.columns(2)
    with col_w:
        st.info(f"""
**❄️ 동절기 모델 (실제기온 ≤ {WINTER_T:.0f}℃, n={len(winter_data_f)}, 2차식)**

학습 R² = {r2_w * 100:.2f}%

${poly_eq_str(cw, iw)}$
""")
    with col_s:
        st.info(f"""
**☀️ 하절기 모델 (실제기온 ≥ {SUMMER_T:.0f}℃, n={len(summer_data_f)}, 2차식)**

학습 R² = {r2_s * 100:.2f}%

${poly_eq_str(cs, isu)}$
""")
    st.caption(f"※ {WINTER_T:.0f}℃부터 {SUMMER_T:.0f}℃ 사이 구간은 두 모델의 경계값을 선형보간하여 연결(중복계상 방지) "
               f"· 기온 소스: 구글시트 일별 기온 → 검침기간(전월16일부터 당월15일까지) 평균 · 판매량 소스: 판매량 실적 시트 — 냉방용")

    with st.expander("🔎 실제기온 ↔ 냉방용 판매량 산점도 (학습 데이터)"):
        st.scatter_chart(train_df_c.rename(columns={'검침기온': '실제기온'}), x='실제기온', y=TARGET, height=380)

    # ═══ 과거 적합도 검증 ═══
    st.subheader("📊 과거 모델 적합도 검증 (냉방용, 단위: MJ)")
    eval_df_c = merged_cool[merged_cool['Year'].isin(eval_years_c)].copy()
    eval_df_c['예측_판매량_v1'] = model_base.predict(eval_df_c[['검침기온']])
    eval_df_c['예측_판매량_v3'] = predict_piecewise_seasonal(models_final, eval_df_c['검침기온'].values)

    has_plan_eval = False
    if plan_df is not None:
        eval_df_c = eval_df_c.merge(plan_df, on=['Year', 'Month'], how='left')
        has_plan_eval = eval_df_c['판매량_계획'].notna().any()

    valid_eval = eval_df_c['예측_판매량_v3'].notna()
    r2_base_eval = r2_score(eval_df_c.loc[valid_eval, TARGET], eval_df_c.loc[valid_eval, '예측_판매량_v1'])
    mae_base_eval = np.mean(np.abs(eval_df_c.loc[valid_eval, '예측_판매량_v1'] - eval_df_c.loc[valid_eval, TARGET]))
    r2_final_eval = r2_score(eval_df_c.loc[valid_eval, TARGET], eval_df_c.loc[valid_eval, '예측_판매량_v3'])
    mae_final_eval = np.mean(np.abs(eval_df_c.loc[valid_eval, '예측_판매량_v3'] - eval_df_c.loc[valid_eval, TARGET]))

    has_cubic_split = models_cubic['winter'] is not None and models_cubic['summer'] is not None
    if has_cubic_split:
        eval_df_c['예측_판매량_v2'] = predict_piecewise_seasonal(models_cubic, eval_df_c['검침기온'].values)
        r2_cubic_eval = r2_score(eval_df_c.loc[valid_eval, TARGET], eval_df_c.loc[valid_eval, '예측_판매량_v2'])
        mae_cubic_eval = np.mean(np.abs(eval_df_c.loc[valid_eval, '예측_판매량_v2'] - eval_df_c.loc[valid_eval, TARGET]))

    if has_plan_eval:
        valid_plan_eval = valid_eval & eval_df_c['판매량_계획'].notna()
        r2_plan_eval = r2_score(eval_df_c.loc[valid_plan_eval, TARGET], eval_df_c.loc[valid_plan_eval, '판매량_계획'])
        mae_plan_eval = np.mean(np.abs(eval_df_c.loc[valid_plan_eval, '판매량_계획'] - eval_df_c.loc[valid_plan_eval, TARGET]))

    monthly_eval_c = eval_df_c[['Year_Month', 'Year', 'Month', TARGET, '예측_판매량_v1', '예측_판매량_v3', '검침기온']].copy()
    if has_cubic_split:
        monthly_eval_c['예측_판매량_v2'] = eval_df_c['예측_판매량_v2']
    if has_plan_eval:
        monthly_eval_c['판매량_계획'] = eval_df_c['판매량_계획']

    all_series_eval = (['판매량_계획'] if has_plan_eval else []) + [TARGET, '예측_판매량_v1'] \
        + (['예측_판매량_v2'] if has_cubic_split else []) + ['예측_판매량_v3']

    metrics = []
    if has_plan_eval:
        metrics.append({"key": "plan", "label": "기존 계획(판매량_계획)", "r2": r2_plan_eval,
                        "mae": mae_plan_eval, "delta": None})
    metrics.append({"key": "base", "label": "기존 단일 3차식", "r2": r2_base_eval,
                    "mae": mae_base_eval, "delta": None})
    if has_cubic_split:
        metrics.append({"key": "cubic", "label": "분리·3차식 (참고)", "r2": r2_cubic_eval,
                        "mae": mae_cubic_eval, "delta": r2_cubic_eval - r2_base_eval})
    metrics.append({"key": "final", "label": "분리·2차식", "r2": r2_final_eval,
                    "mae": mae_final_eval, "delta": r2_final_eval - r2_base_eval})

    best_i = min(range(len(metrics)), key=lambda i: metrics[i]["mae"])
    mcols = st.columns(len(metrics))
    for i, m in enumerate(metrics):
        label = f'✅ {m["label"]}' if i == best_i else m["label"]
        render_r2_mae_card(mcols[i], label, m["r2"], m["mae"], delta_r2=m["delta"])

    show_temp_eval = st.checkbox("🌡️ 실제기온(전월16일부터 당월15일까지) 표시", key="eval_show_temp")
    render_line_chart(monthly_eval_c, 'Year_Month', all_series_eval, height=420,
                      secondary_col='검침기온' if show_temp_eval else None,
                      secondary_name='실제기온(℃)',
                      show_hdd_cdd=show_temp_eval)

    st.markdown("**📌 표에 표시할 항목 선택** (아래 연도별·월별 표에만 반영됩니다)")
    selected_eval = st.multiselect(
        "표시할 시리즈", options=all_series_eval, default=all_series_eval,
        format_func=lambda c: SERIES_LABELS.get(c, c), key="eval_series_select")
    if not selected_eval:
        st.info("표시할 항목을 1개 이상 선택해주세요. 우선 전체 항목을 표시합니다.")
        selected_eval = all_series_eval

    table_series_eval = _ensure_baseline_cols(selected_eval, TARGET, has_plan=has_plan_eval)

    st.markdown("**📆 연도별 실적 대비 차이 요약**")
    yearly_table_eval = render_yearly_diff_table(monthly_eval_c, TARGET, table_series_eval, key_prefix="eval_yearly")

    monthly_table_eval = _build_diff_table(monthly_eval_c, 'Year_Month', TARGET, table_series_eval)
    eval_target_display = SERIES_LABELS.get(TARGET, TARGET)
    st.markdown("**🗂️ 월별 상세 비교**")
    render_diff_table(monthly_table_eval, 'Year_Month',
                      target_col=eval_target_display if eval_target_display in monthly_table_eval.columns else TARGET,
                      key_prefix="eval_monthly")

    dl_eval1, dl_eval2 = st.columns(2)
    eval_info = f"# 학습연도: {', '.join(str(y) for y in sorted(train_years_c))}\n# 검증연도: {', '.join(str(y) for y in sorted(eval_years_c))}\n"
    with dl_eval1:
        csv_yearly_eval = (eval_info + yearly_table_eval.to_csv(index=False)).encode('utf-8-sig')
        st.download_button("📥 연도별 요약 다운로드", data=csv_yearly_eval,
                           file_name="냉방용_연도별요약.csv", mime="text/csv", key="dl_eval_yearly")
    with dl_eval2:
        csv_monthly_eval = (eval_info + monthly_table_eval.to_csv(index=False)).encode('utf-8-sig')
        st.download_button("📥 월별 상세 다운로드", data=csv_monthly_eval,
                           file_name="냉방용_과거적합도_검증리포트.csv", mime="text/csv", key="dl_eval_monthly")

    # ═══ 미래 시나리오 ═══
    st.markdown("---")
    st.subheader("🔮 미래 냉방용 판매량 추정 시나리오 (단위: MJ)")

    if future_years_c:
        N_roll_c = y_years_c
        all_meter_years = sorted(meter_temp_df['Year'].unique())

        temp_pool_c = {}
        for _, row in meter_temp_df[['Year', 'Month', '검침기온']].iterrows():
            temp_pool_c[(int(row['Year']), int(row['Month']))] = row['검침기온']

        actual_meter_years_set = set(int(y) for y in meter_temp_df['Year'].unique())
        all_pool_years_c = set(actual_meter_years_set)

        future_rows = []
        for y in sorted(future_years_c):
            for m in range(1, 13):
                future_rows.append({'Year': y, 'Month': m, '검침기온': np.nan})
        future_df_c = pd.DataFrame(future_rows)

        for idx in future_df_c.index:
            key = (int(future_df_c.loc[idx, 'Year']), int(future_df_c.loc[idx, 'Month']))
            if key in temp_pool_c:
                future_df_c.loc[idx, '검침기온'] = temp_pool_c[key]

        actual_months_cool = {}
        for fy in sorted(future_years_c):
            filled = future_df_c[(future_df_c['Year'] == fy) & future_df_c['검침기온'].notna()]
            actual_months_cool[fy] = sorted(int(m) for m in filled['Month'])

        rolling_year_map_c = {}
        for fy in sorted(future_years_c):
            fy = int(fy)
            missing_mask = (future_df_c['Year'] == fy) & future_df_c['검침기온'].isna()
            if not missing_mask.any():
                for _, row in future_df_c[future_df_c['Year'] == fy].iterrows():
                    ym = (fy, int(row['Month']))
                    if ym not in temp_pool_c and pd.notna(row['검침기온']):
                        temp_pool_c[ym] = row['검침기온']
                all_pool_years_c.add(fy)
                rolling_year_map_c[fy] = []
                continue

            ideal = list(range(fy - N_roll_c, fy))
            used = [y for y in ideal if y in all_pool_years_c]
            if len(used) < N_roll_c:
                before = sorted([y for y in all_pool_years_c if y < fy])
                used = before[-N_roll_c:] if len(before) >= N_roll_c else (before if before else sorted(all_pool_years_c))
            if not used:
                used = sorted(all_pool_years_c)
            rolling_year_map_c[fy] = used

            month_temps = {}
            for m in range(1, 13):
                vals = [temp_pool_c[(y, m)] for y in used if (y, m) in temp_pool_c]
                if vals:
                    month_temps[m] = sum(vals) / len(vals)

            future_df_c.loc[missing_mask, '검침기온'] = \
                future_df_c.loc[missing_mask, 'Month'].map(month_temps)

            for _, row in future_df_c[future_df_c['Year'] == fy].iterrows():
                ym = (fy, int(row['Month']))
                if ym not in temp_pool_c and pd.notna(row['검침기온']):
                    temp_pool_c[ym] = row['검침기온']
            all_pool_years_c.add(fy)

        if future_df_c['검침기온'].isna().any():
            overall_cool = meter_temp_df.groupby('Month')['검침기온'].mean()
            miss_c = future_df_c['검침기온'].isna()
            future_df_c.loc[miss_c, '검침기온'] = future_df_c.loc[miss_c, 'Month'].map(overall_cool)
        if future_df_c['검침기온'].isna().any():
            future_df_c['검침기온'] = future_df_c['검침기온'].fillna(meter_temp_df['검침기온'].mean())

        future_df_c['예측_판매량_v1'] = model_base.predict(future_df_c[['검침기온']])
        future_df_c['예측_판매량_v3'] = predict_piecewise_seasonal(models_final, future_df_c['검침기온'].values)
        if has_cubic_split:
            future_df_c['예측_판매량_v2'] = predict_piecewise_seasonal(models_cubic, future_df_c['검침기온'].values)
        future_df_c['Year_Month'] = future_df_c.apply(
            lambda r: f"{int(r['Year'])}-{int(r['Month']):02d}", axis=1)

        future_df_c = pd.merge(future_df_c, sales_df, on=['Year', 'Month'], how='left')
        has_actual = TARGET in future_df_c.columns and future_df_c[TARGET].notna().any()

        has_plan_future = False
        if plan_df is not None:
            future_df_c = pd.merge(future_df_c, plan_df, on=['Year', 'Month'], how='left')
            has_plan_future = future_df_c['판매량_계획'].notna().any()

        cap_parts_c = []
        for fy in sorted(future_years_c):
            fy = int(fy)
            actual_ms = actual_months_cool.get(fy, [])
            n_actual = len(actual_ms)
            total_m = len(future_df_c[future_df_c['Year'] == fy])
            roll_yrs = rolling_year_map_c.get(fy, [])
            if n_actual == total_m:
                cap_parts_c.append(f"{fy}년: 실측기온")
            elif n_actual > 0 and roll_yrs:
                max_m = max(actual_ms)
                yr_labels = [f"{y}(추정)" if y not in actual_meter_years_set else str(y) for y in roll_yrs]
                cap_parts_c.append(f"{fy}년: 1~{max_m}월 실측, {max_m+1}~12월 {','.join(yr_labels)}년 평균")
            elif roll_yrs:
                yr_labels = [f"{y}(추정)" if y not in actual_meter_years_set else str(y) for y in roll_yrs]
                cap_parts_c.append(f"{fy}년→{','.join(yr_labels)}년 평균")
        st.caption(f"🌡️ 예측기온 산출 (롤링 {N_roll_c}년 평균): " + " | ".join(cap_parts_c))

        agg_cols_fut = (['판매량_계획'] if has_plan_future else []) + ([TARGET] if has_actual else []) \
            + ['예측_판매량_v1'] + (['예측_판매량_v2'] if has_cubic_split else []) + ['예측_판매량_v3']

        show_temp_fut = st.checkbox("🌡️ 예측기온(전월16일부터 당월15일까지) 표시", key="future_show_temp")
        render_line_chart(future_df_c, 'Year_Month', agg_cols_fut, height=420,
                          secondary_col='검침기온' if show_temp_fut else None,
                          secondary_name='예측기온(℃)',
                          show_hdd_cdd=show_temp_fut)

        st.markdown("**📌 표에 표시할 항목 선택** (아래 연도별·월별 표에만 반영됩니다)")
        selected_fut = st.multiselect(
            "표시할 시리즈", options=agg_cols_fut, default=agg_cols_fut,
            format_func=lambda c: SERIES_LABELS.get(c, c), key="future_series_select")
        if not selected_fut:
            st.info("표시할 항목을 1개 이상 선택해주세요. 우선 전체 항목을 표시합니다.")
            selected_fut = agg_cols_fut

        future_target_col = TARGET if has_actual else '예측_판매량_v3'
        table_series_fut = _ensure_baseline_cols(selected_fut, future_target_col, has_plan=has_plan_future)

        st.markdown("**📆 연도별 시나리오 합산**")
        yearly_future_c = render_yearly_diff_table(
            future_df_c, future_target_col, table_series_fut, key_prefix="future_yearly")

        monthly_future_diff = _build_diff_table(future_df_c, 'Year_Month', future_target_col, table_series_fut)
        monthly_future_diff = monthly_future_diff.merge(
            future_df_c[['Year_Month', '검침기온']], on='Year_Month', how='left')
        cols_order = ['Year_Month', '검침기온'] + [c for c in monthly_future_diff.columns
                                                  if c not in ('Year_Month', '검침기온')]
        disp_future = monthly_future_diff[cols_order].rename(columns={'검침기온': '예측기온'})
        future_target_display = SERIES_LABELS.get(future_target_col, future_target_col)
        st.markdown("**🗂️ 월별 시나리오**")
        render_diff_table(disp_future, 'Year_Month',
                          target_col=future_target_display if future_target_display in disp_future.columns else None,
                          key_prefix="future_monthly")

        # 다운로드 CSV — 상단에 학습연도, 미래기온추정 연도 정보 추가
        info_line1 = f"# 학습연도: {', '.join(str(y) for y in sorted(train_years_c))}"
        info_line2 = f"# 미래기온추정 연도: {', '.join(str(y) for y in sorted(future_years_c))}"
        info_line3 = f"# 미래 예측기온 추정 기준: 최근 {y_years_c}년 평균"
        csv_header = info_line1 + "\n" + info_line2 + "\n" + info_line3 + "\n"
        csv_future_c = (csv_header + disp_future.to_csv(index=False)).encode('utf-8-sig')
        st.download_button("📥 냉방용 미래 시나리오 다운로드", data=csv_future_c,
                           file_name="냉방용_미래시나리오.csv", mime="text/csv")

        # ═══ 공급량 변환 (판매량 → 공급량) ═══
        st.markdown("---")
        st.subheader("📦 공급량 변환 (판매량 → 공급량, 단위: MJ)")
        st.markdown("""
        <div style="background:#eef6ff;padding:12px 16px;border-radius:8px;border-left:4px solid #3b82f6;margin-bottom:16px;font-size:0.92em;">
        예측된 냉방용 <b>판매량(MJ)</b>을 빌링팀 비율표를 적용하여 <b>공급량(MJ)</b>으로 역산합니다.<br>
        • 반영비율(104행) + 섹션2 월별 비율(left/right)을 모두 반영합니다.<br>
        • 비율표 구조상 정확한 역산이 불가능하여, <b>최적 근사치(±오차%)</b>를 산출합니다.
        </div>
        """, unsafe_allow_html=True)

        # ── 기본 비율표 (하드코딩) ──
        _default_ratio104 = [0.952, 0.999, 1.035, 1.058, 1.059, 1.052,
                             1.046, 1.051, 1.027, 1.052, 1.011, 1.005]
        _default_left     = [0.467, 0.619, 0.603, 0.542, 0.305, 0.436,
                             0.465, 0.489, 0.565, 0.631, 0.375, 0.469]
        _default_right    = [0.533, 0.381, 0.397, 0.458, 0.618, 0.564,
                             0.535, 0.511, 0.435, 0.369, 0.625, 0.531]

        # session_state에 저장된 업로드 비율이 있으면 사용
        if 'supply_ratio104' not in st.session_state:
            st.session_state['supply_ratio104'] = list(_default_ratio104)
        if 'supply_left' not in st.session_state:
            st.session_state['supply_left'] = list(_default_left)
        if 'supply_right' not in st.session_state:
            st.session_state['supply_right'] = list(_default_right)

        # 현재 적용 중인 비율표 표시 (스프레드시트 형태)
        with st.expander("📋 현재 적용 중인 비율표 (클릭하여 확인/변경)", expanded=False):
            _month_cols = [f"{m}월" for m in range(1, 13)]

            # 1) 반영비율 (104행)
            st.markdown("**1) 공급량-가스공사제출 판매량 비율 (104행)**")
            ratio104_row = {c: f"{v*100:.1f}%" for c, v in zip(_month_cols, st.session_state['supply_ratio104'])}
            ratio104_df = pd.DataFrame([ratio104_row], index=['반영비율'])
            st.dataframe(ratio104_df, use_container_width=True)

            # 2) 월별 공급량-판매량 비율 (냉난방공조용)
            st.markdown("**2) 월별 공급량-판매량 비율 — 냉난방공조용 (115행/130행)**")
            # 스프레드시트 형식: 공급량(M) / 판매량(M+1) 쌍
            header_pairs = []
            left_vals = {}
            right_vals = {}
            for m in range(12):
                m_next = (m + 1) % 12
                col_supply = f"공급량 {m+1}월"
                col_sales  = f"판매량 {m_next+1}월"
                header_pairs.extend([col_supply, col_sales])
                left_vals[col_supply] = f"{st.session_state['supply_left'][m]*100:.1f}%"
                right_vals[col_sales] = f"{st.session_state['supply_right'][m]*100:.1f}%"
                left_vals[col_sales] = ""
                right_vals[col_supply] = ""

            # 간결한 형태: Left/Right를 월별로 나란히 표시
            lr_data = {}
            for m in range(12):
                lr_data[f"{m+1}월 Left"] = f"{st.session_state['supply_left'][m]*100:.1f}%"
                lr_data[f"{m+1}월 Right"] = f"{st.session_state['supply_right'][m]*100:.1f}%"
            lr_df = pd.DataFrame([lr_data], index=['냉난방공조용'])
            st.dataframe(lr_df, use_container_width=True)

            # 비율표 업로드
            st.markdown("""
            <div style="background:#fff8e1;padding:10px 14px;border-radius:6px;border-left:4px solid #f59e0b;margin:8px 0;font-size:0.88em;">
            비율이 변경되면 아래에서 CSV 파일을 업로드하세요.<br>
            CSV 형식: <code>월, 반영비율, Left, Right</code> (12행, 헤더 포함)<br>
            예) <code>1, 0.952, 0.467, 0.533</code>
            </div>
            """, unsafe_allow_html=True)

            # 현재 비율표 다운로드 (템플릿 겸용)
            tmpl_df = pd.DataFrame({
                '월': list(range(1, 13)),
                '반영비율': st.session_state['supply_ratio104'],
                'Left': st.session_state['supply_left'],
                'Right': st.session_state['supply_right'],
            })
            tmpl_csv = tmpl_df.to_csv(index=False).encode('utf-8-sig')
            st.download_button("📥 현재 비율표 다운로드 (CSV 템플릿)", data=tmpl_csv,
                               file_name="비율표_템플릿.csv", mime="text/csv",
                               key="dl_ratio_template")

            uploaded_ratio = st.file_uploader("비율표 CSV 업로드", type=['csv'], key="upload_ratio_csv")
            if uploaded_ratio is not None:
                try:
                    ratio_up = pd.read_csv(uploaded_ratio)
                    # 컬럼명 정규화
                    ratio_up.columns = [c.strip() for c in ratio_up.columns]
                    cols_map = {}
                    for c in ratio_up.columns:
                        cl = c.lower().replace(' ', '')
                        if '반영' in c or 'ratio' in cl or '104' in c:
                            cols_map['반영비율'] = c
                        elif 'left' in cl or c == 'Left':
                            cols_map['Left'] = c
                        elif 'right' in cl or c == 'Right':
                            cols_map['Right'] = c
                        elif '월' in c or 'month' in cl:
                            cols_map['월'] = c
                    if len(ratio_up) == 12 and '반영비율' in cols_map and 'Left' in cols_map and 'Right' in cols_map:
                        new_r104 = ratio_up[cols_map['반영비율']].astype(float).tolist()
                        new_left = ratio_up[cols_map['Left']].astype(float).tolist()
                        new_right = ratio_up[cols_map['Right']].astype(float).tolist()

                        # 값 범위 검증 (0~2 사이)
                        all_vals = new_r104 + new_left + new_right
                        if all(0 < v < 2 for v in all_vals):
                            st.session_state['supply_ratio104'] = new_r104
                            st.session_state['supply_left'] = new_left
                            st.session_state['supply_right'] = new_right
                            st.success("✅ 비율표가 업데이트되었습니다! 아래 변환 버튼을 눌러 적용하세요.")
                        else:
                            st.error("⚠️ 비율값이 0~2 범위를 벗어났습니다. 확인해주세요.")
                    else:
                        st.error("⚠️ CSV 형식 오류: 12행 + 반영비율/Left/Right 컬럼이 필요합니다.")
                except Exception as e:
                    st.error(f"⚠️ 파일 읽기 오류: {e}")

            if st.button("🔄 기본 비율표로 초기화", key="btn_reset_ratio"):
                st.session_state['supply_ratio104'] = list(_default_ratio104)
                st.session_state['supply_left'] = list(_default_left)
                st.session_state['supply_right'] = list(_default_right)
                st.success("기본 비율표로 초기화되었습니다.")
                st.rerun()

        # 변환할 모델 선택
        convert_model_map = {'기존 단일 3차식': '예측_판매량_v1', '분리·2차식': '예측_판매량_v3'}
        if has_cubic_split:
            convert_model_map['분리·3차식(참고)'] = '예측_판매량_v2'
        convert_model_name = st.selectbox("변환할 모델 선택", list(convert_model_map.keys()),
                                           index=0, key="supply_convert_model")
        convert_col = convert_model_map[convert_model_name]

        if st.button("🔄 공급량 변환 실행", key="btn_supply_convert"):
            # ── session_state에서 비율표 로드 ──
            ratio104 = np.array(st.session_state['supply_ratio104'])
            left_r  = np.array(st.session_state['supply_left'])
            right_r = np.array(st.session_state['supply_right'])

            # 계수 행렬 구성: 판매량_M = 공급량_(M-1)×반영비율_(M-1)×right_(M-1) + 공급량_M×반영비율_M×left_M
            A_mat = np.zeros((12, 12))
            for m_idx in range(12):
                p_idx = (m_idx - 1) % 12
                A_mat[m_idx, p_idx] = ratio104[p_idx] * right_r[p_idx]
                A_mat[m_idx, m_idx] = ratio104[m_idx] * left_r[m_idx]
            A_inv = np.linalg.inv(A_mat)

            all_convert_results = []
            for fy in sorted(future_years_c):
                fy = int(fy)
                yr_data = future_df_c[future_df_c['Year'] == fy].sort_values('Month')
                if len(yr_data) < 12:
                    continue

                # 판매량 MJ 그대로 사용
                P_mj = yr_data[convert_col].values.astype(float)

                # 정확한 해 (음수 가능)
                S_exact = A_inv @ P_mj

                if np.all(S_exact >= 0):
                    S_opt = S_exact
                    epsilon_pct = 0.0
                else:
                    # 해석적 minimax 근사
                    neg_mask = S_exact < 0
                    sigma = np.where(neg_mask, -1.0, 1.0)
                    D_vec = A_inv @ (P_mj * sigma)

                    eps_lo = 0.0
                    eps_hi = float('inf')
                    feasible = True
                    for m_idx in range(12):
                        if S_exact[m_idx] < 0:
                            if D_vec[m_idx] > 0:
                                eps_lo = max(eps_lo, -S_exact[m_idx] / D_vec[m_idx])
                            else:
                                feasible = False
                                break
                        else:
                            if D_vec[m_idx] < 0:
                                eps_hi = min(eps_hi, S_exact[m_idx] / (-D_vec[m_idx]))

                    if feasible and eps_lo <= eps_hi:
                        epsilon = eps_lo * 1.0001
                        S_opt = S_exact + epsilon * D_vec
                        S_opt = np.maximum(S_opt, 0)
                        epsilon_pct = epsilon * 100
                    else:
                        S_opt = P_mj / (ratio104 * left_r)
                        epsilon_pct = -1

                # 검수 (정방향 계산)
                sales_check = A_mat @ S_opt

                for m_idx in range(12):
                    err_pct = (sales_check[m_idx] - P_mj[m_idx]) / P_mj[m_idx] * 100 if P_mj[m_idx] != 0 else 0
                    all_convert_results.append({
                        '연도': fy, '월': m_idx + 1,
                        'Year_Month': f"{fy}-{m_idx+1:02d}",
                        '예측 판매량(MJ)': round(P_mj[m_idx], 1),
                        '변환 공급량(MJ)': round(S_opt[m_idx], 0),
                        '검수 판매량(MJ)': round(sales_check[m_idx], 1),
                        '오차(%)': round(err_pct, 2),
                        '_epsilon': epsilon_pct,
                    })

            if all_convert_results:
                result_df = pd.DataFrame(all_convert_results)

                for fy in sorted(result_df['연도'].unique()):
                    yr_result = result_df[result_df['연도'] == fy]
                    eps_val = yr_result['_epsilon'].iloc[0]

                    if eps_val == 0:
                        st.success(f"✅ {fy}년: 정확한 역산 성공 (오차 0%)")
                    elif eps_val > 0:
                        st.info(f"📊 {fy}년: 최적 근사 (최대 오차 ±{eps_val:.2f}%)")
                    else:
                        st.warning(f"⚠️ {fy}년: 단순 비율 변환 적용 (해석적 해 불가)")

                    disp_cols = ['Year_Month', '예측 판매량(MJ)', '변환 공급량(MJ)',
                                 '검수 판매량(MJ)', '오차(%)']
                    disp = yr_result[disp_cols].copy()

                    # 합계행 추가
                    sum_row = pd.DataFrame([{
                        'Year_Month': '합계',
                        '예측 판매량(MJ)': disp['예측 판매량(MJ)'].sum(),
                        '변환 공급량(MJ)': disp['변환 공급량(MJ)'].sum(),
                        '검수 판매량(MJ)': disp['검수 판매량(MJ)'].sum(),
                        '오차(%)': round((disp['검수 판매량(MJ)'].sum() - disp['예측 판매량(MJ)'].sum())
                                        / disp['예측 판매량(MJ)'].sum() * 100, 2) if disp['예측 판매량(MJ)'].sum() != 0 else 0,
                    }])
                    disp = pd.concat([disp, sum_row], ignore_index=True)

                    # 숫자 포맷
                    for fc in ['예측 판매량(MJ)', '변환 공급량(MJ)', '검수 판매량(MJ)']:
                        disp[fc] = disp[fc].apply(lambda x: f"{x:,.0f}")
                    disp['오차(%)'] = disp['오차(%)'].apply(lambda x: f"{x:+.2f}%")

                    st.dataframe(disp, use_container_width=True, hide_index=True)

                # 다운로드 (CSV + Excel)
                dl_df = result_df[['Year_Month', '예측 판매량(MJ)',
                                   '변환 공급량(MJ)', '검수 판매량(MJ)', '오차(%)']].copy()
                info_cv = f"# 변환 모델: {convert_model_name}\n# 반영비율(104행) + 섹션2 비율표 적용\n"
                csv_cv = (info_cv + dl_df.to_csv(index=False)).encode('utf-8-sig')

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button("📥 공급량 변환 결과 CSV", data=csv_cv,
                                       file_name="공급량_변환결과.csv", mime="text/csv",
                                       key="dl_supply_csv")
                with col_dl2:
                    try:
                        import io
                        buf = io.BytesIO()
                        with pd.ExcelWriter(buf, engine='openpyxl') as ew:
                            dl_df.to_excel(ew, index=False, sheet_name='공급량변환')
                        buf.seek(0)
                        st.download_button("📥 공급량 변환 결과 Excel", data=buf.getvalue(),
                                           file_name="공급량_변환결과.xlsx",
                                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                           key="dl_supply_xlsx")
                    except Exception:
                        pass

    else:
        st.info("좌측에서 미래 시나리오 추정 연도를 선택하면 결과가 표시됩니다.")


# ══════════════════════════════════════════════
# Tab 5: 판매량 vs 공급량
# ══════════════════════════════════════════════

def build_sales_vs_supply_long(supply_df, sales_df):
    flat = supply_df.copy()
    flat["Year"] = flat.index.year
    flat["Month"] = flat.index.month
    flat = flat.reset_index(drop=True)
    rows = []
    for prod in PRODUCT_LIST:
        if prod not in flat.columns:
            continue
        sales_name = SUPPLY_TO_SALES_NAME.get(prod, prod)
        if sales_name not in sales_df.columns:
            continue
        for _, r in flat.iterrows():
            y, m = int(r["Year"]), int(r["Month"])
            supply_gj = r[prod] / 1000.0
            sale_row = sales_df[(sales_df["연"] == y) & (sales_df["월"] == m)]
            sale_val = sale_row[sales_name].values[0] if len(sale_row) > 0 else np.nan
            rows.append({"Year": y, "Month": m, "상품": prod,
                         "공급량": supply_gj, "판매량": sale_val})
    return pd.DataFrame(rows)


def render_sales_vs_supply(supply_df, sales_df):
    st.markdown("### ⚖️ 판매량 vs 공급량 비교")
    st.markdown("""
    <div class="info-box">
    <b>공급량</b>(Sheet1, MJ→GJ) vs <b>판매량</b>(Sheet3, GJ)을 같은 상품끼리 매칭하여 비교합니다.<br>
    공급량 = 도관 투입량 · 판매량 = 실제 요금 청구 기준
    </div>
    """, unsafe_allow_html=True)

    long_df = build_sales_vs_supply_long(supply_df, sales_df)
    if long_df.empty:
        st.warning("공급량과 판매량을 매칭할 수 있는 상품이 없습니다.")
        return

    prods_avail = sorted(long_df["상품"].unique(), key=lambda x: PRODUCT_LIST.index(x) if x in PRODUCT_LIST else 999)

    sv_prod = st.selectbox("상품 선택", options=prods_avail, index=0, key="sv_prod")
    prod_df = long_df[long_df["상품"] == sv_prod].copy()
    prod_df["Year_Month"] = prod_df["Year"].astype(str) + "-" + prod_df["Month"].astype(str).str.zfill(2)
    prod_df = prod_df.sort_values(["Year", "Month"])

    sv_years_avail = sorted(prod_df["Year"].unique().astype(int))

    sv_year_range = st.multiselect(
        "연도 선택 (비워두면 전체 기간)", options=sv_years_avail,
        default=sv_years_avail, key="sv_year_range")
    prod_df_f = prod_df[prod_df["Year"].isin(sv_year_range)] if sv_year_range else prod_df

    st.markdown(f"**📈 {sv_prod} — 공급량 vs 판매량 추세**")
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=prod_df_f["Year_Month"], y=prod_df_f["공급량"],
        mode="lines+markers", name="공급량",
        line=dict(color="#1e3a8a", width=2), marker=dict(size=4),
        hovertemplate="%{x} 공급량 %{y:,.0f} GJ<extra></extra>"))
    fig_trend.add_trace(go.Scatter(
        x=prod_df_f["Year_Month"], y=prod_df_f["판매량"],
        mode="lines+markers", name="판매량",
        line=dict(color="#38bdf8", width=2), marker=dict(size=4),
        hovertemplate="%{x} 판매량 %{y:,.0f} GJ<extra></extra>"))
    fig_trend.update_layout(**CHART_LAYOUT)
    fig_trend.update_layout(yaxis_title="물량 (GJ)", margin=dict(t=20, b=60), height=400)
    st.plotly_chart(fig_trend, use_container_width=True, config=dict(displaylogo=False))

    st.markdown("---")
    st.markdown("**📅 월별 비교 (특정 연도)**")

    sv_single_year = st.selectbox(
        "비교할 연도 선택", options=sv_years_avail,
        index=len(sv_years_avail) - 1, key="sv_single_year")

    single_df = prod_df[prod_df["Year"] == sv_single_year].copy()
    month_agg = single_df.groupby("Month")[["공급량", "판매량"]].sum().reset_index().sort_values("Month")
    month_labels = [f"{int(m)}월" for m in month_agg["Month"]]

    fig_month = go.Figure()
    fig_month.add_trace(go.Bar(
        x=month_labels, y=month_agg["공급량"], name="공급량",
        marker_color="#1e3a8a",
        hovertemplate="%{x} 공급량 %{y:,.0f} GJ<extra></extra>"))
    fig_month.add_trace(go.Bar(
        x=month_labels, y=month_agg["판매량"], name="판매량",
        marker_color="#38bdf8",
        hovertemplate="%{x} 판매량 %{y:,.0f} GJ<extra></extra>"))
    fig_month.update_layout(**CHART_LAYOUT)
    fig_month.update_layout(barmode="group", yaxis_title="물량 (GJ)",
                            margin=dict(t=20, b=60), height=380)
    st.plotly_chart(fig_month, use_container_width=True, config=dict(displaylogo=False))
    st.caption(f"{sv_single_year}년 {sv_prod}의 월별 공급량 vs 판매량 비교 그래프입니다.")

    with st.expander(f"🗂️ {sv_single_year}년 월별 상세 데이터"):
        tbl = month_agg.copy()
        tbl["차이(공급-판매)"] = tbl["공급량"] - tbl["판매량"]
        tbl["차이율(%)"] = ((tbl["공급량"] - tbl["판매량"]) / tbl["판매량"].replace(0, np.nan) * 100)
        tbl.insert(0, "월", [f"{int(m)}월" for m in tbl["Month"]])
        display_cols = ["월", "공급량", "판매량", "차이(공급-판매)", "차이율(%)"]
        def _fmt_sv(col, val):
            if val is None or (isinstance(val, float) and pd.isna(val)):
                return "-"
            if col == "차이율(%)":
                return f"{val:.1f}%"
            if col == "월":
                return str(val)
            try:
                return f"{val:,.0f}"
            except (TypeError, ValueError):
                return str(val)
        hdr = "".join(f"<th>{c}</th>" for c in display_cols)
        body = ""
        for _, row in tbl.iterrows():
            cells = "".join(f"<td>{_fmt_sv(c, row[c])}</td>" for c in display_cols)
            body += f"<tr>{cells}</tr>"
        st.markdown(f"""{_DIFF_TABLE_CSS}
<div class="difftbl-wrap">
<table class="difftbl">
<thead><tr>{hdr}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# Tab 6: 개별난방용 Simulation
# ══════════════════════════════════════════════

def _compute_temp_scenarios(temp_monthly, all_years, pred_year, prev_3yr_estimates=None, temp_col="월평균기온"):
    """
    기온 시나리오 5가지를 계산한다.
    공급량 예측 검증 탭과 동일한 롤링 평균 + 누적 추정 로직 사용.

    all_years: 전체 실적 연도 리스트
    pred_year: 예측 대상 연도
    prev_3yr_estimates: 이전 pred_year들의 3년평균 추정 결과 dict
                        {연도: {월: 기온}} — 롤링 3년평균 계산에 사용

    반환: dict {시나리오명: {월: 기온}}
    1) 3년 평균: pred_year 직전 3개년 월별 평균 (롤링 — 이전 추정값 포함)
    2) Max,min제외: 완성된 데이터에서 월별 최대·최소 제거 후 평균
    3) 전년도 기온: pred_year - 1 연도의 실제/추정 기온
    4) 이상기온 제외: 완성된 데이터에서 IQR 방식 이상치 제거 후 평균
    5) 추세반영기온: max/min 제거 + 선형추세 외삽
    """
    if prev_3yr_estimates is None:
        prev_3yr_estimates = {}
    from datetime import date as _date
    _today = _date.today()
    current_year = _today.year
    current_month = _today.month

    # 2020년 이후 연도만 사용
    filtered_years = [y for y in all_years if y >= 2020]

    # ── temp_pool 구축 (공급량 예측 검증과 완전히 동일) ──
    # temp_monthly에 있는 모든 실측 데이터를 그대로 사용 (현재 월 포함)
    # 존재하지 않는 월만 롤링 평균으로 채움
    temp_pool = {}
    for _, row in temp_monthly.iterrows():
        y, m = int(row["연"]), int(row["월"])
        if y < 2020:
            continue
        temp_pool[(y, m)] = float(row[temp_col])

    pool_years = set(y for y, _ in temp_pool.keys())

    # ── 불완전 연도의 빈 월을 Y-1(전년도) 동월 기온으로 채움 ──
    # 로직: 온전하지 않은 달은 Y-1년의 동월 기온을 가져온 뒤,
    #       3년 평균 등 시나리오 계산에 사용 (예: 2026년 9~12월 → 2025년 9~12월 기온 사용)
    years_to_fill = sorted(y for y in filtered_years if y <= pred_year)
    # pred_year뿐 아니라 중간 미래 연도도 모두 포함 (롤링 3년평균이 올바르게 작동하도록)
    # 예: pred_year=2029일 때 2027, 2028도 pool에 추가해야 recent_3에 포함됨
    max_actual = max(filtered_years) if filtered_years else pred_year
    for fy in range(max_actual + 1, pred_year + 1):
        if fy not in years_to_fill:
            years_to_fill.append(fy)
    years_to_fill.sort()

    for y in years_to_fill:
        missing_months = [m for m in range(1, 13) if (y, m) not in temp_pool]
        if not missing_months:
            pool_years.add(y)
            continue
        # Y-1(전년도) 동월 기온으로 대체
        for m in missing_months:
            if (y - 1, m) in temp_pool:
                temp_pool[(y, m)] = temp_pool[(y - 1, m)]
            elif (y - 2, m) in temp_pool:
                # Y-1도 없으면 Y-2 시도
                temp_pool[(y, m)] = temp_pool[(y - 2, m)]
            else:
                # 최후 폴백: 사용 가능한 모든 연도의 동월 평균
                vals = [temp_pool[(uy, m)] for uy in sorted(pool_years) if (uy, m) in temp_pool]
                if vals:
                    temp_pool[(y, m)] = sum(vals) / len(vals)
        pool_years.add(y)

    # ── 시나리오 계산 ──
    scenarios = {}
    prev_year = pred_year - 1

    # 3년 평균용: pred_year 직전 3개년 (롤링 — 이전 추정값 우선 사용)
    all_candidate_years = sorted([y for y in pool_years if y < pred_year])
    recent_3 = all_candidate_years[-3:] if len(all_candidate_years) >= 3 else all_candidate_years

    # ── 1) 3년 평균 (롤링) ──
    # 이전에 계산된 3년평균 추정값이 있으면 해당 연도는 추정값 사용
    three_yr_temps = {}
    for m in range(1, 13):
        vals = []
        for y in recent_3:
            if y in prev_3yr_estimates and m in prev_3yr_estimates[y]:
                # 이전 pred_year의 3년평균 추정값 사용 (롤링)
                vals.append(prev_3yr_estimates[y][m])
            elif (y, m) in temp_pool:
                vals.append(temp_pool[(y, m)])
        if vals:
            three_yr_temps[m] = float(sum(vals) / len(vals))
        else:
            three_yr_temps[m] = np.nan
    scenarios["3년 평균"] = three_yr_temps

    # ── 2) Max, min 제외 평균 ──
    # pool에서 완성된 연도 데이터 사용
    ref_years = sorted([y for y in pool_years if y < pred_year])
    maxmin_temps = {}
    for m in range(1, 13):
        vals = np.array([temp_pool[(y, m)] for y in ref_years if (y, m) in temp_pool])
        if len(vals) >= 3:
            vals_sorted = np.sort(vals)
            trimmed = vals_sorted[1:-1]
            maxmin_temps[m] = float(np.mean(trimmed))
        elif len(vals) > 0:
            maxmin_temps[m] = float(np.mean(vals))
        else:
            maxmin_temps[m] = np.nan
    scenarios["Max,min제외"] = maxmin_temps

    # ── 3) 전년도 기온 ──
    # pool에서 prev_year의 12개월 가져옴 (실측 + 빈 월은 롤링 평균으로 이미 채워짐)
    prev_temps = {}
    for m in range(1, 13):
        key = (prev_year, m)
        if key in temp_pool:
            prev_temps[m] = float(temp_pool[key])
        else:
            prev_temps[m] = three_yr_temps.get(m, np.nan)
    scenarios["전년도 기온"] = prev_temps

    # ── 4) 이상기온 제외 (IQR 방식) ──
    iqr_temps = {}
    for m in range(1, 13):
        vals = np.array([temp_pool[(y, m)] for y in ref_years if (y, m) in temp_pool])
        if len(vals) >= 4:
            q1 = np.percentile(vals, 25)
            q3 = np.percentile(vals, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            filtered = vals[(vals >= lower) & (vals <= upper)]
            iqr_temps[m] = float(np.mean(filtered)) if len(filtered) > 0 else float(np.mean(vals))
        elif len(vals) > 0:
            iqr_temps[m] = float(np.mean(vals))
        else:
            iqr_temps[m] = np.nan
    scenarios["이상기온제외"] = iqr_temps

    # ── 5) 추세반영기온: 월별 최고·최저 제거 후 선형추세를 pred_year로 외삽 ──
    #    이상 기온(극단값)을 제외하고 추세를 산출하여 장기적 기후 변화만 반영.
    #    예) 2026-1월 0.3℃(이상저온), 2020-1월 3.8℃(이상고온) 제거
    trend_temps = {}
    for m in range(1, 13):
        pts = [(y, temp_pool[(y, m)]) for y in range(2020, pred_year) if (y, m) in temp_pool]
        if len(pts) >= 5:
            # 최고·최저 제거 후 추세 적합
            ys_all = np.array([p[1] for p in pts])
            min_idx = int(np.argmin(ys_all))
            max_idx = int(np.argmax(ys_all))
            remove_idxs = set([min_idx, max_idx])
            trimmed = [(p[0], p[1]) for i, p in enumerate(pts) if i not in remove_idxs]
            xs = np.array([p[0] for p in trimmed], dtype=float)
            ys = np.array([p[1] for p in trimmed], dtype=float)
            slope, intercept = np.polyfit(xs, ys, 1)
            trend_temps[m] = float(slope * pred_year + intercept)
        elif len(pts) >= 3:
            xs = np.array([p[0] for p in pts], dtype=float)
            ys = np.array([p[1] for p in pts], dtype=float)
            slope, intercept = np.polyfit(xs, ys, 1)
            trend_temps[m] = float(slope * pred_year + intercept)
        elif pts:
            trend_temps[m] = float(np.mean([p[1] for p in pts]))
        else:
            trend_temps[m] = np.nan
    scenarios["추세반영기온"] = trend_temps

    return scenarios


def render_simulation_tab(merged, temp_monthly, supply_df, available_products, years_all):
    """Tab 6: 개별난방용 Simulation — 기온 시나리오별 공급량 예측 비교"""
    st.markdown("### 🔬 개별난방용 Simulation")
    st.markdown("""
    <div class="info-box">
    <b>기온 시나리오별</b>로 예측 공급량을 비교 시뮬레이션합니다.<br>
    5가지 기온 시나리오: <b>3년 평균</b> · <b>Max,min 제외</b> · <b>전년도 기온</b> · <b>이상기온 제외(IQR)</b> · <b>추세반영기온(극단값 제거 추세)</b><br>
    3가지 예측 모델: <b>Poly-3 단일</b> · <b>분리·3차식</b> · <b>분리·2차식</b>
    </div>
    """, unsafe_allow_html=True)

    # ── 1. 검증 상품 선택 + 학습 연도 선택 ──
    c1, c2 = st.columns(2)
    with c1:
        sim_products = st.multiselect("검증 상품 선택", options=available_products,
            default=["개별난방용"] if "개별난방용" in available_products else available_products[:1],
            key="sim_products")
    with c2:
        sim_train_years = st.multiselect("학습 연도 선택", options=years_all,
            default=default_train_years(years_all),
            key="sim_train_years")

    # ── 2. 예측 대상 연도 (다중 선택) ──
    max_y = max(years_all)
    pred_year_options = list(range(max_y, max_y + 4))
    sim_pred_years = st.multiselect(
        "예측 대상 연도",
        options=pred_year_options,
        default=[max_y + 1] if max_y + 1 in pred_year_options else pred_year_options[:1],
        key="sim_pred_years_v2")

    # ── 3. 기온 시나리오 선택 (간단 체크박스) ──
    st.markdown('<div class="sub">🌡️ 기온 시나리오 선택</div>', unsafe_allow_html=True)
    sim_temp_scenarios = st.multiselect(
        "시나리오 선택",
        options=["3년 평균", "Max,min제외", "전년도 기온", "이상기온제외", "추세반영기온"],
        default=["3년 평균", "Max,min제외", "전년도 기온", "이상기온제외", "추세반영기온"],
        key="sim_temp_scenarios_v4")

    # ── 4. 예측 모델 선택 ──
    sim_model = st.selectbox(
        "예측 모델 선택",
        options=["Poly-3 단일", "분리·3차식", "분리·2차식"],
        index=0,
        key="sim_model")

    if not sim_products or not sim_train_years or not sim_temp_scenarios or not sim_pred_years:
        st.warning("상품, 학습 연도, 기온 시나리오, 예측 연도를 모두 선택해주세요.")
        st.stop()

    train_data_sim = merged[merged["연"].isin(sim_train_years)]
    if len(train_data_sim) < 12:
        st.error("학습 데이터가 12건 미만입니다. 학습 연도를 추가해주세요."); st.stop()

    x_train_sim = train_data_sim["월평균기온"].values.astype(float)

    # ── 2026 실적 가져오기 (상품별공급량계획 스프레드시트 '4. 2026년 추정실적'에서) ──
    latest_actual_year = max(years_all)
    plan_actuals, plan_err = load_plan_actual_est_2026()
    base_actual_totals = {}  # {상품: 연간합계}
    base_actual_monthly = {}  # {상품: {월: 값}}
    for prod in sim_products:
        # 상품별공급량계획 스프레드시트에서 월별 데이터 가져오기
        if plan_actuals and prod in plan_actuals:
            monthly = plan_actuals[prod]
            base_actual_monthly[prod] = monthly
            base_actual_totals[prod] = sum(monthly.values())
            continue
        # 폴백: supply_df에서 가져오기
        if prod in supply_df.columns:
            _sup_tmp = supply_df[[prod]].copy()
            _sup_tmp["연"] = _sup_tmp.index.year
            _sup_tmp["월"] = _sup_tmp.index.month
            _sup_year = _sup_tmp[_sup_tmp["연"] == latest_actual_year]
            if not _sup_year.empty:
                monthly = {}
                for m in range(1, 13):
                    row = _sup_year[_sup_year["월"] == m]
                    if not row.empty and row[prod].values[0] > 0:
                        monthly[m] = float(row[prod].values[0])
                if monthly:
                    base_actual_totals[prod] = sum(monthly.values())
                    base_actual_monthly[prod] = monthly
        # merged에서도 시도
        if prod not in base_actual_totals:
            actual_data = merged[(merged["연"] == latest_actual_year) & (merged[prod] > 0)]
            if not actual_data.empty:
                monthly = {}
                for _, row in actual_data.iterrows():
                    monthly[int(row["월"])] = float(row[prod])
                base_actual_totals[prod] = sum(monthly.values())
                base_actual_monthly[prod] = monthly

    if st.button("🚀 시뮬레이션 실행", type="primary", key="btn_sim_run"):
        st.session_state["sim_run"] = True

    if st.session_state.get("sim_run", False):
        for prod in sim_products:
            st.markdown(f'<div class="sub">📦 {prod}</div>', unsafe_allow_html=True)
            y_train_sim = train_data_sim[prod].values.astype(float)

            # 모델 학습 (연도 무관, 한 번만)
            _, r2_train_sim, model_sim, poly_sim = fit_poly3(x_train_sim, y_train_sim, x_train_sim)

            train_for_split_sim = train_data_sim[["월평균기온", prod]].rename(
                columns={"월평균기온": "기온_split", prod: "공급량_split"})
            models_split3, _, _ = fit_piecewise_seasonal_models(
                train_for_split_sim, x_col="기온_split", y_col="공급량_split", degree=3)
            models_split2, _, _ = fit_piecewise_seasonal_models(
                train_for_split_sim, x_col="기온_split", y_col="공급량_split", degree=2)

            has_split3 = models_split3["winter"] is not None and models_split3["summer"] is not None
            has_split2 = models_split2["winter"] is not None and models_split2["summer"] is not None

            has_base = prod in base_actual_totals
            base_total = base_actual_totals.get(prod, 0)

            # ── 과거 5년 실적 박스 ──
            st.markdown(f"**📊 {prod} — 최근 5년 실적 (Y-1 대비)**")
            past_yearly_totals = {}
            if prod in supply_df.columns:
                _sup_past = supply_df[[prod]].copy()
                _sup_past["연"] = _sup_past.index.year
                for y in sorted(years_all):
                    yr_sum = _sup_past[_sup_past["연"] == y][prod].sum()
                    if yr_sum > 0:
                        past_yearly_totals[y] = int(yr_sum)
            else:
                for y in sorted(years_all):
                    yr_data = merged[merged["연"] == y]
                    yr_sum = yr_data[prod].sum()
                    if yr_sum > 0:
                        past_yearly_totals[y] = int(yr_sum)
            # 최신 실적 연도(2026)는 SHEET4(사업계획 실적 추정)에서 가져온 값으로 덮어쓰기
            if has_base and latest_actual_year in past_yearly_totals:
                past_yearly_totals[latest_actual_year] = int(base_total)

            # 최근 5년만 표시
            past_5_years = sorted(past_yearly_totals.keys())[-5:]
            if past_5_years:
                past_box_cols = st.columns(len(past_5_years))
                past_bg = ["#f1f5f9", "#e2e8f0", "#dbeafe", "#e0e7ff", "#ede9fe"]
                past_bd = ["#94a3b8", "#64748b", "#3b82f6", "#6366f1", "#8b5cf6"]
                past_tx = ["#334155", "#1e293b", "#1e40af", "#4338ca", "#5b21b6"]
                for i, y in enumerate(past_5_years):
                    ci = i % len(past_bg)
                    total = past_yearly_totals[y]
                    diff_html = ""
                    prev_y = y - 1
                    if prev_y in past_yearly_totals and past_yearly_totals[prev_y] > 0:
                        prev_total = past_yearly_totals[prev_y]
                        diff_val = total - prev_total
                        ratio_val = (total / prev_total - 1) * 100
                        diff_sign = "+" if diff_val >= 0 else ""
                        ratio_sign = "+" if ratio_val >= 0 else ""
                        diff_color = "#dc2626" if diff_val < 0 else "#166534"
                        diff_html = (f'<div style="font-size:0.75rem; color:{diff_color}; margin-top:4px;">'
                                     f'차이: {diff_sign}{diff_val:,.0f}<br>'
                                     f'비율: {ratio_sign}{ratio_val:.1f}%</div>')
                    past_box_cols[i].markdown(f"""
<div style="background:{past_bg[ci]}; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid {past_bd[ci]};">
<div style="font-size:0.85rem; color:{past_tx[ci]}; font-weight:600;">{y} 실적</div>
<div style="font-size:1.5rem; font-weight:700; color:#1f2937;">{total:,}</div>
{diff_html}
</div>""", unsafe_allow_html=True)
                st.caption("※ Y-1(전년도) 대비 차이·비율 표시")

            # ── 연도별 합산 비교표용 데이터 수집 ──
            yearly_summary_rows = []
            all_year_dfs_for_download = []  # 일괄 다운로드용
            rolling_3yr_estimates = {}  # 롤링 3년평균용 누적 추정값

            for sim_pred_year in sorted(sim_pred_years):
                st.markdown(f"#### 📅 {sim_pred_year}년 예측")

                # ── 기온 시나리오 계산 (연도별, 롤링 3년평균) ──
                all_scenarios = _compute_temp_scenarios(temp_monthly, years_all, sim_pred_year,
                                                        prev_3yr_estimates=rolling_3yr_estimates)
                # 이번 연도의 3년평균 결과를 다음 연도 계산에 사용하도록 저장
                if "3년 평균" in all_scenarios:
                    rolling_3yr_estimates[sim_pred_year] = all_scenarios["3년 평균"]
                selected_scenarios = {}
                for ui_name in sim_temp_scenarios:
                    if ui_name in all_scenarios:
                        selected_scenarios[ui_name] = all_scenarios[ui_name]

                # ── 기온실적 테이블 ──
                with st.expander(f"📊 {sim_pred_year}년 기온실적 및 시나리오 기온 테이블", expanded=False):
                    temp_table_rows = []
                    for y in sorted(years_all):
                        if y < 2020:
                            continue
                        row_data = {"구분": str(y)}
                        for m in range(1, 13):
                            val = temp_monthly[(temp_monthly["연"] == y) & (temp_monthly["월"] == m)]["월평균기온"]
                            row_data[f"{m}월"] = round(float(val.values[0]), 1) if not val.empty else None
                        temp_table_rows.append(row_data)
                    for sc_name, sc_temps in selected_scenarios.items():
                        row_data = {"구분": sc_name}
                        for m in range(1, 13):
                            v = sc_temps.get(m, np.nan)
                            row_data[f"{m}월"] = round(v, 1) if not np.isnan(v) else None
                        temp_table_rows.append(row_data)
                    temp_table_df = pd.DataFrame(temp_table_rows)
                    _render_temp_table(temp_table_df, "구분")

                # ── 시나리오별 예측 수행 ──
                result_df = pd.DataFrame({"월": range(1, 13)})
                result_df["Year_Month"] = result_df["월"].apply(lambda m: f"{sim_pred_year}-{m:02d}")

                scenario_totals = {}  # {시나리오명: 연간합계}

                for sc_name, sc_temps in selected_scenarios.items():
                    temps_arr = np.array([sc_temps.get(m, np.nan) for m in range(1, 13)], dtype=float)
                    result_df[f"{sc_name}\n기온"] = temps_arr

                    if sim_model == "Poly-3 단일":
                        y_pred_sim, _, _, _ = fit_poly3(x_train_sim, y_train_sim, temps_arr)
                    elif sim_model == "분리·3차식" and has_split3:
                        y_pred_sim = predict_piecewise_seasonal(models_split3, temps_arr)
                    elif sim_model == "분리·2차식" and has_split2:
                        y_pred_sim = predict_piecewise_seasonal(models_split2, temps_arr)
                    else:
                        y_pred_sim, _, _, _ = fit_poly3(x_train_sim, y_train_sim, temps_arr)

                    y_pred_sim = np.clip(np.rint(y_pred_sim).astype(np.int64), 0, None)
                    result_df[sc_name] = y_pred_sim
                    scenario_totals[sc_name] = int(np.nansum(y_pred_sim))

                # yearly summary row
                yr_row = {"Year": sim_pred_year}
                if has_base:
                    yr_row[f"{latest_actual_year} 실적"] = base_total
                for sc_name, sc_total in scenario_totals.items():
                    yr_row[sc_name] = sc_total
                yearly_summary_rows.append(yr_row)

                # ── 숫자 박스 (연간 총량 + 실적 대비 차이/비율) ──
                st.markdown(f"**📊 {sim_pred_year}년 기온 시나리오별 연간 총량 ({sim_model})**")
                if has_base:
                    st.caption(f"※ {latest_actual_year}년 실적 대비 차이·비율 표시")

                n_boxes = len(scenario_totals) + (1 if has_base else 0)
                box_cols = st.columns(n_boxes)
                col_idx = 0

                # 실적 박스
                if has_base:
                    box_cols[col_idx].markdown(f"""
<div style="background:#dbeafe; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid #3b82f6;">
<div style="font-size:0.85rem; color:#1e40af; font-weight:600;">{latest_actual_year} 실적</div>
<div style="font-size:1.5rem; font-weight:700; color:#1e3a5f;">{base_total:,.0f}</div>
</div>""", unsafe_allow_html=True)
                    col_idx += 1

                # 시나리오 박스
                sc_colors = ["#f0fdf4", "#fef3c7", "#fce7f3", "#ede9fe", "#e0f2fe"]
                sc_borders = ["#22c55e", "#f59e0b", "#ec4899", "#8b5cf6", "#0ea5e9"]
                sc_text_colors = ["#166534", "#92400e", "#9d174d", "#5b21b6", "#0c4a6e"]
                for i, (sc_name, total) in enumerate(scenario_totals.items()):
                    ci = i % len(sc_colors)
                    # 차이/비율 계산
                    diff_html = ""
                    if has_base and base_total > 0:
                        diff_val = total - base_total
                        ratio_val = (total / base_total - 1) * 100
                        diff_sign = "+" if diff_val >= 0 else ""
                        ratio_sign = "+" if ratio_val >= 0 else ""
                        diff_color = "#dc2626" if diff_val < 0 else "#166534"
                        diff_html = (f'<div style="font-size:0.75rem; color:{diff_color}; margin-top:4px;">'
                                     f'차이: {diff_sign}{diff_val:,.0f}<br>'
                                     f'비율: {ratio_sign}{ratio_val:.1f}%</div>')

                    box_cols[col_idx].markdown(f"""
<div style="background:{sc_colors[ci]}; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid {sc_borders[ci]};">
<div style="font-size:0.85rem; color:{sc_text_colors[ci]}; font-weight:600;">{sc_name}</div>
<div style="font-size:1.5rem; font-weight:700; color:#1f2937;">{total:,}</div>
{diff_html}
</div>""", unsafe_allow_html=True)
                    col_idx += 1

                # ── 그래프 ──
                chart_cols = list(scenario_totals.keys())

                # 실적 연도 데이터도 그래프에 표시
                actual_year_data = merged[merged["연"] == sim_pred_year]
                has_actual_chart = False
                if not actual_year_data.empty and prod in actual_year_data.columns:
                    act_vals = []
                    for m in range(1, 13):
                        row = actual_year_data[actual_year_data["월"] == m]
                        if not row.empty and row[prod].values[0] > 0:
                            act_vals.append(float(row[prod].values[0]))
                        else:
                            act_vals.append(np.nan)
                    if any(not np.isnan(v) for v in act_vals):
                        result_df[f"{sim_pred_year} 실적"] = act_vals
                        chart_cols.insert(0, f"{sim_pred_year} 실적")
                        has_actual_chart = True

                # 실적도 그래프에 추가 (예측 연도 != 실적 연도일 때)
                if has_base and sim_pred_year != latest_actual_year and prod in base_actual_monthly:
                    base_vals = [base_actual_monthly[prod].get(m, np.nan) for m in range(1, 13)]
                    result_df[f"{latest_actual_year} 실적"] = base_vals
                    chart_cols.insert(0, f"{latest_actual_year} 실적")

                sim_line_colors = {}
                sim_line_colors[f"{latest_actual_year} 실적"] = "#1e3a8a"
                sim_line_colors[f"{sim_pred_year} 실적"] = "#64748b"
                palette = ["#22c55e", "#f59e0b", "#ec4899", "#8b5cf6", "#0ea5e9"]
                for i, sc_name in enumerate(scenario_totals.keys()):
                    sim_line_colors[sc_name] = palette[i % len(palette)]

                fig_sim = go.Figure()
                for col_name in chart_cols:
                    if col_name not in result_df.columns:
                        continue
                    is_actual = "실적" in col_name
                    fig_sim.add_trace(go.Scatter(
                        x=result_df["Year_Month"], y=result_df[col_name],
                        mode="lines+markers", name=col_name,
                        line=dict(color=sim_line_colors.get(col_name), width=2.5,
                                  dash="solid" if is_actual else None),
                        marker=dict(size=6),
                        hovertemplate="%{x}<br>" + col_name + ": %{y:,.0f}<extra></extra>",
                    ))
                fig_sim.update_layout(**CHART_LAYOUT)
                fig_sim.update_layout(
                    title=f"{prod} — {sim_pred_year}년 기온 시나리오별 예측 ({sim_model})",
                    yaxis_title="공급량 (MJ)", yaxis_rangemode="tozero",
                    margin=dict(t=50, b=70), height=450)
                st.plotly_chart(fig_sim, use_container_width=True, config=dict(displaylogo=False))

                # ── 월별 시나리오 ──
                actual_col_name = f"{latest_actual_year} 실적"
                st.markdown("**🗂️ 월별 시나리오**")
                diff_df_sim = result_df[["Year_Month"]].copy()
                if has_base and sim_pred_year != latest_actual_year:
                    diff_df_sim[actual_col_name] = result_df.get(f"{latest_actual_year} 실적", np.nan)
                if has_actual_chart:
                    diff_df_sim[f"{sim_pred_year} 실적"] = result_df[f"{sim_pred_year} 실적"]
                for sc_name in scenario_totals.keys():
                    diff_df_sim[sc_name] = result_df[sc_name]

                render_html_diff_table(diff_df_sim, "Year_Month",
                                       target_col=actual_col_name if has_base else None)

                # ── 다운로드 ──
                csv_sim = diff_df_sim.to_csv(index=False).encode("utf-8-sig")
                st.download_button(f"📥 {prod} {sim_pred_year}년 시뮬레이션 결과 다운로드", data=csv_sim,
                                   file_name=f"시뮬레이션_{prod}_{sim_pred_year}.csv",
                                   mime="text/csv", key=f"dl_sim_{prod}_{sim_pred_year}")
                # 일괄 다운로드용 수집
                all_year_dfs_for_download.append(diff_df_sim.copy())

                st.markdown("---")

            # ── 연도별 시나리오 합산 (모든 예측 연도 한눈에) ──
            if len(yearly_summary_rows) > 1:
                st.markdown("**📊 연도별 시나리오 합산 비교**")
                yearly_out = pd.DataFrame(yearly_summary_rows)
                actual_col_name = f"{latest_actual_year} 실적"
                render_html_diff_table(yearly_out, "Year",
                                       target_col=actual_col_name if has_base else None)

            # ── 일괄 다운로드 (모든 예측 연도 통합) ──
            if all_year_dfs_for_download:
                combined_df = pd.concat(all_year_dfs_for_download, ignore_index=True)
                pred_years_str = "_".join(str(y) for y in sorted(sim_pred_years))

                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    csv_all = combined_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        f"📥 {prod} 전체 연도 시뮬레이션 일괄 다운로드 (CSV)",
                        data=csv_all,
                        file_name=f"시뮬레이션_{prod}_{pred_years_str}_전체.csv",
                        mime="text/csv",
                        key=f"dl_sim_all_csv_{prod}")
                with dl_c2:
                    buf_xl = BytesIO()
                    with pd.ExcelWriter(buf_xl, engine="openpyxl") as writer:
                        for i, yr_df in enumerate(all_year_dfs_for_download):
                            yr_label = sorted(sim_pred_years)[i] if i < len(sim_pred_years) else f"sheet{i}"
                            yr_df.to_excel(writer, sheet_name=str(yr_label), index=False)
                        if len(yearly_summary_rows) > 1:
                            pd.DataFrame(yearly_summary_rows).to_excel(
                                writer, sheet_name="연도별합산", index=False)
                    st.download_button(
                        f"📥 {prod} 전체 연도 시뮬레이션 일괄 다운로드 (Excel)",
                        data=buf_xl.getvalue(),
                        file_name=f"시뮬레이션_{prod}_{pred_years_str}_전체.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"dl_sim_all_xlsx_{prod}")

            st.markdown("---")


def render_cooling_simulation_tab(merged, meter_temp_monthly, temp_monthly, supply_df, available_products, years_all):
    """Tab 7: 냉방용 Simulation — 검침기온(전월16~당월15일) 기반 기온 시나리오별 공급량 예측 비교"""
    st.markdown("### 🧊 냉방용 Simulation")
    st.markdown("""
    <div class="info-box">
    <b>검침기온(전월16~당월15일)</b> 기반 기온 시나리오별 예측 공급량을 비교 시뮬레이션합니다.<br>
    5가지 기온 시나리오: <b>3년 평균</b> · <b>Max,min 제외</b> · <b>전년도 기온</b> · <b>이상기온 제외(IQR)</b> · <b>추세반영기온(극단값 제거 추세)</b><br>
    3가지 예측 모델: <b>Poly-3 단일</b> · <b>분리·3차식</b> · <b>분리·2차식</b>
    </div>
    """, unsafe_allow_html=True)

    # ── 검침기온을 merged에 붙이기 ──
    merged_cool = merged.copy()
    meter_map = {}
    for _, row in meter_temp_monthly.iterrows():
        meter_map[(int(row["연"]), int(row["월"]))] = float(row["검침기온"])
    merged_cool["검침기온"] = merged_cool.apply(
        lambda r: meter_map.get((int(r["연"]), int(r["월"])), np.nan), axis=1)

    # ── 1. 검증 상품 선택 + 학습 연도 선택 ──
    c1, c2 = st.columns(2)
    with c1:
        sim_products = st.multiselect("검증 상품 선택", options=available_products,
            default=["개별난방용"] if "개별난방용" in available_products else available_products[:1],
            key="cool_sim_products")
    with c2:
        sim_train_years = st.multiselect("학습 연도 선택", options=years_all,
            default=default_train_years(years_all),
            key="cool_sim_train_years")

    # ── 2. 예측 대상 연도 (다중 선택) ──
    max_y = max(years_all)
    pred_year_options = list(range(max_y, max_y + 4))
    sim_pred_years = st.multiselect(
        "예측 대상 연도",
        options=pred_year_options,
        default=[max_y + 1] if max_y + 1 in pred_year_options else pred_year_options[:1],
        key="cool_sim_pred_years_v2")

    # ── 3. 기온 시나리오 선택 (간단 체크박스) ──
    st.markdown('<div class="sub">🌡️ 기온 시나리오 선택</div>', unsafe_allow_html=True)
    sim_temp_scenarios = st.multiselect(
        "시나리오 선택",
        options=["3년 평균", "Max,min제외", "전년도 기온", "이상기온제외", "추세반영기온"],
        default=["3년 평균", "Max,min제외", "전년도 기온", "이상기온제외", "추세반영기온"],
        key="cool_sim_temp_scenarios_v4")

    # ── 4. 예측 모델 선택 ──
    sim_model = st.selectbox(
        "예측 모델 선택",
        options=["Poly-3 단일", "분리·3차식", "분리·2차식"],
        index=0,
        key="cool_sim_model")

    if not sim_products or not sim_train_years or not sim_temp_scenarios or not sim_pred_years:
        st.warning("상품, 학습 연도, 기온 시나리오, 예측 연도를 모두 선택해주세요.")
        st.stop()

    train_data_sim = merged_cool[merged_cool["연"].isin(sim_train_years)]
    # 검침기온이 있는 행만 학습에 사용
    train_data_sim = train_data_sim.dropna(subset=["검침기온"])
    if len(train_data_sim) < 12:
        st.error("학습 데이터가 12건 미만입니다. 학습 연도를 추가해주세요."); st.stop()

    x_train_sim = train_data_sim["검침기온"].values.astype(float)

    # ── 2026 실적 가져오기 (사업계획 실적 추정 스프레드시트에서) ──
    latest_actual_year = max(years_all)
    plan_actuals, plan_err = load_sheet4_plan_actuals()
    base_actual_totals = {}  # {상품: 연간합계}
    base_actual_monthly = {}  # {상품: {월: 값}}
    for prod in sim_products:
        # 사업계획 실적 추정 스프레드시트에서 월별 데이터 가져오기
        if plan_actuals and prod in plan_actuals:
            monthly = plan_actuals[prod]
            base_actual_monthly[prod] = monthly
            base_actual_totals[prod] = sum(monthly.values())
            continue
        # 폴백: supply_df에서 가져오기
        if prod in supply_df.columns:
            _sup_tmp = supply_df[[prod]].copy()
            _sup_tmp["연"] = _sup_tmp.index.year
            _sup_tmp["월"] = _sup_tmp.index.month
            _sup_year = _sup_tmp[_sup_tmp["연"] == latest_actual_year]
            if not _sup_year.empty:
                monthly = {}
                for m in range(1, 13):
                    row = _sup_year[_sup_year["월"] == m]
                    if not row.empty and row[prod].values[0] > 0:
                        monthly[m] = float(row[prod].values[0])
                if monthly:
                    base_actual_totals[prod] = sum(monthly.values())
                    base_actual_monthly[prod] = monthly
        # merged에서도 시도
        if prod not in base_actual_totals:
            actual_data = merged[(merged["연"] == latest_actual_year) & (merged[prod] > 0)]
            if not actual_data.empty:
                monthly = {}
                for _, row in actual_data.iterrows():
                    monthly[int(row["월"])] = float(row[prod])
                base_actual_totals[prod] = sum(monthly.values())
                base_actual_monthly[prod] = monthly

    if st.button("🚀 시뮬레이션 실행", type="primary", key="cool_btn_sim_run"):
        st.session_state["cool_sim_run"] = True

    if st.session_state.get("cool_sim_run", False):
        for prod in sim_products:
            st.markdown(f'<div class="sub">📦 {prod}</div>', unsafe_allow_html=True)
            y_train_sim = train_data_sim[prod].values.astype(float)

            # 모델 학습 (검침기온 기반)
            _, r2_train_sim, model_sim, poly_sim = fit_poly3(x_train_sim, y_train_sim, x_train_sim)

            train_for_split_sim = train_data_sim[["검침기온", prod]].rename(
                columns={"검침기온": "기온_split", prod: "공급량_split"})
            models_split3, _, _ = fit_piecewise_seasonal_models(
                train_for_split_sim, x_col="기온_split", y_col="공급량_split", degree=3)
            models_split2, _, _ = fit_piecewise_seasonal_models(
                train_for_split_sim, x_col="기온_split", y_col="공급량_split", degree=2)

            has_split3 = models_split3["winter"] is not None and models_split3["summer"] is not None
            has_split2 = models_split2["winter"] is not None and models_split2["summer"] is not None

            has_base = prod in base_actual_totals
            base_total = base_actual_totals.get(prod, 0)

            # ── 과거 5년 실적 박스 ──
            st.markdown(f"**📊 {prod} — 최근 5년 실적 (Y-1 대비)**")
            past_yearly_totals = {}
            if prod in supply_df.columns:
                _sup_past = supply_df[[prod]].copy()
                _sup_past["연"] = _sup_past.index.year
                for y in sorted(years_all):
                    yr_sum = _sup_past[_sup_past["연"] == y][prod].sum()
                    if yr_sum > 0:
                        past_yearly_totals[y] = int(yr_sum)
            else:
                for y in sorted(years_all):
                    yr_data = merged[merged["연"] == y]
                    yr_sum = yr_data[prod].sum()
                    if yr_sum > 0:
                        past_yearly_totals[y] = int(yr_sum)
            # 최신 실적 연도(2026)는 SHEET4(사업계획 실적 추정)에서 가져온 값으로 덮어쓰기
            if has_base and latest_actual_year in past_yearly_totals:
                past_yearly_totals[latest_actual_year] = int(base_total)

            # 최근 5년만 표시
            past_5_years = sorted(past_yearly_totals.keys())[-5:]
            if past_5_years:
                past_box_cols = st.columns(len(past_5_years))
                past_bg = ["#f1f5f9", "#e2e8f0", "#dbeafe", "#e0e7ff", "#ede9fe"]
                past_bd = ["#94a3b8", "#64748b", "#3b82f6", "#6366f1", "#8b5cf6"]
                past_tx = ["#334155", "#1e293b", "#1e40af", "#4338ca", "#5b21b6"]
                for i, y in enumerate(past_5_years):
                    ci = i % len(past_bg)
                    total = past_yearly_totals[y]
                    diff_html = ""
                    prev_y = y - 1
                    if prev_y in past_yearly_totals and past_yearly_totals[prev_y] > 0:
                        prev_total = past_yearly_totals[prev_y]
                        diff_val = total - prev_total
                        ratio_val = (total / prev_total - 1) * 100
                        diff_sign = "+" if diff_val >= 0 else ""
                        ratio_sign = "+" if ratio_val >= 0 else ""
                        diff_color = "#dc2626" if diff_val < 0 else "#166534"
                        diff_html = (f'<div style="font-size:0.75rem; color:{diff_color}; margin-top:4px;">'
                                     f'차이: {diff_sign}{diff_val:,.0f}<br>'
                                     f'비율: {ratio_sign}{ratio_val:.1f}%</div>')
                    past_box_cols[i].markdown(f"""
<div style="background:{past_bg[ci]}; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid {past_bd[ci]};">
<div style="font-size:0.85rem; color:{past_tx[ci]}; font-weight:600;">{y} 실적</div>
<div style="font-size:1.5rem; font-weight:700; color:#1f2937;">{total:,}</div>
{diff_html}
</div>""", unsafe_allow_html=True)
                st.caption("※ Y-1(전년도) 대비 차이·비율 표시")

            # ── 연도별 합산 비교표용 데이터 수집 ──
            yearly_summary_rows = []
            all_year_dfs_for_download = []  # 일괄 다운로드용
            rolling_3yr_estimates = {}  # 롤링 3년평균용 누적 추정값

            for sim_pred_year in sorted(sim_pred_years):
                st.markdown(f"#### 📅 {sim_pred_year}년 예측")

                # ── 기온 시나리오 계산 (검침기온 기반, 연도별, 롤링 3년평균) ──
                all_scenarios = _compute_temp_scenarios(meter_temp_monthly, years_all, sim_pred_year,
                                                        prev_3yr_estimates=rolling_3yr_estimates,
                                                        temp_col="검침기온")
                # 이번 연도의 3년평균 결과를 다음 연도 계산에 사용하도록 저장
                if "3년 평균" in all_scenarios:
                    rolling_3yr_estimates[sim_pred_year] = all_scenarios["3년 평균"]
                selected_scenarios = {}
                for ui_name in sim_temp_scenarios:
                    if ui_name in all_scenarios:
                        selected_scenarios[ui_name] = all_scenarios[ui_name]

                # ── 기온실적 테이블 ──
                with st.expander(f"📊 {sim_pred_year}년 검침기온 실적 및 시나리오 기온 테이블", expanded=False):
                    temp_table_rows = []
                    for y in sorted(years_all):
                        if y < 2020:
                            continue
                        row_data = {"구분": str(y)}
                        for m in range(1, 13):
                            val = meter_temp_monthly[(meter_temp_monthly["연"] == y) & (meter_temp_monthly["월"] == m)]["검침기온"]
                            row_data[f"{m}월"] = round(float(val.values[0]), 1) if not val.empty else None
                        temp_table_rows.append(row_data)
                    for sc_name, sc_temps in selected_scenarios.items():
                        row_data = {"구분": sc_name}
                        for m in range(1, 13):
                            v = sc_temps.get(m, np.nan)
                            row_data[f"{m}월"] = round(v, 1) if not np.isnan(v) else None
                        temp_table_rows.append(row_data)
                    temp_table_df = pd.DataFrame(temp_table_rows)
                    _render_temp_table(temp_table_df, "구분")

                # ── 시나리오별 예측 수행 ──
                result_df = pd.DataFrame({"월": range(1, 13)})
                result_df["Year_Month"] = result_df["월"].apply(lambda m: f"{sim_pred_year}-{m:02d}")

                scenario_totals = {}  # {시나리오명: 연간합계}

                for sc_name, sc_temps in selected_scenarios.items():
                    temps_arr = np.array([sc_temps.get(m, np.nan) for m in range(1, 13)], dtype=float)
                    result_df[f"{sc_name}\n기온"] = temps_arr

                    if sim_model == "Poly-3 단일":
                        y_pred_sim, _, _, _ = fit_poly3(x_train_sim, y_train_sim, temps_arr)
                    elif sim_model == "분리·3차식" and has_split3:
                        y_pred_sim = predict_piecewise_seasonal(models_split3, temps_arr)
                    elif sim_model == "분리·2차식" and has_split2:
                        y_pred_sim = predict_piecewise_seasonal(models_split2, temps_arr)
                    else:
                        y_pred_sim, _, _, _ = fit_poly3(x_train_sim, y_train_sim, temps_arr)

                    y_pred_sim = np.clip(np.rint(y_pred_sim).astype(np.int64), 0, None)
                    result_df[sc_name] = y_pred_sim
                    scenario_totals[sc_name] = int(np.nansum(y_pred_sim))

                # yearly summary row
                yr_row = {"Year": sim_pred_year}
                if has_base:
                    yr_row[f"{latest_actual_year} 실적"] = base_total
                for sc_name, sc_total in scenario_totals.items():
                    yr_row[sc_name] = sc_total
                yearly_summary_rows.append(yr_row)

                # ── 숫자 박스 (연간 총량 + 실적 대비 차이/비율) ──
                st.markdown(f"**📊 {sim_pred_year}년 검침기온 시나리오별 연간 총량 ({sim_model})**")
                if has_base:
                    st.caption(f"※ {latest_actual_year}년 실적 대비 차이·비율 표시")

                n_boxes = len(scenario_totals) + (1 if has_base else 0)
                box_cols = st.columns(n_boxes)
                col_idx = 0

                # 실적 박스
                if has_base:
                    box_cols[col_idx].markdown(f"""
<div style="background:#dbeafe; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid #3b82f6;">
<div style="font-size:0.85rem; color:#1e40af; font-weight:600;">{latest_actual_year} 실적</div>
<div style="font-size:1.5rem; font-weight:700; color:#1e3a5f;">{base_total:,.0f}</div>
</div>""", unsafe_allow_html=True)
                    col_idx += 1

                # 시나리오 박스
                sc_colors = ["#f0fdf4", "#fef3c7", "#fce7f3", "#ede9fe", "#e0f2fe"]
                sc_borders = ["#22c55e", "#f59e0b", "#ec4899", "#8b5cf6", "#0ea5e9"]
                sc_text_colors = ["#166534", "#92400e", "#9d174d", "#5b21b6", "#0c4a6e"]
                for i, (sc_name, total) in enumerate(scenario_totals.items()):
                    ci = i % len(sc_colors)
                    # 차이/비율 계산
                    diff_html = ""
                    if has_base and base_total > 0:
                        diff_val = total - base_total
                        ratio_val = (total / base_total - 1) * 100
                        diff_sign = "+" if diff_val >= 0 else ""
                        ratio_sign = "+" if ratio_val >= 0 else ""
                        diff_color = "#dc2626" if diff_val < 0 else "#166534"
                        diff_html = (f'<div style="font-size:0.75rem; color:{diff_color}; margin-top:4px;">'
                                     f'차이: {diff_sign}{diff_val:,.0f}<br>'
                                     f'비율: {ratio_sign}{ratio_val:.1f}%</div>')

                    box_cols[col_idx].markdown(f"""
<div style="background:{sc_colors[ci]}; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid {sc_borders[ci]};">
<div style="font-size:0.85rem; color:{sc_text_colors[ci]}; font-weight:600;">{sc_name}</div>
<div style="font-size:1.5rem; font-weight:700; color:#1f2937;">{total:,}</div>
{diff_html}
</div>""", unsafe_allow_html=True)
                    col_idx += 1

                # ── 그래프 ──
                chart_cols = list(scenario_totals.keys())

                # 실적 연도 데이터도 그래프에 표시
                actual_year_data = merged[merged["연"] == sim_pred_year]
                has_actual_chart = False
                if not actual_year_data.empty and prod in actual_year_data.columns:
                    act_vals = []
                    for m in range(1, 13):
                        row = actual_year_data[actual_year_data["월"] == m]
                        if not row.empty and row[prod].values[0] > 0:
                            act_vals.append(float(row[prod].values[0]))
                        else:
                            act_vals.append(np.nan)
                    if any(not np.isnan(v) for v in act_vals):
                        result_df[f"{sim_pred_year} 실적"] = act_vals
                        chart_cols.insert(0, f"{sim_pred_year} 실적")
                        has_actual_chart = True

                # 실적도 그래프에 추가 (예측 연도 != 실적 연도일 때)
                if has_base and sim_pred_year != latest_actual_year and prod in base_actual_monthly:
                    base_vals = [base_actual_monthly[prod].get(m, np.nan) for m in range(1, 13)]
                    result_df[f"{latest_actual_year} 실적"] = base_vals
                    chart_cols.insert(0, f"{latest_actual_year} 실적")

                sim_line_colors = {}
                sim_line_colors[f"{latest_actual_year} 실적"] = "#1e3a8a"
                sim_line_colors[f"{sim_pred_year} 실적"] = "#64748b"
                palette = ["#22c55e", "#f59e0b", "#ec4899", "#8b5cf6", "#0ea5e9"]
                for i, sc_name in enumerate(scenario_totals.keys()):
                    sim_line_colors[sc_name] = palette[i % len(palette)]

                fig_sim = go.Figure()
                for col_name in chart_cols:
                    if col_name not in result_df.columns:
                        continue
                    is_actual = "실적" in col_name
                    fig_sim.add_trace(go.Scatter(
                        x=result_df["Year_Month"], y=result_df[col_name],
                        mode="lines+markers", name=col_name,
                        line=dict(color=sim_line_colors.get(col_name), width=2.5,
                                  dash="solid" if is_actual else None),
                        marker=dict(size=6),
                        hovertemplate="%{x}<br>" + col_name + ": %{y:,.0f}<extra></extra>",
                    ))
                fig_sim.update_layout(**CHART_LAYOUT)
                fig_sim.update_layout(
                    title=f"{prod} — {sim_pred_year}년 검침기온 시나리오별 예측 ({sim_model})",
                    yaxis_title="공급량 (MJ)", yaxis_rangemode="tozero",
                    margin=dict(t=50, b=70), height=450)
                st.plotly_chart(fig_sim, use_container_width=True, config=dict(displaylogo=False))

                # ── 월별 시나리오 ──
                actual_col_name = f"{latest_actual_year} 실적"
                st.markdown("**🗂️ 월별 시나리오**")
                diff_df_sim = result_df[["Year_Month"]].copy()
                if has_base and sim_pred_year != latest_actual_year:
                    diff_df_sim[actual_col_name] = result_df.get(f"{latest_actual_year} 실적", np.nan)
                if has_actual_chart:
                    diff_df_sim[f"{sim_pred_year} 실적"] = result_df[f"{sim_pred_year} 실적"]
                for sc_name in scenario_totals.keys():
                    diff_df_sim[sc_name] = result_df[sc_name]

                render_html_diff_table(diff_df_sim, "Year_Month",
                                       target_col=actual_col_name if has_base else None)

                # ── 다운로드 ──
                csv_sim = diff_df_sim.to_csv(index=False).encode("utf-8-sig")
                st.download_button(f"📥 {prod} {sim_pred_year}년 냉방용 시뮬레이션 결과 다운로드", data=csv_sim,
                                   file_name=f"냉방용_시뮬레이션_{prod}_{sim_pred_year}.csv",
                                   mime="text/csv", key=f"cool_dl_sim_{prod}_{sim_pred_year}")
                # 일괄 다운로드용 수집
                all_year_dfs_for_download.append(diff_df_sim.copy())

                st.markdown("---")

            # ── 연도별 시나리오 합산 (모든 예측 연도 한눈에) ──
            if len(yearly_summary_rows) > 1:
                st.markdown("**📊 연도별 시나리오 합산 비교**")
                yearly_out = pd.DataFrame(yearly_summary_rows)
                actual_col_name = f"{latest_actual_year} 실적"
                render_html_diff_table(yearly_out, "Year",
                                       target_col=actual_col_name if has_base else None)

            # ── 일괄 다운로드 (모든 예측 연도 통합) ──
            if all_year_dfs_for_download:
                combined_df = pd.concat(all_year_dfs_for_download, ignore_index=True)
                pred_years_str = "_".join(str(y) for y in sorted(sim_pred_years))

                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    csv_all = combined_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        f"📥 {prod} 전체 연도 냉방용 시뮬레이션 일괄 다운로드 (CSV)",
                        data=csv_all,
                        file_name=f"냉방용_시뮬레이션_{prod}_{pred_years_str}_전체.csv",
                        mime="text/csv",
                        key=f"cool_dl_sim_all_csv_{prod}")
                with dl_c2:
                    buf_xl = BytesIO()
                    with pd.ExcelWriter(buf_xl, engine="openpyxl") as writer:
                        for i, yr_df in enumerate(all_year_dfs_for_download):
                            yr_label = sorted(sim_pred_years)[i] if i < len(sim_pred_years) else f"sheet{i}"
                            yr_df.to_excel(writer, sheet_name=str(yr_label), index=False)
                        if len(yearly_summary_rows) > 1:
                            pd.DataFrame(yearly_summary_rows).to_excel(
                                writer, sheet_name="연도별합산", index=False)
                    st.download_button(
                        f"📥 {prod} 전체 연도 냉방용 시뮬레이션 일괄 다운로드 (Excel)",
                        data=buf_xl.getvalue(),
                        file_name=f"냉방용_시뮬레이션_{prod}_{pred_years_str}_전체.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"cool_dl_sim_all_xlsx_{prod}")

            st.markdown("---")


# ══════════════════════════════════════════════
# 학습 기간 추천 탭 추가 기능: 요인별 상관도 매트릭스
# ══════════════════════════════════════════════
# corr_matrix.py — 학습 데이터 기간 추천 탭용: 평균기온 기간 적합도 + 요인별 상관도 매트릭스
# app.py 와 같은 폴더에 두고 사용합니다.

# ── 요인 데이터 구글시트 (상관도 분석용) ──
FACTOR_SHEET_ID = "1DQ9tpJA3QSKLhRfbS_DVYQTxNb3xYvD-UbGC1ofnCiA"
FACTOR_SHEET_URL = f"https://docs.google.com/spreadsheets/d/{FACTOR_SHEET_ID}/export?format=csv&gid=0"

# (표준 컬럼명, 시트 헤더에 포함된 키워드)
_COL_KEYS = [
    ("총공급량", "공급량"), ("유효일수", "유효일수"),
    ("평균기온", "평균기온"), ("최저기온", "최저기온"), ("최고기온", "최고기온"),
    ("체감온도", "체감온도"),
    ("총인구수", "총인구수"), ("세대수", "세대수"), ("인구순이동", "순이동"),
    ("고령인구수", "고령인구"), ("소비자물가지수", "물가"), ("청구전", "청구전"),
]

FACTOR_ORDER = ["공급량", "평균기온", "최저기온", "최고기온", "체감온도",
                "유효일수", "총인구수", "세대수", "고령인구수", "인구순이동",
                "소비자물가지수", "청구전"]


@st.cache_data(ttl=1800)
def load_factor_sheet():
    """요인 시트 로드 → (DataFrame[연, 월, 각 요인], 에러메시지)"""
    try:
        resp = requests.get(FACTOR_SHEET_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception as e:
        return None, f"요인 시트 로드 실패: {e}"
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = next((c for c in raw.columns if c in ("날짜", "일자", "date", "Date")), raw.columns[0])
    out = pd.DataFrame({"날짜": pd.to_datetime(raw[date_col], errors="coerce")})
    for std, key in _COL_KEYS:
        col = next((c for c in raw.columns if key in c), None)
        if col is not None:
            out[std] = pd.to_numeric(
                raw[col].astype(str).str.replace(",", "").str.replace("%", ""), errors="coerce")
    out = out.dropna(subset=["날짜"])
    out["연"] = out["날짜"].dt.year.astype(int)
    out["월"] = out["날짜"].dt.month.astype(int)
    out = out.sort_values("날짜").drop_duplicates(["연", "월"]).reset_index(drop=True)
    return out, None


# ══════════════════════════════════════════════
# 공통 유틸
# ══════════════════════════════════════════════
def _heatmap(corr, height=520):
    labels = list(corr.columns)
    z = corr.values
    text = [[("" if np.isnan(v) else f"{v:.2f}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True,
        text=text, texttemplate="%{text}", textfont=dict(size=11),
        hovertemplate="%{y} × %{x}<br>상관계수 %{z:.3f}<extra></extra>",
        colorbar=dict(title="r")))
    fig.update_layout(
        height=height, margin=dict(t=20, b=40, l=20, r=20),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="bottom", tickangle=-35)
    return fig


# ══════════════════════════════════════════════
# 요인별 상관도 매트릭스 (기온 외 요인 포함)
# ══════════════════════════════════════════════
def render_factor_corr_matrix(merged, product):
    st.markdown("---")
    st.markdown("### 📐 상관도 매트릭스")
    st.caption(f"요인별(기온 외 요인 포함) · 대상 상품: {product} 월별 공급량(MJ) × 요인 시트(기온·인구·세대·물가·청구전 등)")

    factor_df, err = load_factor_sheet()
    if err or factor_df is None:
        st.warning(f"{err} — 구글시트가 '링크가 있는 모든 사용자 보기' 공유인지 확인해주세요.")
        return None

    base = merged[["연", "월", product]].rename(columns={product: "공급량"})
    df = base.merge(factor_df.drop(columns=["날짜", "총공급량"], errors="ignore"),
                    on=["연", "월"], how="inner")
    cols = [c for c in FACTOR_ORDER if c in df.columns]
    df = df.dropna(subset=["공급량"])
    if len(df) < 12 or len(cols) < 3:
        st.warning("요인 시트와 공급량이 겹치는 기간이 부족해 상관도를 계산할 수 없습니다.")
        return None
    st.caption(f"분석 기간 {int(df['연'].min())}-{int(df.loc[df['연'].idxmin(), '월']):02d} ~ "
               f"{int(df['연'].max())}-{int(df.loc[df['연'].idxmax(), '월']):02d} · 표본 {len(df)}개월")

    corr_p = df[cols].corr(method="pearson")
    st.plotly_chart(_heatmap(corr_p, height=600), use_container_width=True,
                    config=dict(displaylogo=False), key=f"factor_heatmap_p_{product}")

    # 공급량과의 상관 순위
    rank = pd.DataFrame({"Pearson r": corr_p["공급량"]}).drop(index="공급량")
    rank = rank.reindex(rank["Pearson r"].abs().sort_values(ascending=False).index)
    # 핵심 요약 (한 줄에 한 문장)
    temp_cols = [c for c in ["평균기온", "최저기온", "최고기온", "체감온도"] if c in cols]
    non_temp = [c for c in rank.index if c not in temp_cols]
    top = rank.index[:3].tolist()
    lines = [f"공급량과 상관이 가장 큰 요인은 {', '.join(top)} 순입니다."]
    if non_temp:
        nt = non_temp[0]
        lines.append(f"기온 외 요인 중에서는 {nt}(r={corr_p.loc['공급량', nt]:+.2f})이 가장 높습니다.")
    tt = [abs(corr_p.loc[x, y]) for i, x in enumerate(temp_cols) for y in temp_cols[i + 1:]]
    if tt and min(tt) >= 0.9:
        lines.append("기온 지표 4종은 서로 거의 같은 정보라 하나만 사용해도 충분합니다.")
    nt_pairs = [(abs(corr_p.loc[x, y]), x, y, corr_p.loc[x, y])
                for i, x in enumerate(non_temp) for y in non_temp[i + 1:]
                if not np.isnan(corr_p.loc[x, y]) and abs(corr_p.loc[x, y]) >= 0.9]
    nt_pairs.sort(reverse=True)
    if nt_pairs:
        _, x, y, v = nt_pairs[0]
        lines.append(f"{x}↔{y}({v:+.2f})처럼 추세 요인끼리 상관이 높아 함께 넣으면 공선성에 주의해야 합니다.")

    # 좌: 상관 순위표 / 우: 해석 (해석 박스는 표 머리글~하이라이트 행 높이에 맞춤)
    st.markdown("**공급량과의 상관 순위 (|Pearson r| 큰 순)**")
    st.caption("🟨 |상관계수| ≥ 0.9 는 하이라이트로 표시")
    hl_style = ' style="background-color:#fde68a; font-weight:bold;"'
    rank_rows, n_strong = "", 0
    for name, row in rank.iterrows():
        strong = any((not pd.isna(row[c])) and abs(row[c]) >= 0.9 for c in rank.columns)
        n_strong += int(strong)
        cells = f"<td{hl_style if strong else ''}>{name}</td>"
        for c in rank.columns:
            v = row[c]
            txt = "" if pd.isna(v) else f"{v:+.3f}"
            hl = hl_style if (not pd.isna(v) and abs(v) >= 0.9) else ""
            cells += f"<td{hl}>{txt}</td>"
        rank_rows += f"<tr>{cells}</tr>"
    rank_head = "".join(f"<th>{h}</th>" for h in ["요인"] + list(rank.columns))
    box_h = 40 + 38.5 * max(n_strong, 3)   # 머리글 1행 + 하이라이트 행 수
    col_tbl, col_txt = st.columns([1, 2])
    with col_tbl:
        st.markdown(
            f'<table class="centered-table" style="width:100%;"><thead><tr>{rank_head}</tr></thead>'
            f'<tbody>{rank_rows}</tbody></table>', unsafe_allow_html=True)
    with col_txt:
        st.markdown(
            f'<div style="background-color:rgba(28,131,225,0.1); color:rgb(0,66,128); border-radius:0.5rem; '
            f'padding:1rem; min-height:{box_h:.0f}px; line-height:1.7; box-sizing:border-box;">'
            f'<b>해석</b><br>' + "<br>".join(lines) + '</div>', unsafe_allow_html=True)
    return corr_p


# ══════════════════════════════════════════════
# 총 공급량 예측 탭
# ══════════════════════════════════════════════
TOTAL_COL = "총공급량"


@st.cache_data(ttl=1800)
def load_sheet1_bio():
    """Sheet 1 상품별 분배 표의 BIO가스 행. 행을 확인하지 못하면 None."""
    try:
        resp = requests.get(SHEET1_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None)
    except Exception:
        return None
    title_idx = _find_row_containing(raw, SUPPLY_TITLE_VARIANTS)
    if title_idx is None:
        return None
    header_idx = title_idx + 1
    bio_row = header_idx + N_HOUSING + 1 + BIO_SKIP_AFTER_N_OTHER + 1
    if bio_row >= len(raw):
        return None
    label = " ".join(str(v) for v in raw.iloc[bio_row, :DATA_START_COL] if pd.notna(v))
    if "BIO" not in label.upper() and "바이오" not in label:
        return None
    dates = pd.to_datetime(raw.iloc[header_idx, DATA_START_COL:], errors="coerce")
    valid_cols = [i for i, d in enumerate(dates) if pd.notna(d)]
    vals = pd.to_numeric(
        raw.iloc[bio_row, DATA_START_COL:].iloc[valid_cols].astype(str).str.replace(",", ""),
        errors="coerce").values
    return pd.Series(vals, index=pd.DatetimeIndex(dates.iloc[valid_cols]))


def get_complete_month_temp(temp_daily):
    """일수가 거의 다 찬 달(누락 2일 이하)만 월평균기온 계산 — 진행 중인 달 제외."""
    g = temp_daily.groupby(["연", "월"])["평균기온"].agg(["mean", "count"]).reset_index()
    days = pd.to_datetime(dict(year=g["연"], month=g["월"], day=1)).dt.days_in_month
    g = g[g["count"] >= days - 2]
    return g[["연", "월", "mean"]].rename(columns={"mean": "월평균기온"})


def render_temp_split_section(result, temps, temp_daily, temp_avg_years, lookup,
                              x_train, y_train):
    """[기온분리] 한 달을 두 구간(예: 1~15일 / 16~말일)으로 나눠 구간별 Δ°C를 적용.
    - 구간 Normal 기온 = 월 Normal 기온 + (학습 기온 연도의 구간 평균 − 월 평균)
    - 구간 공급량 = 월 Poly-3에 구간 기온을 넣은 값 × (구간 일수 ÷ 월 일수)
    - Δ가 모두 0이면 합계가 위 표의 Normal과 같아지도록 보정
    반환: 엑셀 저장용 DataFrame (계산하지 못하면 None)"""
    st.markdown('<div class="sub">✂️ 기온분리</div>', unsafe_allow_html=True)
    st.caption("한 달을 두 구간으로 나눠 서로 다른 Δ°C를 적용합니다. Δ°C는 Normal 기온 대비이며, +는 더 따뜻함입니다.")

    ym_list = [(int(y), int(m)) for y, m in zip(result["연"], result["월"])]
    dec_idx = next((i for i, (_, m) in enumerate(ym_list) if m == 12), 0)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        year, month = st.selectbox("분석 월", ym_list, index=dec_idx,
                                   format_func=lambda v: f"{v[0]}년 {v[1]}월", key="tot_split_ym")
    n_days = pd.Timestamp(year=year, month=month, day=1).days_in_month
    with c2:
        split_day = int(st.number_input("앞 구간 마지막 일", min_value=1, max_value=27, value=15,
                                        step=1, key="tot_split_day"))
    with c3:
        d_front = st.number_input(f"1~{split_day}일 Δ°C", value=2.0, step=0.1, format="%.1f",
                                  key="tot_split_d1")
    with c4:
        d_back = st.number_input(f"{split_day + 1}~{n_days}일 Δ°C", value=1.0, step=0.1, format="%.1f",
                                 key="tot_split_d2")

    # ── 학습 기온 연도의 구간별 평균 (월이 덜 끝난 해는 직전연도로 대체: 위 Normal 산출과 동일) ──
    front_vals, back_vals, used_years = [], [], []
    for y in sorted(temp_avg_years):
        use_y = y if (y, month) in lookup else (y - 1 if (y - 1, month) in lookup else None)
        if use_y is None:
            continue
        d = temp_daily[(temp_daily["연"] == use_y) & (temp_daily["월"] == month)]
        front = d[d["일자"].dt.day <= split_day]["평균기온"]
        back = d[d["일자"].dt.day > split_day]["평균기온"]
        if front.empty or back.empty:
            continue
        front_vals.append(float(front.mean()))
        back_vals.append(float(back.mean()))
        used_years.append(use_y)
    if not front_vals:
        st.warning("선택한 월의 일별 기온이 부족해 기온분리를 계산할 수 없습니다.")
        return None

    row = ym_list.index((year, month))
    days = np.array([split_day, n_days - split_day], dtype=float)
    weight = days / n_days
    hist = np.array([np.mean(front_vals), np.mean(back_vals)])
    month_temp = float(temps["Normal"][row])
    base_temp = month_temp + (hist - float(np.sum(hist * weight)))
    delta = np.array([d_front, d_back], dtype=float)
    new_temp = base_temp + delta

    def _predict(t):
        y_pred, _, _, _ = fit_poly3(x_train, y_train, np.asarray(t, dtype=float))
        return np.clip(y_pred, 0, None)

    month_normal = float(result["Normal"].iloc[row])
    base_raw = _predict(base_temp) * weight
    if base_raw.sum() <= 0:
        st.warning("예측값이 0 이하라 기온분리를 계산할 수 없습니다.")
        return None
    scale = month_normal / base_raw.sum()
    base_q = base_raw * scale
    new_q = _predict(new_temp) * weight * scale
    split_total = float(new_q.sum())
    diff_total = split_total - month_normal

    # ── 월 합계 비교 박스 ──
    def _box(col, title, value, bg, border):
        sub = "" if title == "Normal" else (
            f"Normal 대비 {value - month_normal:+,.0f} ({(value / month_normal - 1) * 100:+.1f}%)")
        col.markdown(
            f'<div style="background:{bg}; border-radius:8px; padding:12px 16px; text-align:center; '
            f'border:2px solid {border};"><div style="font-size:0.85rem; font-weight:600;">{title}</div>'
            f'<div style="font-size:1.4rem; font-weight:700; color:#1f2937;">{value:,.0f}</div>'
            f'<div style="font-size:0.75rem; margin-top:4px;">{sub}&nbsp;</div></div>', unsafe_allow_html=True)

    st.markdown(f"**📊 {year}년 {month}월 총 공급량 비교 (MJ)**")
    b1, b2, b3, b4 = st.columns(4)
    _box(b1, "Normal", month_normal, "#F3F4F6", "#9AA3AF")
    _box(b2, f"기온분리 (Δ{d_front:+.1f} / Δ{d_back:+.1f}℃)", split_total, "#E8F1FD", "#1A73E8")
    _box(b3, "Best (월 전체)", float(result["Best"].iloc[row]), "#F5F8FC", "#9DC0EE")
    _box(b4, "Conservative (월 전체)", float(result["Conservative"].iloc[row]), "#F9FAFB", "#C5CCD6")
    st.write("")

    # ── 구간별 표 ──
    labels = [f"{month}월 1~{split_day}일", f"{month}월 {split_day + 1}~{n_days}일"]
    rows = []
    for i in range(2):
        rows.append({
            "구간": labels[i], "일수": f"{int(days[i])}",
            "Normal 기온": f"{base_temp[i]:.1f}", "Δ°C": f"{delta[i]:+.1f}", "적용 기온": f"{new_temp[i]:.1f}",
            "Normal": int(round(base_q[i])), "기온분리": int(round(new_q[i])),
            "증감": int(round(new_q[i] - base_q[i])),
            "증감률": f"{(new_q[i] / base_q[i] - 1) * 100:+.1f}%" if base_q[i] > 0 else "-",
        })
    avg_delta = float(np.sum(delta * weight))
    rows.append({
        "구간": "합계", "일수": f"{n_days}",
        "Normal 기온": f"{month_temp:.1f}", "Δ°C": f"{avg_delta:+.2f}",
        "적용 기온": f"{month_temp + avg_delta:.1f}",
        "Normal": int(round(month_normal)), "기온분리": int(round(split_total)),
        "증감": int(round(diff_total)),
        "증감률": f"{(split_total / month_normal - 1) * 100:+.1f}%",
    })
    out = pd.DataFrame(rows)
    render_centered_table(out, int_cols=["Normal", "기온분리", "증감"], extra_class="gray-head")

    # ── 12월 예상실적 적용 버튼 (표의 Normal / 기온분리 열 아래) ──
    if year == CMP_YEAR and month == 12:
        split_label = (f"기온분리 1–{split_day}일 {d_front:+.1f}℃, "
                       f"{split_day + 1}–{n_days}일 {d_back:+.1f}℃")
        applied = st.session_state.get("dec_apply_2026")
        current = {"Normal": month_normal, split_label: split_total}
        if applied and not (applied["label"] in current
                            and abs(applied["mj"] - current[applied["label"]]) < 0.5):
            # 선택한 뒤 값이 바뀌면 예전 값이 쓰이지 않도록 선택 해제
            st.session_state.pop("dec_apply_2026", None)
            applied = None
            st.warning("값이 바뀌어 12월 선택이 해제되었습니다. Normal 또는 기온분리를 다시 선택해주세요.")
        btn_cols = st.columns(len(out.columns))
        for col_name, value, label, key in (
                ("Normal", month_normal, "Normal", "btn_apply_normal"),
                ("기온분리", split_total, split_label, "btn_apply_split")):
            on = bool(applied) and applied["label"] == label and abs(applied["mj"] - value) < 0.5
            btn_cols[out.columns.get_loc(col_name)].button(
                "✔ 적용됨" if on else f"{col_name} 적용", key=key,
                type="primary" if on else "secondary", use_container_width=True,
                on_click=_apply_dec_value, args=(value, label))
        st.caption("☝️ Normal 또는 기온분리 중 하나를 선택해야 아래 '2026년 실적 비교'가 표시됩니다.")

    year_normal = float(result[result["연"] == year]["Normal"].sum())
    n_months = int((result["연"] == year).sum())
    period = "연간" if n_months == 12 else "예측기간"
    st.info(f"{month}월에만 기온분리를 적용하면 {year}년 {period} 합계는 "
            f"{year_normal:,.0f} → {year_normal + diff_total:,.0f} MJ ({diff_total:+,.0f} MJ) 입니다. "
            f"(다른 달은 Normal)")
    st.caption(f"※ 구간 기온 기준: {', '.join(str(y) for y in used_years)}년 {month}월 일별 평균기온. "
               "구간 공급량은 월 단위 3차식을 일수 비율로 나눈 추정치입니다(일별 모형 아님). "
               "합계 행의 Δ°C는 일수 가중평균입니다.")
    return out


# ══════════════════════════════════════════════
# 상세 기온분리 (실적 + 기상청 최저·최고 예보 + Normal/Δ°C)
# ══════════════════════════════════════════════
# 기상청 주간예보(최저/최고) 기본 입력값 — 2026-12-07 기준. 화면에서 직접 수정할 수 있음.
DETAIL_FCST_DEFAULT = {
    (2026, 12, 7): (12, 15), (2026, 12, 8): (12, 15), (2026, 12, 9): (8, 8),
    (2026, 12, 10): (7, 11), (2026, 12, 11): (6, 12), (2026, 12, 12): (3, 12),
    (2026, 12, 13): (3, 10), (2026, 12, 14): (1, 7), (2026, 12, 15): (-4, 8),
    (2026, 12, 16): (0, 9), (2026, 12, 17): (2, 10), (2026, 12, 18): (1, 10),
    (2026, 12, 19): (0, 9), (2026, 12, 20): (-1, 8),
}


DETAIL_APPLY_KEY = "dec_apply_detail_2026"   # 상세 기온분리 전용 (기온분리의 dec_apply_2026과 별개)


def _apply_detail_value(mj, label):
    st.session_state[DETAIL_APPLY_KEY] = {"mj": float(mj), "label": label}


@st.cache_data(ttl=600)
def load_daily_supply_series():
    """Sheet2 일별 공급량(MJ) 전체 → {날짜(Timestamp): MJ}. 비어 있는 날은 제외."""
    try:
        resp = requests.get(SHEET2_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception:
        return {}
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = next((c for c in raw.columns if c in ["일자", "날짜", "date", "Date"]), None)
    mj_col = next((c for c in raw.columns if "공급량" in c and "MJ" in c.upper()), None)
    if date_col is None or mj_col is None:
        return {}
    df = pd.DataFrame({
        "일자": pd.to_datetime(raw[date_col], errors="coerce"),
        "v": pd.to_numeric(raw[mj_col].astype(str).str.replace(",", ""), errors="coerce"),
    }).dropna()
    df = df[df["v"] > 0].drop_duplicates("일자", keep="last")
    return {pd.Timestamp(d): float(v) for d, v in zip(df["일자"], df["v"])}


@st.cache_data(show_spinner=False, max_entries=20)
def _read_forecast_image(data):
    """주간예보 캡처(날짜 + 파란 최저 + 빨간 최고) → {(월, 일): (최저, 최고)}"""
    import re
    from io import BytesIO
    import numpy as np
    import pytesseract
    from PIL import Image, ImageOps
    from scipy import ndimage

    img = Image.open(BytesIO(data)).convert("RGB")
    s = min(4.0, max(1.0, 2058 / img.width))
    img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    words = pytesseract.image_to_data(ImageOps.grayscale(img), config="--psm 11",
                                      output_type=pytesseract.Output.DICT)
    dates = []
    for t, x, y, w, h in zip(words["text"], words["left"], words["top"], words["width"], words["height"]):
        m = re.fullmatch(r"(1[0-2]|0?[1-9])[.,/](3[01]|[12]\d|0?[1-9])[.,]?", t.strip())
        if m:
            dates.append((int(m[1]), int(m[2]), x, y, w, h))

    hsv = np.asarray(img.convert("HSV")).astype(int)
    H, S, V = hsv[..., 0] * 360 / 255, hsv[..., 1], hsv[..., 2]
    masks = {"blue": (H > 195) & (H < 250) & (S > 140) & (V > 120),
             "red": ((H < 15) | (H > 345)) & (S > 160) & (V > 120)}

    def rightmost_number(mask, x0, x1, y0, y1):
        sub = mask[y0:y1, x0:x1]
        lab, n = ndimage.label(sub)
        boxes = sorted(((o[1].start, o[1].stop, o[0].start, o[0].stop)
                        for o in ndimage.find_objects(lab)), key=lambda b: b[0])
        groups = []
        for bx in boxes:
            if groups and bx[0] - max(p[1] for p in groups[-1]) < 24:
                groups[-1].append(bx)
            else:
                groups.append([bx])
        for g in reversed(groups):
            tall = max(p[3] - p[2] for p in g)
            if tall < 18:
                continue
            digits = [p for p in g if p[3] - p[2] > 0.75 * tall]
            a, b = min(p[0] for p in digits), max(p[1] for p in digits)
            c, d = min(p[2] for p in digits), max(p[3] for p in digits)
            minus = any(p[1] <= a + 1 and p[3] - p[2] < 0.35 * tall and p[1] - p[0] > p[3] - p[2]
                        and c + 0.25 * tall < (p[2] + p[3]) / 2 < d - 0.2 * tall for p in g)
            crop = np.where(sub[c:d, a:b], 0, 255).astype("uint8")
            pic = ImageOps.expand(Image.fromarray(crop), border=30, fill=255)
            for psm in (7, 13, 10):
                txt = pytesseract.image_to_string(
                    pic, config=f"--psm {psm} -c tessedit_char_whitelist=0123456789").strip()
                if re.fullmatch(r"\d{1,2}", txt):
                    return (-int(txt) if minus else int(txt)), x0 + min(p[0] for p in g)
        return None, None

    out = {}
    for mon, day, x, y, w, h in dates:
        same_row = [d[2] for d in dates if abs(d[3] - y) < 2 * h and d[2] > x + w]
        right = min(same_row) - w // 3 if same_row else img.width
        y0, y1 = max(0, y - int(1.7 * h)), min(img.height, y + int(1.25 * h))
        x0 = x + int((right - x) * 0.6)
        hi, hi_x = rightmost_number(masks["red"], x0, right, y0, y1)
        if hi is None:
            continue
        lo, _ = rightmost_number(masks["blue"], x0, hi_x - 2, y0, y1)
        if lo is not None and -40 <= lo <= hi <= 50:
            out[(mon, day)] = (lo, hi)
    return out


_PASTE_JS = """
<script>
const doc = window.parent.document;
if (window.parent.__fcPaste) doc.removeEventListener('paste', window.parent.__fcPaste);
window.parent.__fcPaste = (e) => {
  const file = [...(e.clipboardData?.files || [])].find(f => f.type.startsWith('image/'));
  const input = doc.querySelector('.st-key-tot_fc_img_box input[type=file]');
  if (!file || !input) return;
  const dt = new DataTransfer();
  dt.items.add(new File([file], 'capture.png', {type: file.type}));
  input.files = dt.files;
  input.dispatchEvent(new Event('change', {bubbles: true}));
  e.preventDefault();
};
doc.addEventListener('paste', window.parent.__fcPaste);
</script>
"""


def _apply_forecast_image(year, month, current, parsed):
    store = st.session_state.setdefault("tot_fc_img_vals", {})
    for d, v in current.items():          # 화면에서 이미 고친 값은 유지
        store[(year, month, d)] = v
    for d, v in parsed.items():           # 캡처에서 읽은 값으로 덮어쓰기
        store[(year, month, d)] = v
    st.session_state["tot_fc_img_ver"] = st.session_state.get("tot_fc_img_ver", 0) + 1
    st.session_state["tot_fc_img_msg"] = f"✅ {len(parsed)}일치 최저·최고기온을 표에 입력했습니다."


# 공공데이터포털(serviceKey) / 기상청 API허브(authKey) — 같은 응답 형식, 주소와 인증키 이름만 다름
KMA_URLS = {
    "hub": ("https://apihub.kma.go.kr/api/typ02/openApi/MidFcstInfoService/getMidTa",
            "https://apihub.kma.go.kr/api/typ02/openApi/VilageFcstInfoService_2.0/getVilageFcst", "authKey"),
    "data": ("https://apis.data.go.kr/1360000/MidFcstInfoService/getMidTa",
             "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst", "serviceKey"),
}
KMA_DEFAULT_REG = "11H10701"     # 중기기온 예보구역 코드 (대구) — 화면에서 수정 가능
KMA_DEFAULT_NX, KMA_DEFAULT_NY = 89, 90   # 단기예보 격자 (대구 중구) — 화면에서 수정 가능


def _kma_secret_key():
    try:
        return str(st.secrets.get("KMA_KEY", "") or st.secrets.get("KMA_SERVICE_KEY", "") or "").strip()
    except Exception:
        return ""


def _kma_service_key():
    return _kma_secret_key() or str(st.session_state.get("kma_key_input", "")).strip()


def _kma_items(resp):
    """공공데이터포털 JSON 응답 → item 리스트 (오류 응답이면 예외)"""
    try:
        j = resp.json()
    except Exception:
        raise RuntimeError(f"응답을 해석하지 못했습니다: {resp.text[:120]}")
    head = j.get("response", {}).get("header", {})
    if str(head.get("resultCode", "00")) != "00":
        raise RuntimeError(f"{head.get('resultMsg', '오류')} (코드 {head.get('resultCode')})")
    items = j.get("response", {}).get("body", {}).get("items", {})
    items = items.get("item", []) if isinstance(items, dict) else []
    return items if isinstance(items, list) else [items]


def _kma_fetch_forecast(key, reg_id, nx, ny, now=None, source="hub"):
    """기상청 단기예보(오늘~3일 뒤) + 중기기온예보(3~10일 뒤)에서 일별 최저·최고기온을 가져옴.
    반환: ({Timestamp(날짜): (최저, 최고)}, 안내문구)"""
    from urllib.parse import unquote
    key = unquote(key)
    mid_url, short_url, key_name = KMA_URLS.get(source, KMA_URLS["hub"])
    now = now or pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    today = now.normalize()
    out, notes = {}, []

    # ① 중기기온: 발표(06시·18시) 후 3~10일
    tms = [t for t in (today + pd.Timedelta(hours=18), today + pd.Timedelta(hours=6),
                       today - pd.Timedelta(hours=6), today - pd.Timedelta(hours=18))
           if t <= now - pd.Timedelta(minutes=30)][:3]
    mid, mid_err = {}, None
    for tm in tms:
        try:
            r = requests.get(mid_url, params={key_name: key, "pageNo": 1, "numOfRows": 10,
                                                  "dataType": "JSON", "regId": reg_id,
                                                  "tmFc": tm.strftime("%Y%m%d%H%M")}, timeout=20)
            r.raise_for_status()
            items = _kma_items(r)
            if items:
                it = items[0]
                for n in range(3, 11):
                    lo, hi = it.get(f"taMin{n}"), it.get(f"taMax{n}")
                    if lo not in (None, "") and hi not in (None, ""):
                        mid[tm.normalize() + pd.Timedelta(days=n)] = (float(lo), float(hi))
                if mid:
                    notes.append(f"중기 {tm:%m/%d %H시} 발표")
                    break
        except Exception as e:
            mid_err = e
    out.update(mid)

    # ② 단기예보: 오늘~3일 뒤 (TMN·TMX) — 중기보다 우선
    try:
        bd, bt = (today, "0200") if now.hour >= 3 else (today - pd.Timedelta(days=1), "2300")
        r = requests.get(short_url, params={key_name: key, "pageNo": 1, "numOfRows": 1500,
                                                "dataType": "JSON", "base_date": bd.strftime("%Y%m%d"),
                                                "base_time": bt, "nx": int(nx), "ny": int(ny)}, timeout=20)
        r.raise_for_status()
        tmn, tmx = {}, {}
        for it in _kma_items(r):
            d = pd.Timestamp(str(it.get("fcstDate")))
            if it.get("category") == "TMN":
                tmn[d] = float(it["fcstValue"])
            elif it.get("category") == "TMX":
                tmx[d] = float(it["fcstValue"])
        short = {d: (tmn[d], tmx[d]) for d in tmn if d in tmx}
        out.update(short)
        if short:
            notes.append(f"단기 {bd:%m/%d} {bt[:2]}시 발표")
    except Exception as e:
        if not out:
            raise RuntimeError(f"단기예보도 가져오지 못했습니다: {e}" + (f" / 중기: {mid_err}" if mid_err else ""))
    if not out and mid_err:
        raise RuntimeError(f"중기예보를 가져오지 못했습니다: {mid_err}")
    return out, " · ".join(notes)


def _load_kma_forecast(year, month, last_actual, current):
    """'기상청 예보 불러오기' 버튼 콜백 → 표 입력값(tot_fc_img_vals)에 채움"""
    key = _kma_service_key()
    if not key:
        st.session_state["kma_err"] = ("기상청 인증키가 없습니다. 아래 '연결 설정'에 인증키를 입력하거나 "
                                       "앱 Secrets에 KMA_KEY로 등록해주세요.")
        return
    try:
        got, note = _kma_fetch_forecast(
            key, st.session_state.get("kma_reg", KMA_DEFAULT_REG),
            st.session_state.get("kma_nx", KMA_DEFAULT_NX), st.session_state.get("kma_ny", KMA_DEFAULT_NY),
            source="hub" if str(st.session_state.get("kma_src", "기상청 API허브")).startswith("기상청") else "data")
    except Exception as e:
        st.session_state["kma_err"] = f"기상청 예보를 가져오지 못했습니다: {e}"
        return
    n_days = pd.Timestamp(year=year, month=month, day=1).days_in_month
    parsed = {d.day: v for d, v in got.items()
              if d.year == year and d.month == month and last_actual < d.day <= n_days}
    if not parsed:
        st.session_state["kma_err"] = (f"가져온 예보 중 {month}월 {last_actual + 1}일 이후 날짜가 없습니다. "
                                       "분석 월과 실적 마지막 일을 확인해주세요.")
        return
    _apply_forecast_image(year, month, current, parsed)
    st.session_state["tot_fc_img_msg"] = (f"✅ 기상청 예보 {len(parsed)}일치({month}월 {min(parsed)}~{max(parsed)}일)를 "
                                          f"표에 입력했습니다. ({note})")


def _render_forecast_image_input(year, month, last_actual, current):
    ver = st.session_state.get("tot_fc_img_ver", 0)
    msg = st.session_state.pop("tot_fc_img_msg", None)
    if msg:
        st.success(msg)
    st.markdown("<style>"
                '.st-key-tot_fc_img_box [data-testid="stFileUploaderDropzone"]{background:#E5E7EB;'
                'border:2px dashed #6B7280;border-radius:10px;padding:1.1rem 1rem;}'
                '.st-key-tot_fc_img_box [data-testid="stFileUploaderDropzone"]:hover{background:#D1D5DB;}'
                "</style>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:1.15rem;font-weight:800;color:#111827;margin:0.2rem 0 0.1rem 0;">'
                '📷 주간예보 입력</div>', unsafe_allow_html=True)
    err = st.session_state.pop("kma_err", None)
    if err:
        st.error(err)
    k1, k2 = st.columns([2, 3])
    with k1:
        st.button("🌐 기상청 예보 자동 불러오기 (단기+중기)", type="primary", key="btn_kma_load",
                  on_click=_load_kma_forecast, args=(year, month, last_actual, current),
                  use_container_width=True)
    with k2:
        st.caption("기상청 단기예보(오늘~3일 뒤) + 중기기온예보(3~10일 뒤)의 최저·최고를 표에 채웁니다. "
                   "11일 뒤부터는 없어서 캡처 또는 Normal+Δ°C를 사용합니다.")
    with _sub_expander("⚙️ 기상청 연결 설정 (인증키 · 지역)", expanded=False):
        st.radio("인증키 종류", ["기상청 API허브 (authKey · 앱스크립트에서 쓰는 키)", "공공데이터포털 (serviceKey)"],
                 horizontal=True, key="kma_src")
        if _kma_secret_key():
            st.caption("앱 Secrets(KMA_KEY)에 인증키가 등록되어 있습니다.")
        else:   # 위젯을 항상 그려야 입력한 값이 유지됨
            st.text_input("인증키 (또는 앱 Secrets에 KMA_KEY로 등록)", type="password", key="kma_key_input")
        z1, z2, z3 = st.columns(3)
        z1.text_input("중기기온 예보구역 코드 (대구)", value=KMA_DEFAULT_REG, key="kma_reg")
        z2.number_input("단기예보 격자 X (nx)", value=KMA_DEFAULT_NX, step=1, key="kma_nx")
        z3.number_input("단기예보 격자 Y (ny)", value=KMA_DEFAULT_NY, step=1, key="kma_ny")
    with st.container(key="tot_fc_img_box"):
        up = st.file_uploader(
            "주간예보 캡처로 자동 입력 — 캡처 후 이 화면에서 Ctrl+V, 또는 이미지를 끌어다 놓기",
            type=["png", "jpg", "jpeg"], key=f"tot_fc_img_{ver}")
    components.html(_PASTE_JS, height=0)
    if up is None:
        return
    try:
        with st.spinner("캡처에서 최저·최고기온을 읽는 중..."):
            found = _read_forecast_image(up.getvalue())
    except Exception as e:
        if type(e).__name__ in ("ModuleNotFoundError", "TesseractNotFoundError"):
            st.error("글자 인식 도구가 설치되지 않았습니다. 깃허브 저장소의 requirements.txt에 pytesseract, "
                     "packages.txt에 tesseract-ocr 이 있는지 확인한 뒤 앱을 Reboot 해주세요.")
        else:
            st.error(f"이미지를 읽지 못했습니다: {e}")
        return
    n_days = pd.Timestamp(year=year, month=month, day=1).days_in_month
    parsed = {d: v for (m, d), v in found.items() if m == month and last_actual < d <= n_days}
    if not parsed:
        if found:
            st.warning(f"읽은 날짜 중 {month}월 {last_actual + 1}일 이후가 없습니다. 분석 월과 실적 마지막 일을 확인해 주세요.")
        else:
            st.warning("날짜와 최저·최고기온을 찾지 못했습니다. 날짜와 기온이 모두 보이게 주간예보 부분만 다시 캡처해 주세요.")
        return
    p1, p2 = st.columns([3, 2])
    with p1:
        st.image(up, use_container_width=True)
    with p2:
        st.markdown(f"**읽은 값 {len(parsed)}일** — 캡처와 맞는지 확인하세요")
        days = sorted(parsed)
        st.dataframe(pd.DataFrame({
            "날짜": [f"{month}월 {d}일" for d in days],
            "최저(℃)": [parsed[d][0] for d in days],
            "최고(℃)": [parsed[d][1] for d in days],
        }), hide_index=True, use_container_width=True, height=35 * (len(days) + 1) + 3)
        st.button("⬇️ 아래 표에 적용", type="primary", key=f"tot_fc_img_apply_{ver}",
                  on_click=_apply_forecast_image, args=(year, month, current, parsed))


def render_detailed_temp_split(result, temp_daily, temp_avg_years, lookup, train_years):
    """[상세 기온분리] 한 달을 일 단위로 세 부분으로 나눠 월 총합을 계산.
    ① 실적이 있는 날 = 실제 공급량
    ② 최저·최고 예보가 있는 날 = 시트 이력으로 만든 환산식으로 평균기온 예측 → 일별 Poly-3
    ③ 나머지 날 = 학습 기온 연도의 같은 날짜 평균기온(Normal) + 선택한 Δ°C → 일별 Poly-3"""
    st.markdown('<div class="sub">🔬 상세 기온분리</div>', unsafe_allow_html=True)
    st.caption("① 실적은 그대로 · ② 기상청 최저·최고 예보가 있는 날은 평균기온을 예측해 계산 · "
               "③ 그 이후 날짜는 Normal 기온에 선택한 Δ°C를 더해 계산한 뒤 월 총합을 구합니다.")

    if "공급량_MJ" not in temp_daily.columns:
        st.warning("일별 공급량 열을 찾지 못해 상세 기온분리를 계산할 수 없습니다.")
        return None

    ym_list = list(dict.fromkeys((int(y), int(m)) for y, m in zip(result["연"], result["월"])))
    dec_idx = ym_list.index((2026, 12)) if (2026, 12) in ym_list else 0
    c1, c2, c3 = st.columns(3)
    with c1:
        year, month = st.selectbox("분석 월", ym_list, index=dec_idx,
                                   format_func=lambda v: f"{v[0]}년 {v[1]}월", key="tot_detail_ym")
    n_days = pd.Timestamp(year=year, month=month, day=1).days_in_month

    actual_map = {d: v for d, v in load_daily_supply_series().items()
                  if d.year == year and d.month == month}
    auto_last = min(max((d.day for d in actual_map), default=0), n_days)
    with c2:
        last_actual = int(st.number_input(
            "실적 마지막 일", min_value=0, max_value=n_days, value=auto_last, step=1,
            key=f"tot_detail_last_{year}_{month}",
            help="이 날짜까지는 실제 공급량을 사용합니다. 기본값은 시트에 실적이 있는 마지막 날입니다."))
    fc_known = {**DETAIL_FCST_DEFAULT, **st.session_state.get("tot_fc_img_vals", {})}
    fc_ver = st.session_state.get("tot_fc_img_ver", 0)
    default_fc_end = max([d for (y, m, d) in fc_known if (y, m) == (year, month)] + [last_actual])
    with c3:
        fc_end = int(st.number_input(
            "예보(최저·최고) 마지막 일", min_value=last_actual, max_value=n_days,
            value=min(max(default_fc_end, last_actual), n_days), step=1,
            key=f"tot_detail_fcend_{year}_{month}_{last_actual}_{fc_ver}",
            help="최저·최고기온을 입력하는 마지막 날짜입니다. 이 다음 날부터는 Normal 기온 + Δ°C로 계산합니다."))

    # ── 일별 모델 (학습 연도의 일별 기온↔공급량) ──
    d_train = temp_daily[temp_daily["연"].isin(train_years)]
    d_train = d_train[d_train["공급량_MJ"].notna() & (d_train["공급량_MJ"] > 0)]
    if len(d_train) < 30:
        st.warning("학습 연도의 일별 공급량 데이터가 부족해 상세 기온분리를 계산할 수 없습니다.")
        return None
    xd = d_train["평균기온"].values.astype(float)
    yd = d_train["공급량_MJ"].values.astype(float)
    _, r2_daily, _, _ = fit_poly3(xd, yd, xd)

    def _predict(t):
        y_pred, _, _, _ = fit_poly3(xd, yd, np.asarray(t, dtype=float))
        return np.clip(y_pred, 0, None)

    # ── 최저·최고 → 평균기온 환산식: 시트의 일별 (최저, 최고, 평균기온) 이력으로 학습 ──
    # 분석 월 전후 1개월(예: 12월이면 11~1월) 날짜만 사용해 계절 특성을 반영
    near = {((month - 2) % 12) + 1, month, (month % 12) + 1}
    hist = pd.DataFrame()
    if {"최저", "최고"}.issubset(temp_daily.columns):
        hist = temp_daily[temp_daily["월"].isin(near)][["최저", "최고", "평균기온"]].dropna()
        hist = hist[hist["최저"] <= hist["최고"]]
    fit_ok = len(hist) >= 60
    w = None
    if fit_ok:
        # 평균기온 = 최저 + w × (최고 − 최저): 최저=최고인 날은 평균도 그 값이 되고, 평균은 항상 최저~최고 사이
        _dx = (hist["최고"] - hist["최저"]).values
        _dy = (hist["평균기온"] - hist["최저"]).values
        w = float(np.clip(np.sum(_dx * _dy) / np.sum(_dx ** 2), 0.0, 1.0)) if np.sum(_dx ** 2) > 0 else 0.5
        _pred = hist["최저"].values + w * _dx
        mae_fit = float(np.mean(np.abs(_pred - hist["평균기온"].values)))
        mae_simple = float(np.mean(np.abs((hist["최저"] + hist["최고"]).values / 2 - hist["평균기온"].values)))
        r2_fit = float(r2_score(hist["평균기온"].values, _pred))
    use_fit = fit_ok   # 시트 이력으로 만든 환산식을 기본으로 사용 (이력이 부족할 때만 (최저+최고)÷2)

    def _avg_temp(lo, hi):
        if use_fit:
            return float(lo + w * (hi - lo))
        return (lo + hi) / 2

    if not fit_ok:
        st.caption("시트에서 일별 최저·최고기온 이력을 충분히 읽지 못해 (최저+최고)÷2로 계산합니다.")

    # ── 일별 Normal 기온: 학습 기온 연도의 같은 날짜 평균 (월이 덜 끝난 해는 직전연도로 대체) ──
    used_years = []
    for y in sorted(temp_avg_years):
        use_y = y if (y, month) in lookup else (y - 1 if (y - 1, month) in lookup else None)
        if use_y is not None:
            used_years.append(use_y)
    ref = temp_daily[(temp_daily["연"].isin(used_years)) & (temp_daily["월"] == month)]
    normal_by_day = ref.groupby("일")["평균기온"].mean().to_dict()
    month_fallback = float(ref["평균기온"].mean()) if not ref.empty else np.nan
    if np.isnan(month_fallback):
        st.warning("선택한 월의 일별 기온이 부족해 상세 기온분리를 계산할 수 없습니다.")
        return None

    # ── ② 예보 입력표 (왼쪽) + 평균기온 예측 (오른쪽) ──
    fc_days = list(range(last_actual + 1, fc_end + 1))
    fc_lookup = {}
    img_box = st.container()
    if fc_days:
        st.markdown("**🌡️ 기상청 최저·최고기온 입력 → 평균기온 예측** (값은 직접 수정 가능 · 비워 두면 Normal + Δ°C로 계산)")
        edit_df = pd.DataFrame({
            "날짜": [f"{month}월 {d}일" for d in fc_days],
            "최저(℃)": [fc_known.get((year, month, d), (np.nan, np.nan))[0] for d in fc_days],
            "최고(℃)": [fc_known.get((year, month, d), (np.nan, np.nan))[1] for d in fc_days],
        }).astype({"최저(℃)": float, "최고(℃)": float})
        tbl_h = 35 * (len(fc_days) + 1) + 3
        left, right = st.columns([3, 2])
        with left:
            edited = st.data_editor(
                edit_df, hide_index=True, use_container_width=True, num_rows="fixed", height=tbl_h,
                key=f"tot_detail_editor_{year}_{month}_{last_actual}_{fc_end}_{fc_ver}",
                column_config={
                    "날짜": st.column_config.TextColumn(disabled=True),
                    "최저(℃)": st.column_config.NumberColumn(step=0.1, format="%.1f"),
                    "최고(℃)": st.column_config.NumberColumn(step=0.1, format="%.1f"),
                })
        for i, d in enumerate(fc_days):
            fc_lookup[d] = (edited.iloc[i]["최저(℃)"], edited.iloc[i]["최고(℃)"])
        pred_t = [(_avg_temp(float(lo), float(hi)) if pd.notna(lo) and pd.notna(hi) else np.nan)
                  for lo, hi in (fc_lookup[d] for d in fc_days)]
        pred_s = [(float(_predict([t])[0]) if pd.notna(t) else np.nan) for t in pred_t]
        with right:
            st.dataframe(pd.DataFrame({
                "평균기온 예측(℃)": [("-" if pd.isna(t) else f"{t:.1f}") for t in pred_t],
                "예측 공급량(MJ)": [("-" if pd.isna(v) else f"{v:,.0f}") for v in pred_s],
            }), hide_index=True, use_container_width=True, height=tbl_h)

    with img_box:
        _render_forecast_image_input(year, month, last_actual, dict(fc_lookup))

    # ── ③ 나머지 날짜: Normal 기온 + Δ°C (기온분리와 같은 입력 방식) ──
    rem_start = fc_end + 1
    split_day, d_front, d_back = n_days, 0.0, 0.0
    if rem_start <= n_days:
        st.markdown(f'<div class="sub">🌡️ {month}월 {rem_start}~{n_days}일 — Normal 기온에 더할 Δ°C</div>',
                    unsafe_allow_html=True)
        k = f"{year}_{month}_{rem_start}"
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.text_input("분석 구간", value=f"{year}년 {month}월 {rem_start}~{n_days}일", disabled=True,
                          key=f"tot_detail_range_{k}")
        with r2:
            split_day = int(st.number_input("앞 구간 마지막 일", min_value=rem_start, max_value=n_days,
                                            value=min(max(25, rem_start), n_days), step=1,
                                            key=f"tot_detail_split_{k}"))
        with r3:
            d_front = st.number_input(f"{rem_start}~{split_day}일 Δ°C", value=1.0, step=0.1, format="%.1f",
                                      key=f"tot_detail_d1_{k}")
        with r4:
            back_exists = split_day < n_days
            d_back = st.number_input(f"{split_day + 1}~{n_days}일 Δ°C" if back_exists else "뒤 구간 없음",
                                     value=1.0, step=0.1, format="%.1f", disabled=not back_exists,
                                     key=f"tot_detail_d2_{k}")
    else:
        st.info("예보 마지막 일이 말일이라 Normal + Δ°C로 계산할 날짜가 없습니다.")

    # ── 일별 계산 ──
    rows = []
    for d in range(1, n_days + 1):
        date = pd.Timestamp(year=year, month=month, day=d)
        t_min = t_max = normal_t = np.nan
        dlt = 0.0
        if d <= last_actual and date in actual_map:
            _ta = temp_daily[(temp_daily["연"] == year) & (temp_daily["월"] == month) & (temp_daily["일"] == d)]["평균기온"]
            kind, temp, supply = "실적", (float(_ta.iloc[0]) if len(_ta) and pd.notna(_ta.iloc[0]) else np.nan), actual_map[date]
        else:
            lo, hi = fc_lookup.get(d, (np.nan, np.nan))
            if pd.notna(lo) and pd.notna(hi):
                kind, temp = "예보", _avg_temp(float(lo), float(hi))
                t_min, t_max = float(lo), float(hi)
            else:
                dlt = float(d_front if d <= split_day else d_back)
                normal_t = float(normal_by_day.get(d, month_fallback))
                kind, temp = "Normal+Δ", normal_t + dlt
            supply = float(_predict([temp])[0])
        rows.append({"일": d, "구분": kind, "최저": t_min, "최고": t_max, "기온": temp,
                     "Normal기온": normal_t, "Δ": dlt, "공급량": supply,
                     "Normal참고": float(normal_by_day.get(d, month_fallback))})
    daily = pd.DataFrame(rows)

    def _rng(kind):
        ds = daily.loc[daily["구분"] == kind, "일"]
        return "" if ds.empty else f"{month}/{int(ds.min())}~{month}/{int(ds.max())}"

    sums = {k: float(daily.loc[daily["구분"] == k, "공급량"].sum()) for k in ["실적", "예보", "Normal+Δ"]}
    cnts = {k: int((daily["구분"] == k).sum()) for k in sums}
    month_total = float(daily["공급량"].sum())
    row_i = next((i for i, (y, m) in enumerate(zip(result["연"], result["월"]))
                  if int(y) == year and int(m) == month), None)
    month_normal = float(result["Normal"].iloc[row_i]) if row_i is not None else None

    # ── 12월 전체 박스: 실적 / 평균기온 예상 / 앞 구간 / 뒤 구간 / 합계 ──
    def _box(col, title, value, sub, bg, border):
        col.markdown(
            f'<div style="background:{bg}; border-radius:8px; padding:12px 10px; text-align:center; '
            f'border:2px solid {border};"><div style="font-size:0.85rem; font-weight:600;">{title}</div>'
            f'<div style="font-size:1.35rem; font-weight:700; color:#1f2937;">{value:,.0f}</div>'
            f'<div style="font-size:0.75rem; margin-top:4px;">{sub}&nbsp;</div></div>', unsafe_allow_html=True)

    rem_all = daily[daily["구분"] == "Normal+Δ"]
    boxes = []
    if cnts["실적"]:
        boxes.append(("실제 실적", sums["실적"], f"{_rng('실적')} · {cnts['실적']}일", "#F3F4F6", "#9AA3AF"))
    if cnts["예보"]:
        boxes.append(("평균기온 예상 공급량", sums["예보"], f"{_rng('예보')} · {cnts['예보']}일",
                      "#E8F1FD", "#1A73E8"))
    for grp, dlt, bg, bd in ((rem_all[rem_all["일"] <= split_day], d_front, "#F5F8FC", "#9DC0EE"),
                             (rem_all[rem_all["일"] > split_day], d_back, "#F9FAFB", "#C5CCD6")):
        if not grp.empty:
            boxes.append((f"{month}월 {int(grp['일'].min())}~{int(grp['일'].max())}일 공급량",
                          float(grp["공급량"].sum()), f"Δ{dlt:+.1f}℃ · {len(grp)}일", bg, bd))
    diff_total = None
    sub_total = ""
    if month_normal and month_normal > 0:
        diff_total = month_total - month_normal
        sub_total = f"Normal 대비 {diff_total:+,.0f} ({(month_total / month_normal - 1) * 100:+.1f}%)"

    def _render_boxes():
        st.markdown(f"**📊 {year}년 {month}월 상세 기온분리 — 총 공급량 (MJ)**")
        circled = ["①", "②", "③", "④", "⑤"]
        cols = st.columns(len(boxes) + 1)
        for i, (title, val, sub, bg, bd) in enumerate(boxes):
            _box(cols[i], f"{circled[i]} {title}", val, sub, bg, bd)
        _box(cols[-1], f"{month}월 합계", month_total, sub_total, "#EAF6EE", "#2E9E5B")
        st.write("")

    _render_boxes()

    # ── 구간표: 월 전체 (실제 실적 / 평균기온 예상 / Normal+Δ 구간 / 합계) ──
    def _seg(label, grp, delta_txt):
        tt = grp["기온"].dropna()
        return {"구간": label, "일수": f"{len(grp)}", "Normal 기온": f"{grp['Normal참고'].mean():.1f}",
                "Δ°C": delta_txt, "적용 기온": ("-" if tt.empty else f"{tt.mean():.1f}"),
                "공급량(MJ)": float(grp["공급량"].sum())}

    seg_rows = []
    g = daily[daily["구분"] == "실적"]
    if not g.empty:
        seg_rows.append(_seg(f"① 실제 실적 {month}월 {int(g['일'].min())}~{int(g['일'].max())}일", g, "-"))
    g = daily[daily["구분"] == "예보"]
    if not g.empty:
        seg_rows.append(_seg(f"② 평균기온 예상 {month}월 {int(g['일'].min())}~{int(g['일'].max())}일", g, "-"))
    n_i = 3
    for grp, dlt in ((rem_all[rem_all["일"] <= split_day], d_front), (rem_all[rem_all["일"] > split_day], d_back)):
        if not grp.empty:
            seg_rows.append(_seg(f"{['①','②','③','④','⑤'][n_i - 1]} {month}월 {int(grp['일'].min())}~{int(grp['일'].max())}일",
                                 grp, f"{dlt:+.1f}"))
            n_i += 1
    seg_rows.append(_seg(f"{month}월 합계", daily, "-"))
    render_centered_table(pd.DataFrame(seg_rows), int_cols=["공급량(MJ)"], extra_class="gray-head")

    if row_i is not None and diff_total is not None:
        year_normal = float(result[result["연"] == year]["Normal"].sum())
        n_months = int((result["연"] == year).sum())
        period = "연간" if n_months == 12 else "예측기간"
        st.info(f"{month}월에만 상세 기온분리를 적용하면 {year}년 {period} 합계는 "
                f"{year_normal:,.0f} → {year_normal + diff_total:,.0f} MJ ({diff_total:+,.0f} MJ) 입니다. "
                f"(다른 달은 Normal)")

    # ── 2026년 실적 비교 (상세 기온분리 12월 합계를 ③ 실적 추정 등 12월 예상실적으로 자동 사용) ──
    _compact_hr()
    if not (year == CMP_YEAR and month == 12):
        _compact_title("📊 2026년 실적 비교 _ 상세 기온분리")
        st.info("상세 기온분리의 분석 월을 '2026년 12월'로 선택하면 실적 비교가 표시됩니다.")
    else:
        detail_label = (f"상세 기온분리: 실적 1–{last_actual}일, 평균기온 예보 {last_actual + 1}–{fc_end}일, "
                        f"이후 Δ{d_front:+.1f}/{d_back:+.1f}℃")
        st.session_state[DETAIL_APPLY_KEY] = {"mj": float(month_total), "label": detail_label}
        _compact_title("📊 2026년 실적 비교 _ 상세 기온분리")
        render_plan_compare(applied=st.session_state[DETAIL_APPLY_KEY], key_suffix="_d")

    # ── 일별 그래프 ──
    colors = {"실적": "#6B7280", "예보": "#1A73E8", "Normal+Δ": "#9DC0EE"}
    fig = go.Figure()
    for kind, color in colors.items():
        sub = daily[daily["구분"] == kind]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            x=sub["일"], y=sub["공급량"], name=("Normal+Δ" if kind == "Normal+Δ" else kind),
            marker_color=color, customdata=np.round(sub["기온"].values.astype(float), 1),
            hovertemplate="%{x}일 %{y:,.0f} MJ<br>기온 %{customdata}℃<extra></extra>"))
    fig.update_layout(**CHART_LAYOUT)
    fig.update_layout(
        title=f"{year}년 {month}월 일별 공급량 (실적 + 예측)", xaxis_title="일", yaxis_title="공급량 (MJ)",
        xaxis=dict(dtick=1), barmode="stack", height=380, margin=dict(t=50, b=70, l=60, r=30))
    st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))

    with st.expander("🗂️ 일별 상세 (실적·예보·Normal 구분)", expanded=False):
        show = pd.DataFrame({
            "날짜": [f"{month}월 {int(d)}일" for d in daily["일"]],
            "구분": daily["구분"],
            "최저(℃)": ["" if pd.isna(v) else f"{v:.1f}" for v in daily["최저"]],
            "최고(℃)": ["" if pd.isna(v) else f"{v:.1f}" for v in daily["최고"]],
            "평균기온(℃)": ["" if pd.isna(v) else f"{v:.1f}" for v in daily["기온"]],
            "공급량(MJ)": daily["공급량"],
        })
        total_row = {"날짜": "합계", "구분": "", "최저(℃)": "", "최고(℃)": "", "평균기온(℃)": "",
                     "공급량(MJ)": month_total}
        show = pd.concat([show, pd.DataFrame([total_row])], ignore_index=True)
        render_centered_table(show, int_cols=["공급량(MJ)"], extra_class="gray-head")

    st.caption(f"※ 일별 3차식은 {fmt_years_corr(train_years)}의 일별 기온↔공급량으로 학습(R²={r2_daily:.3f})했고, "
               f"예보일 평균기온은 {'시트 이력으로 학습한 최저·최고 환산식' if use_fit else '(최저+최고)÷2'}으로 계산했습니다. "
               f"Normal 기온은 {', '.join(str(y) for y in used_years)}년 {month}월 같은 날짜의 평균입니다. "
               "위 월 단위 모형(Normal·기온분리)과는 계산 방식이 달라 값이 다를 수 있습니다.")

    return daily


# ══════════════════════════════════════════════
# 2026년 실적 비교 (계획 3종 대비 실적)
# ══════════════════════════════════════════════
CMP_YEAR = 2026
CMP_HEATING_VALUE = 42.563   # MJ/N㎥ (천m³ 환산)
CMP_PLAN1 = "① 사업계획 제출"
CMP_PLAN2 = "② 마케팅팀 계획"
CMP_PLAN3 = "③ 실적 추정"
CMP_ACT = "실적(시뮬레이션)"
CMP_PLANS = [CMP_PLAN1, CMP_PLAN2, CMP_PLAN3]
CMP_COLORS = {CMP_PLAN1: "#B8C0CC", CMP_PLAN2: "#9DC0EE", CMP_PLAN3: "#6F8FB8", CMP_ACT: "#1A73E8"}


def _cmp_num(v):
    return pd.to_numeric(str(v).replace(",", "").strip(), errors="coerce")


def _cmp_norm(v):
    return re.sub(r"\s+", "", str(v))


@st.cache_data(ttl=600)
def load_gsheet_plan_2026():
    """상품별공급량계획 시트의 2026년 계획 블록 → ({"V1": {월: MJ}, "V2": {...}}, 에러).
    1번째 블록(제목에 '제출') = 사업계획 제출, 2번째 블록 = 마케팅팀 계획. (단위 GJ → MJ)"""
    try:
        resp = requests.get(SUPPLY_PLAN_SHEET_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None, dtype=str, keep_default_na=False)
    except Exception as e:
        return {}, f"계획 시트 로드 실패: {e}"

    n, ncols = len(raw), raw.shape[1]

    def cell(i, j):
        return _cmp_norm(raw.iat[i, j]) if j < ncols else ""

    heads = []
    for i in range(n):
        if "구분" in (cell(i, 0), cell(i, 1)):
            mc = {}
            for j in range(ncols):
                m = re.match(r"^(\d{1,2})월$", cell(i, j))
                if m and 1 <= int(m.group(1)) <= 12:
                    mc[j] = int(m.group(1))
            if len(mc) >= 12:
                heads.append((i, mc))
    if not heads:   # 헤더를 못 찾으면 고정 위치 (3행, 27행 / 월은 C~N열)
        heads = [(r, {2 + k: k + 1 for k in range(12)}) for r in (2, 26) if r < n]

    blocks = []
    for hdr, mc in heads:
        title = ""
        for k in range(hdr - 1, max(hdr - 4, -1), -1):
            t = " ".join(str(raw.iat[k, j]) for j in range(min(4, ncols)) if str(raw.iat[k, j]).strip())
            if re.search(r"20\d{2}\s*년", t):
                title = t
                break
        low = title.lower()
        if "추정실적" in title or "best" in low or "cons" in low:
            continue
        ym = re.search(r"(20\d{2})\s*년", title)
        if ym and int(ym.group(1)) != CMP_YEAR:
            continue

        next_hdr = min([h for h, _ in heads if h > hdr], default=n)
        monthly = {}
        for i in range(hdr + 1, next_hdr):
            a, b = cell(i, 0), cell(i, 1)
            if a == "합계" or b == "합계":
                break
            if a == "소계" or b == "소계":
                continue
            item = b or a
            if not item:
                continue
            if re.search(r"20\d{2}년", item):
                break
            for j, mth in mc.items():
                v = _cmp_num(raw.iat[i, j])
                if pd.notna(v) and v != 0:
                    monthly[mth] = monthly.get(mth, 0.0) + float(v) * SUPPLY_PLAN_UNIT_TO_MJ
        if monthly:
            blocks.append((title, monthly))

    if not blocks:
        return {}, "계획 시트에서 2026년 계획 블록을 찾지 못했습니다."
    first = next((i for i, (t, _) in enumerate(blocks) if "제출" in t), 0)
    result = {"V1": blocks[first][1]}
    others = [b for i, b in enumerate(blocks) if i != first]
    if others:
        result["V2"] = others[0][1]
    return result, None


@st.cache_data(ttl=600)
def load_new_ver_actual_2026():
    """Sheet1의 '[new ver]' 상품별 분배 블록에서 2026년 월별 총 공급량(MJ) → {월: MJ}"""
    try:
        resp = requests.get(SHEET1_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text), header=None, dtype=str, keep_default_na=False)
    except Exception:
        return {}
    if raw.shape[1] < 4:
        return {}
    title = next((i for i in range(len(raw)) if "[new ver]" in str(raw.iat[i, 1])), None)
    if title is None:
        return {}
    hdr = next((i for i in range(title, min(title + 5, len(raw)))
                if _cmp_norm(raw.iat[i, 2]) == "정산항목"), None)
    if hdr is None:
        return {}
    month_cols = {}
    for j in range(3, raw.shape[1]):
        m = re.search(r"(\d{4})\D+(\d{1,2})", str(raw.iat[hdr, j]))
        if m and int(m.group(1)) == CMP_YEAR:
            month_cols[j] = int(m.group(2))
    result = {}
    for i in range(hdr + 1, min(len(raw), hdr + 28)):
        b, c = _cmp_norm(raw.iat[i, 1]), _cmp_norm(raw.iat[i, 2])
        if b == "합계" or c == "합계":
            break
        if not c or c == "소계":
            continue
        for j, mth in month_cols.items():
            v = _cmp_num(raw.iat[i, j])
            if pd.notna(v) and v != 0:
                result[mth] = result.get(mth, 0.0) + float(v)
    return result


@st.cache_data(ttl=600)
def load_daily_supply_2026():
    """Sheet2 일별 공급량(MJ)의 2026년 월 합계 → {월: (MJ 합계, 값이 있는 일수)}
    (기온이 비어 있는 날의 공급량도 빠지지 않도록 별도로 읽음)"""
    try:
        resp = requests.get(SHEET2_URL, timeout=30)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
    except Exception:
        return {}
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = next((c for c in raw.columns if c in ["일자", "날짜", "date", "Date"]), None)
    mj_col = next((c for c in raw.columns if "공급량" in c and "MJ" in c.upper()), None)
    if date_col is None or mj_col is None:
        return {}
    df = pd.DataFrame({
        "일자": pd.to_datetime(raw[date_col], errors="coerce"),
        "v": pd.to_numeric(raw[mj_col].astype(str).str.replace(",", ""), errors="coerce"),
    }).dropna()
    df = df[(df["일자"].dt.year == CMP_YEAR) & (df["v"] > 0)].drop_duplicates("일자", keep="last")
    return {int(m): (float(g["v"].sum()), int(len(g))) for m, g in df.groupby(df["일자"].dt.month)}


def _parse_plan_xlsx(uploaded):
    """공급량(계획_실적).xlsx '월별계획_실적' 시트 → {"V1": {월: MJ}, "V2": {...}}, 에러"""
    try:
        df = pd.read_excel(BytesIO(uploaded.getvalue()), sheet_name="월별계획_실적", engine="openpyxl")
        df.columns = [str(c).strip() for c in df.columns]
        df["연"] = pd.to_numeric(df["연"], errors="coerce")
        df["월"] = pd.to_numeric(df["월"], errors="coerce")
        df = df[df["연"] == CMP_YEAR].dropna(subset=["월"])
        result = {}
        for key, word in (("V1", "사업계획"), ("V2", "마케팅")):
            col = next((c for c in df.columns if c.startswith("계획(") and word in c), None)
            if col is None:
                continue
            vals = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
            monthly = {int(m): float(v) for m, v in zip(df["월"], vals) if pd.notna(v) and v != 0}
            if monthly:
                result[key] = monthly
        if not result:
            return {}, "업로드 파일에서 2026년 계획 열을 찾지 못했습니다."
        return result, None
    except Exception as e:
        return {}, f"업로드 파일을 읽지 못했습니다: {e}"


def _cmp_card(col, title, lines, accent, emphasize=False):
    """lines: [(라벨, 값)] — 모든 값은 같은 글자 크기로 표시"""
    body = "".join(
        f'<div style="display:flex; justify-content:space-between; align-items:baseline; gap:8px; '
        f'padding:5px 0; border-top:1px solid #EEF1F5;">'
        f'<span style="font-size:0.8rem; color:#6B7785; white-space:nowrap;">{label}</span>'
        f'<span style="font-size:1.25rem; font-weight:700; white-space:nowrap; '
        f'color:{CMP_COLORS[CMP_ACT] if label in ("실적", "예상실적") else "#1F2937"};">{value}</span></div>'
        for label, value in lines)
    bg = "#F5F8FB" if emphasize else "#FFFFFF"
    col.markdown(
        f'<div style="background:{bg}; border:1px solid #DCE2EA; border-top:4px solid {accent}; '
        f'border-radius:8px; padding:12px 14px;">'
        f'<div style="font-size:0.92rem; font-weight:700; color:#1F3A5F; margin-bottom:8px;">{title}</div>'
        f'{body}</div>', unsafe_allow_html=True)


def _cmp_html_table(headers, rows, bold_rows=(), shade_rows=(), shade_cols=()):
    html = ('<div style="overflow-x:auto;"><table style="width:100%; border-collapse:collapse; '
            'font-size:0.86rem;"><thead><tr>')
    for h in headers:
        html += ('<th style="border:1px solid #DCE2EA; padding:7px; text-align:center; '
                 f'background:#EEF2F7; color:#1F3A5F;">{h}</th>')
    html += "</tr></thead><tbody>"
    for i, row in enumerate(rows):
        html += "<tr>"
        for j, v in enumerate(row):
            bg = "#E4EAF2" if i in shade_rows else ("#F5F8FB" if j in shade_cols else "transparent")
            weight = "700" if i in bold_rows else "400"
            align = "center" if j == 0 else "right"
            html += (f'<td style="border:1px solid #DCE2EA; padding:6px 8px; text-align:{align}; '
                     f'background:{bg}; font-weight:{weight}; white-space:nowrap;">{v}</td>')
        html += "</tr>"
    st.markdown(html + "</tbody></table></div>", unsafe_allow_html=True)


def _apply_dec_value(mj, label):
    st.session_state["dec_apply_2026"] = {"mj": float(mj), "label": label}


def render_plan_compare(applied=None, key_suffix=""):
    """2026년 계획 3종 대비 실적 비교 (선택한 월까지 누적).
    1~11월 = 실적, 12월 = 기온분리 표에서 '적용'한 예상값
    (applied/key_suffix: 상세 기온분리처럼 별도 영역에서 따로 호출할 때 사용)"""
    if applied is None:
        applied = st.session_state.get("dec_apply_2026")

    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        end_m = st.selectbox("기준 월", list(range(1, 13)), index=11,
                             format_func=lambda m: f"{m}월", key=f"cmp_end_month{key_suffix}")
    with c2:
        mode = st.radio("집계 기준", ["당월", "누적"], index=1, horizontal=True, key=f"cmp_mode{key_suffix}")
    with c3:
        unit = st.radio("표시 단위", ["GJ", "천m³"], index=0, horizontal=True, key=f"cmp_unit{key_suffix}")
    # 원자료 MJ → GJ 또는 천m³
    div = 1000.0 if unit == "GJ" else CMP_HEATING_VALUE * 1000.0
    single = mode == "당월"
    months = [end_m] if single else list(range(1, end_m + 1))
    if single:
        period = f"{end_m}월"
    else:
        period = "연간" if end_m == 12 else f"1–{end_m}월 누적"
    show_dec_cols = end_m == 12 and not single
    st.caption("실적 = 일별 공급량 스프레드시트의 월 합계 · 12월 = "
               + ("상세 기온분리" if key_suffix else "기온분리") + " 표에서 선택한 예상값"
               + (f" · 천m³ = MJ ÷ {CMP_HEATING_VALUE} ÷ 1,000" if unit != "GJ" else ""))

    with st.expander("📎 계획값 출처 / 엑셀로 바꾸기"):
        st.markdown(f"- ①② : [상품별공급량계획 시트](https://docs.google.com/spreadsheets/d/{SUPPLY_PLAN_SHEET_ID}) "
                    "2026년 제출·마케팅팀 블록\n"
                    "- ③ : 같은 시트의 '2026년 추정실적' 섹션 (값이 없는 달은 [new ver] 월별 실적)")
        up = st.file_uploader("①② 를 '공급량(계획_실적).xlsx' 값으로 바꾸려면 업로드", type=["xlsx"],
                              key=f"cmp_xlsx{key_suffix}")

    plans, plan_err = load_gsheet_plan_2026()
    plan_source = "구글시트"
    if up is not None:
        x_plans, x_err = _parse_plan_xlsx(up)
        if x_err:
            st.warning(x_err)
        else:
            plans = {**plans, **x_plans}
            plan_source = f"업로드 파일({up.name})"
            plan_err = None
    if plan_err:
        st.warning(plan_err)

    est, est_err = load_plan_actual_est_2026()
    if est_err:
        st.warning(est_err)
    est_total = {}
    for monthly in (est or {}).values():
        for m, v in monthly.items():
            est_total[m] = est_total.get(m, 0.0) + v

    new_ver = load_new_ver_actual_2026()
    daily = load_daily_supply_2026()
    daily_full = {m: v for m, (v, cnt) in daily.items()
                  if cnt >= pd.Timestamp(year=CMP_YEAR, month=m, day=1).days_in_month}

    p3 = {m: est_total.get(m, new_ver.get(m)) for m in range(1, 13)
          if est_total.get(m, new_ver.get(m)) is not None}
    series = {CMP_PLAN1: plans.get("V1", {}), CMP_PLAN2: plans.get("V2", {}), CMP_PLAN3: p3}

    # ── 실적: 1~11월 = 일별 공급량 합계 (일자가 덜 찬 달만 대체) ──
    actual, kind = {}, {}
    for m in range(1, 12):
        if m in daily_full:
            actual[m], kind[m] = daily_full[m], "실적(일별합계)"
        elif m in new_ver:
            actual[m], kind[m] = new_ver[m], "대체(월별 분배실적)"
        elif m in p3:
            actual[m], kind[m] = p3[m], "추정(실적 없음)"
    if applied:
        actual[12], kind[12] = applied["mj"], f"예상({applied['label']})"

    if 12 in months:
        if applied:
            st.info(f"12월 예상실적 적용값: {applied['mj'] / div:,.0f} {unit} · {applied['label']}")
        else:
            st.warning("12월 예상실적이 아직 없습니다. 위 기온분리 표 아래의 'Normal 적용' 또는 "
                       "'기온분리 적용' 버튼을 눌러주세요.")

    # ── 실적 데이터 확인 (시트 합계와 대조용) ──
    with st.expander("🔍 실적 데이터 확인 (스프레드시트 합계와 대조)"):
        if st.button("🔄 시트 다시 불러오기", key=f"cmp_reload{key_suffix}"):
            for loader in (load_daily_supply_2026, load_new_ver_actual_2026,
                           load_gsheet_plan_2026, load_plan_actual_est_2026):
                loader.clear()
            st.rerun()
        check = [{"월": f"{m}월", "일수": f"{daily[m][1]}" if m in daily else "-",
                  "일별 합계(MJ)": f"{daily[m][0]:,.0f}" if m in daily else "-",
                  "비교에 쓴 값(MJ)": f"{actual[m]:,.0f}" if m in actual else "-",
                  "구분": kind.get(m, "-")} for m in months]
        check.append({"월": "합계", "일수": "",
                      "일별 합계(MJ)": f"{sum(daily[m][0] for m in months if m in daily):,.0f}",
                      "비교에 쓴 값(MJ)": f"{sum(actual[m] for m in months if m in actual):,.0f}",
                      "구분": ""})
        render_centered_table(pd.DataFrame(check), extra_class="gray-head")

    def missing_months(s):
        return [m for m in months if m not in s]

    gaps = []
    for name, s in list(series.items()) + [("실적", actual)]:
        lack = [m for m in missing_months(s) if not (name == "실적" and m == 12 and not applied)]
        if lack:
            gaps.append(f"{name}({', '.join(str(m) for m in lack)}월)")
    if gaps:
        st.error("값이 비어 있어 누적을 계산할 수 없는 항목이 있습니다 → " + ", ".join(gaps))
    replaced = [f"{m}월({kind[m]})" for m in months if kind.get(m, "").startswith(("대체", "추정"))]
    if replaced:
        st.warning("일별 공급량이 월 전체를 채우지 못해 다른 값을 넣었습니다 → " + ", ".join(replaced))

    def total(s):
        return np.nan if missing_months(s) else sum(s[m] for m in months)

    def bad(*v):
        return any(x is None or pd.isna(x) for x in v)

    def f(v):
        return "-" if bad(v) else f"{v / div:,.0f}"

    def fd(a, b):
        return "-" if bad(a, b) else f"{(a - b) / div:+,.0f}"

    def fr(a, b):
        return "-" if bad(a, b) or b == 0 else f"{a / b * 100:.1f}%"

    totals = {name: total(s) for name, s in series.items()}
    act_total = total(actual)
    act_name = "예상실적" if 12 in months else "실적"

    # ── 카드 ──
    st.markdown(f"**{CMP_YEAR}년 {period} 계획대비 {act_name} ({unit})**")
    for col, name in zip(st.columns(3), CMP_PLANS):
        _cmp_card(col, name + (" (기준)" if name == CMP_PLAN1 else ""), [
            ("계획", f(totals[name])),
            (act_name, f(act_total)),
            ("실적−계획", fd(act_total, totals[name])),
            ("계획대비", fr(act_total, totals[name])),
        ], CMP_COLORS[name], emphasize=name != CMP_PLAN1)
    st.write("")

    # ── 요약표 ──
    headers = ["계획", f"{period} 계획", f"{period} {act_name}", "차이(실적−계획)", "계획대비"]
    if show_dec_cols:
        headers += ["12월 계획", "12월 예상실적", "12월 차이", "12월 계획대비"]
    rows = []
    for name in CMP_PLANS:
        s = series[name]
        row = [name, f(totals[name]), f(act_total), fd(act_total, totals[name]), fr(act_total, totals[name])]
        if show_dec_cols:
            row += [f(s.get(12)), f(actual.get(12)), fd(actual.get(12), s.get(12)),
                    fr(actual.get(12), s.get(12))]
        rows.append(row)
    _cmp_html_table(headers, rows, bold_rows=(1, 2), shade_rows=(1, 2))
    st.caption(f"①② 출처: {plan_source}" + (f" · 12월 = {kind[12]}" if 12 in months and 12 in kind else ""))

    cfg = dict(displaylogo=False)

    # ── 그래프 1: 계획별 누적 비교 ──
    st.markdown(f"**{period} 계획 vs {act_name} ({unit})**")
    top = max([v / div for v in list(totals.values()) + [act_total] if not pd.isna(v)], default=0)
    for col, name in zip(st.columns(3), CMP_PLANS):
        vals = [totals[name], act_total]
        col.markdown(
            f'<div style="text-align:center; line-height:1.45; padding-top:6px;">'
            f'<div style="font-size:1.1rem; font-weight:700; color:#1F2937;">{name}</div>'
            f'<div style="font-size:1.9rem; font-weight:800; color:{CMP_COLORS[CMP_ACT]};">'
            f'계획대비 {fr(act_total, totals[name])}</div>'
            f'<div style="font-size:1.15rem; font-weight:700; color:#4B5563;">'
            f'({fd(act_total, totals[name])} {unit})</div></div>', unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=["계획", act_name], y=[None if pd.isna(v) else v / div for v in vals],
            marker_color=[CMP_COLORS[name], CMP_COLORS[CMP_ACT]], width=0.6,
            text=[f(v) for v in vals], textposition="outside", cliponaxis=False,
            textfont=dict(size=15), hovertemplate="%{x} %{y:,.0f} " + unit + "<extra></extra>"))
        fig.update_layout(**CHART_LAYOUT)
        fig.update_layout(
            height=340, showlegend=False, hovermode="closest", margin=dict(t=30, b=40, l=20, r=20))
        fig.update_yaxes(range=[0, top * 1.15 if top else 1], showticklabels=False, showgrid=False)
        col.plotly_chart(fig, use_container_width=True, config=cfg, key=f"cmp_fig_total_{name}{key_suffix}")

    if not single:
        # ── 그래프 2: 계획별 월별 비교 ──
        st.markdown(f"**월별 계획 vs {act_name} ({unit})** · 막대 위 숫자는 계획대비 %")
        x = [f"{m}월" for m in months]
        m_top = max([s[m] / div for s in list(series.values()) + [actual] for m in months if m in s], default=0)
        for name in CMP_PLANS:
            s = series[name]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=x, y=[s[m] / div if m in s else None for m in months], name=name,
                marker_color=CMP_COLORS[name], hovertemplate="%{y:,.0f}"))
            fig.add_trace(go.Bar(
                x=x, y=[actual[m] / div if m in actual else None for m in months], name=act_name,
                marker_color=CMP_COLORS[CMP_ACT], hovertemplate="%{y:,.0f}",
                text=[fr(actual.get(m), s.get(m)) if m in actual else "" for m in months],
                textposition="outside", textangle=0, cliponaxis=False, textfont=dict(size=11)))
            fig.update_layout(**CHART_LAYOUT)
            fig.update_layout(
                title=dict(text=f"{name} vs {act_name}", font=dict(size=15, color="#1F2937")),
                barmode="group", bargap=0.28, bargroupgap=0.05, height=320,
                margin=dict(t=70, b=40, l=70, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
            fig.update_yaxes(range=[0, m_top * 1.15 if m_top else 1], tickformat=",")
            st.plotly_chart(fig, use_container_width=True, config=cfg, key=f"cmp_fig_month_{name}{key_suffix}")

        # ── 월별 표 ──
        st.markdown(f"**월별 계획대비 {act_name} ({unit})**")
        rows = []
        for m in months:
            a = actual.get(m)
            row = [f"{m}월"] + [f(series[n].get(m)) for n in CMP_PLANS] + [f(a)]
            for n in CMP_PLANS:
                row += [fd(a, series[n].get(m)), fr(a, series[n].get(m))]
            rows.append(row + [kind.get(m, "-")])
        row = ["합계"] + [f(totals[n]) for n in CMP_PLANS] + [f(act_total)]
        for n in CMP_PLANS:
            row += [fd(act_total, totals[n]), fr(act_total, totals[n])]
        rows.append(row + [""])
        _cmp_html_table(
            ["월", *CMP_PLANS, act_name, "①차이", "①대비", "②차이", "②대비", "③차이", "③대비", "구분"],
            rows, bold_rows=(len(rows) - 1,), shade_rows=(len(rows) - 1,), shade_cols=(4,))
        st.write("")

    # ── 엑셀 저장 ──
    out = pd.DataFrame({"월": months})
    for name, s in list(series.items()) + [(act_name, actual)]:
        out[f"{name}({unit})"] = [s[m] / div if m in s else np.nan for m in months]
    for name in CMP_PLANS:
        out[f"실적-{name}({unit})"] = out[f"{act_name}({unit})"] - out[f"{name}({unit})"]
    out["구분"] = [kind.get(m, "") for m in months]
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name=f"{end_m}월 {mode}", index=False)
    st.download_button("⬇️ 2026년 실적 비교 엑셀 다운로드", data=buf.getvalue(),
        file_name=f"2026년_실적비교_{end_m}월{mode}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"cmp_dl{key_suffix}")


def _compact_hr():
    """위아래 여백을 줄인 구분선"""
    st.markdown('<hr style="margin:0.3rem 0 0.3rem 0; border:none; border-top:1px solid #E5E7EB;">',
                unsafe_allow_html=True)


def _compact_title(text):
    """여백을 줄인 소제목 (### 와 같은 크기)"""
    st.markdown(f'<h3 style="margin:0.2rem 0 0.4rem 0; padding:0;">{text}</h3>', unsafe_allow_html=True)


def _sub_expander(label, expanded=False):
    """접기 안에서 쓰는 하위 접기. 중첩 expander를 지원하지 않는 Streamlit 버전이면 테두리 박스로 대체."""
    try:
        return st.expander(label, expanded=expanded)
    except Exception:
        box = st.container(border=True)
        box.markdown(f"**{label}**")
        return box


def render_total_supply_tab(supply_df, temp_daily, years_all, forecast_temp_df):
    # ── 🧮 총 공급량 예측 (Poly-3): 기본 접힘 — 필요할 때 펼쳐서 사용 ──
    with st.expander("🧮 총 공급량 예측 (Poly-3)", expanded=False):
        st.markdown("### 🧮 총 공급량 예측 (Poly-3)")
        st.markdown("""
        <div class="info-box">
        전 상품을 합친 <b>총 공급량</b>을 기온 3차식 하나로 러프하게 예측합니다.<br>
        <b>Normal</b> = 선택한 연도(기본 최근 3년)의 월별 평균기온 · <b>Best / Conservative</b> = Normal 기온 + Δ°C
        </div>
        """, unsafe_allow_html=True)

        # ── 월별 총 공급량 ──
        total = supply_df[[p for p in PRODUCT_LIST if p in supply_df.columns]].sum(axis=1, min_count=1)
        bio = load_sheet1_bio()
        if bio is not None:
            bio = bio[~bio.index.duplicated()].reindex(total.index).fillna(0)
            total = total + bio
        total_df = pd.DataFrame({"연": total.index.year, "월": total.index.month, TOTAL_COL: total.values})
        total_df = total_df[total_df[TOTAL_COL] > 0].reset_index(drop=True)

        temp_m = get_complete_month_temp(temp_daily)
        data = total_df.merge(temp_m, on=["연", "월"], how="inner")
        if data.empty:
            st.warning("총 공급량과 기온 데이터의 겹치는 기간이 없습니다.")
            return
        data_years = sorted(int(y) for y in data["연"].unique())

        c1, c2 = st.columns(2)
        with c1:
            st.text_input("예측 대상", value=f"총 공급량 (전 상품 합계, BIO가스 {'포함' if bio is not None else '미포함'})",
                          disabled=True, key="tot_target")
        with c2:
            train_years = st.multiselect("학습 연도 선택", options=data_years,
                default=default_train_years(data_years), key="tot_train_years")
        st.caption("👆 학습 연도: Poly-3 모델(기온↔총 공급량 관계식)을 학습할 때 사용할 연도")

        max_year = max(years_all)
        temp_year_options = sorted(int(y) for y in temp_m["연"].unique())
        default_temp_years = [y for y in (max_year - 2, max_year - 1, max_year) if y in temp_year_options]
        temp_avg_years = st.multiselect(
            "🌡️ 학습 기온 선택 (예상기온 산출 기준 연도 · 기본값: 최근 3년 평균)",
            options=temp_year_options,
            default=default_temp_years or temp_year_options[-3:],
            key="tot_temp_years")
        st.caption("👆 선택한 연도 중 아직 끝나지 않은 달은 직전연도 같은 달의 기온으로 대신합니다.")

        st.markdown('<div class="sub">📅 예측 기간</div>', unsafe_allow_html=True)
        year_options = list(range(2020, 2036))
        next_idx = year_options.index(CMP_YEAR)
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            start_y = st.selectbox("시작 연도", year_options, index=next_idx, key="tot_sy")
        with pc2:
            start_m = st.selectbox("시작 월", list(range(1, 13)), index=0, key="tot_sm")
        with pc3:
            end_y = st.selectbox("종료 연도", year_options, index=next_idx, key="tot_ey")
        with pc4:
            end_m = st.selectbox("종료 월", list(range(1, 13)), index=11, key="tot_em")

        scen_box = _sub_expander("🌡️ 시나리오 (Δ°C 설정 · Best / Conservative 예측 결과)", expanded=False)
        with scen_box:
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                d_norm = st.number_input("Normal Δ°C", value=0.0, step=0.1, format="%.1f", key="tot_d_norm")
            with sc2:
                d_best = st.number_input("Best Δ°C", value=1.0, step=0.1, format="%.1f", key="tot_d_best")
            with sc3:
                d_cons = st.number_input("Conservative Δ°C", value=-1.0, step=0.1, format="%.1f", key="tot_d_cons")

        if not train_years:
            st.warning("학습 연도를 선택해주세요."); return
        if not temp_avg_years:
            st.warning("학습 기온(예상기온 산출 기준) 연도를 선택해주세요."); return
        train = data[data["연"].isin(train_years)]
        if len(train) < 12:
            st.error("학습 데이터가 12건 미만입니다. 학습 연도를 추가해주세요."); return

        f_start = pd.Timestamp(year=start_y, month=start_m, day=1)
        f_end = pd.Timestamp(year=end_y, month=end_m, day=1)
        if f_end < f_start:
            st.error("예측 종료가 시작보다 앞입니다."); return

        # ── Normal 예상기온 ──
        lookup = {(int(r["연"]), int(r["월"])): float(r["월평균기온"]) for _, r in temp_m.iterrows()}
        normal_temp, replaced = {}, []
        for m in range(1, 13):
            vals = []
            for y in sorted(temp_avg_years):
                if (y, m) in lookup:
                    vals.append(lookup[(y, m)])
                elif (y - 1, m) in lookup:
                    vals.append(lookup[(y - 1, m)])
                    replaced.append(f"{y}년 {m}월→{y - 1}년")
            normal_temp[m] = float(np.mean(vals)) if vals else float(temp_m[temp_m["월"] == m]["월평균기온"].mean())

        months = pd.date_range(start=f_start, end=f_end, freq="MS")
        fut = pd.DataFrame({"연": months.year, "월": months.month})
        fut["예상기온"] = fut["월"].map(normal_temp)
        n_uploaded = 0
        if forecast_temp_df is not None:
            up = forecast_temp_df.groupby(["연", "월"])["예상기온"].mean()
            for i in fut.index:
                key = (int(fut.at[i, "연"]), int(fut.at[i, "월"]))
                if key in up.index:
                    fut.at[i, "예상기온"] = float(up.loc[key])
                    n_uploaded += 1
        if fut["예상기온"].isna().any():
            st.error("예상기온을 정할 수 없는 월이 있습니다. 학습 기온 연도를 바꿔주세요."); return

        scen_box.caption(f"🌡️ 예상기온 산출 기준: {', '.join(str(y) for y in sorted(temp_avg_years))}년 월별 평균")
        if replaced:
            scen_box.caption("대체 적용: " + ", ".join(replaced))
        if n_uploaded:
            scen_box.info(f"업로드한 예상기온이 {n_uploaded}개월에 우선 적용되었습니다.")

        # ── 예측 ──
        x_train = train["월평균기온"].values.astype(float)
        y_train = train[TOTAL_COL].values.astype(float)
        _, r2_train, model, _ = fit_poly3(x_train, y_train, x_train)
        scen_box.caption(f"Poly-3 Train R² = {r2_train:.4f} | {poly_eq_text(model)}")

        scenarios = {"Normal": d_norm, "Best": d_best, "Conservative": d_cons}
        temps = {}
        result = fut[["연", "월"]].copy()
        for sname, delta in scenarios.items():
            temps[sname] = (fut["예상기온"] + delta).values.astype(float)
            y_pred, _, _, _ = fit_poly3(x_train, y_train, temps[sname])
            result[sname] = np.clip(np.rint(y_pred).astype(np.int64), 0, None)

        # ── 비교 기준: 12개월이 모두 있는 최근 실적연도 + (있으면) 2026 추정실적 ──
        refs = {}
        month_counts = total_df.groupby("연")["월"].nunique()
        full_years = [int(y) for y, n in month_counts.items() if n == 12]
        if full_years:
            ly = max(full_years)
            refs[f"{ly}년 실적"] = (ly, float(total_df[total_df["연"] == ly][TOTAL_COL].sum()))
        if 2026 not in full_years:
            plan, _ = load_plan_actual_est_2026()
            if plan and len({m for v in plan.values() for m in v}) == 12:
                refs["2026년 추정실적"] = (2026, float(sum(sum(v.values()) for v in plan.values())))

        with scen_box:
            # ── 연도별 총량 박스 ──
            colors = {"Normal": ("#F3F4F6", "#9AA3AF"), "Best": ("#E8F1FD", "#5B96E8"),
                      "Conservative": ("#F9FAFB", "#C5CCD6")}

            def _box(col, title, value, bg, border, sub=""):
                col.markdown(
                    f'<div style="background:{bg}; border-radius:8px; padding:12px 16px; text-align:center; '
                    f'border:2px solid {border};"><div style="font-size:0.85rem; font-weight:600;">{title}</div>'
                    f'<div style="font-size:1.4rem; font-weight:700; color:#1f2937;">{value:,.0f}</div>'
                    f'<div style="font-size:0.75rem; margin-top:4px;">{sub}</div></div>', unsafe_allow_html=True)

            for year, grp in result.groupby("연"):
                n_months = len(grp)
                period = "연간" if n_months == 12 else f"{grp['월'].min()}~{grp['월'].max()}월"
                st.markdown(f"**📊 {year}년 {period} 총 공급량 (MJ)**")
                # 기준값은 예측 연도보다 앞선 가장 최근 것, 12개월 예측일 때만 비교
                earlier = [(ry, name, val) for name, (ry, val) in refs.items() if ry < year]
                base = max(earlier) if (earlier and n_months == 12) else None
                cols = st.columns(len(scenarios) + (1 if base else 0))
                offset = 0
                if base:
                    _box(cols[0], base[1], base[2], "#FFFFFF", "#1F4E8C", "비교 기준")
                    offset = 1
                normal_sum = float(grp["Normal"].sum())
                for i, sname in enumerate(scenarios):
                    val = float(grp[sname].sum())
                    subs = []
                    if sname != "Normal" and normal_sum > 0:
                        subs.append(f"Normal 대비 {val - normal_sum:+,.0f} ({(val / normal_sum - 1) * 100:+.1f}%)")
                    if base:
                        subs.append(f"{base[1]} 대비 {(val / base[2] - 1) * 100:+.1f}%")
                    _box(cols[i + offset], f"{sname} (Δ{scenarios[sname]:+.1f}℃)", val,
                         *colors[sname], "<br>".join(subs))
                st.write("")

            # ── 그래프 ──
            fig = go.Figure()
            act_colors = ["#D1D5DB", "#9AA3AF", "#1F4E8C"]
            for i_y, y in enumerate(sorted(total_df["연"].unique())[-3:]):
                act = total_df[total_df["연"] == y].sort_values("월")
                fig.add_trace(go.Scatter(
                    x=[f"{int(m)}월" for m in act["월"]], y=act[TOTAL_COL],
                    mode="lines+markers", name=f"{y} 실적",
                    line=dict(color=act_colors[i_y % 3]),
                    hovertemplate="%{x} %{y:,.0f} MJ<extra></extra>"))
            line_styles = {"Normal": ("#4B5563", "dash"), "Best": ("#1A73E8", "dot"),
                           "Conservative": ("#9DC0EE", "dot")}
            for year in sorted(result["연"].unique()):
                mask = (result["연"] == year).values
                for sname, (color, dash) in line_styles.items():
                    fig.add_trace(go.Scatter(
                        x=[f"{int(m)}월" for m in result.loc[mask, "월"]], y=result.loc[mask, sname],
                        customdata=np.round(temps[sname][mask], 2),
                        mode="lines+markers", name=f"예측({sname}) {year}",
                        line=dict(color=color, dash=dash, width=2),
                        hovertemplate="%{x} %{y:,.0f} MJ<br>기온 %{customdata:.1f}℃<extra></extra>"))
            fig.update_layout(**CHART_LAYOUT)
            fig.update_layout(
                title=f"총 공급량 — Poly-3 예측 (Train R²={r2_train:.4f})",
                xaxis_title="월", yaxis_title="공급량 (MJ)", yaxis_rangemode="tozero",
                xaxis_categoryorder="array", xaxis_categoryarray=MONTH_KR,
                margin=dict(t=60, b=100), height=500, dragmode="pan",
                legend=dict(orientation="h", yanchor="top", y=-0.13, xanchor="center", x=0.5, font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True, config=dict(scrollZoom=True, displaylogo=False))

            # ── 월별 표 ──
            st.markdown('<div class="sub">📋 총 공급량 — 시나리오별 월별 예측</div>', unsafe_allow_html=True)
            table = result[["연", "월"]].copy()
            table["Normal 기온"] = [f"{t:.1f}" for t in temps["Normal"]]
            for sname in scenarios:
                table[sname] = result[sname]
            sum_row = {"연": "합계", "월": "", "Normal 기온": ""}
            for sname in scenarios:
                sum_row[sname] = result[sname].sum()
            table = pd.concat([table, pd.DataFrame([sum_row])], ignore_index=True)
            render_centered_table(table, int_cols=list(scenarios.keys()))

        # ── 기온분리 (월 안에서 구간별 Δ°C) ──
        split_out = render_temp_split_section(result, temps, temp_daily, temp_avg_years, lookup,
                                              x_train, y_train)

    # ── 2026년 실적 비교 (12월 = 위에서 '적용'한 값) ──
    _compact_hr()
    _compact_title("📊 2026년 전체 실적 비교")
    split_ym = st.session_state.get("tot_split_ym")
    if split_out is None or not split_ym or tuple(split_ym) != (CMP_YEAR, 12):
        st.info("위 '🧮 총 공급량 예측 (Poly-3)'를 펼쳐 예측 기간에 2026년 12월을 포함하고, 기온분리의 분석 월을 "
                "'2026년 12월'로 선택해주세요.")
    elif not st.session_state.get("dec_apply_2026"):
        st.info("👆 위 '🧮 총 공급량 예측 (Poly-3)'를 펼쳐 기온분리 표 아래에서 'Normal 적용' 또는 '기온분리 적용'을 "
                "선택하면 실적 비교가 표시됩니다.")
    else:
        render_plan_compare()
    _compact_hr()

    # ── 상세 기온분리 (실적 + 예보 최저·최고 + Normal/Δ°C) ──
    render_detailed_temp_split(result, temp_daily, temp_avg_years, lookup, train_years)
    _compact_hr()

    with st.expander("🔎 총 공급량 — 기온↔공급량 산점도 (학습 데이터)"):
        st.plotly_chart(_make_scatter_chart(x_train, y_train, "총 공급량 — 기온 vs 공급량",
                                            "기온 (℃)", "공급량 (MJ)", r2_train),
                        use_container_width=True, config=dict(scrollZoom=True, displaylogo=False))

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sname in scenarios:
            out = result[["연", "월"]].copy()
            out["예상기온"] = temps[sname]
            out[TOTAL_COL] = result[sname]
            out.to_excel(writer, sheet_name=sname, index=False)
        if split_out is not None:
            split_out.to_excel(writer, sheet_name="기온분리", index=False)
    st.download_button("⬇️ 총 공급량 예측 결과 엑셀 다운로드", data=buf.getvalue(),
        file_name="총공급량_예측_결과.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="dl_total_xlsx")


# ══════════════════════════════════════════════
# 메인
# ══════════════════════════════════════════════

def main():
    st.title("📊 도시가스 공급량·판매량 예측")
    st.caption("대성에너지(주) 마케팅본부 · Poly-3 기온↔공급량/판매량 회귀 모델")

    supply_df, err1 = load_sheet1_supply()
    temp_daily, err2 = load_sheet2_temperature()
    sales_df, err3   = load_sheet3_sales()

    if err1 or err2:
        st.error("공급량 또는 기온 데이터를 불러오지 못했습니다. 구글시트 공유 설정을 확인해주세요.")
        st.stop()

    temp_monthly = get_monthly_avg_temp(temp_daily)
    meter_temp_monthly = get_cooling_period_temp(temp_daily)
    merged = merge_supply_and_temp(supply_df, temp_monthly)

    if merged.empty:
        st.warning("공급량과 기온 데이터의 겹치는 기간이 없습니다.")
        st.stop()

    available_products = [p for p in PRODUCT_LIST if p in merged.columns]
    years_all = sorted(merged["연"].unique().astype(int))

    with st.sidebar:
        st.markdown("### 📋 메뉴")
        menu_options = [
            "🎯 학습 데이터 기간 추천",
            "🔍 공급량 예측 검증",
            "🔬 개별난방용 Simulation",
            "📈 공급량 예측",
            "🧊 판매량 예측 (냉방용)",
            "⚖️ 판매량 vs 공급량",
            "🧊 냉방용 Simulation",
            "🧮 총 공급량 예측",
        ]
        selected_menu = st.radio(
            "분석 메뉴", options=menu_options,
            index=0, label_visibility="collapsed", key="main_menu")

        st.markdown("---")
        st.markdown("### 🌡️ 예상기온 업로드")
        st.caption("미래 기온 예측값 (엑셀: 날짜/연·월, 예상기온 열)")
        uploaded_temp = st.file_uploader(
            "예상기온 엑셀 (.xlsx)", type=["xlsx", "xls", "csv"],
            key="upload_forecast_temp")
        forecast_temp_df = None
        if uploaded_temp is not None:
            forecast_temp_df = _parse_uploaded_temp(uploaded_temp)
            if forecast_temp_df is not None:
                st.success(f"✅ 예상기온 {len(forecast_temp_df)}개월 로드")

        st.markdown("---")
        with st.expander("📥 데이터 로드 상태", expanded=False):
            if err1:
                st.error(f"❌ 공급량: {err1}")
            else:
                st.success(f"✅ 공급량 ({len(supply_df.columns)}개 상품, {len(supply_df)}개월)")
            if err2:
                st.error(f"❌ 기온: {err2}")
            else:
                st.success(f"✅ 일별기온 ({len(temp_daily):,}일)")
            if err3:
                st.error(f"❌ 판매량: {err3}")
            else:
                st.success(f"✅ 판매량 ({len(sales_df)}개월)")
            st.caption(f"데이터 기간: {min(years_all)}~{max(years_all)}년 · 월 데이터 {len(merged)}건")

        with st.expander("📎 데이터 출처", expanded=False):
            st.markdown(f"""
**Sheet1 — 공급량 실적**
[스프레드시트 링크](https://docs.google.com/spreadsheets/d/{SHEET1_ID})
C~O열: 상품별 월별 공급량(MJ)

**Sheet2 — 일별 기온**
[스프레드시트 링크](https://docs.google.com/spreadsheets/d/{SHEET2_ID})
평균기온 열 → 월평균기온 / 검침기온(전월16~당월15일) 계산

**Sheet3 — 판매량 실적**
[스프레드시트 링크](https://docs.google.com/spreadsheets/d/{SHEET3_ID})
상품별 월별 판매량(MJ)

**Sheet4 — 사업계획 실적 추정(2026)**
[스프레드시트 링크](https://docs.google.com/spreadsheets/d/{SHEET4_ID})
D~O열: 상품별 1~12월 실적 추정값
            """.strip())

    # ═══ TAB 1: 학습 기간 추천 ═══
    if selected_menu == menu_options[0]:
        st.markdown("### 🎯 학습 데이터 기간 추천")
        st.markdown("""
        <div class="info-box">
        <b>📚 학습기간 추천</b>: 기온 고정(실적연도 실제 기온) · Poly-3 학습 기간만 변경 → 예측 vs 실적 R²<br>
        <b>🌡️ 기온 설정 추천</b>: 예측에 쓸 기온을 과거 N년 평균으로 잡을 때 어느 N이 좋은지 (실적연도 직전 1년~N년 평균 → 예측 vs 실적 R²)<br>
        <b>📐 상관도 매트릭스</b>: 공급량과 기온·인구·세대·물가 등 요인 간 상관관계
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            rec_product = st.selectbox("대상 상품", options=available_products,
                index=available_products.index("개별난방용") if "개별난방용" in available_products else 0,
                key="rec_product")
        with c2:
            rec_end_year = st.selectbox("실적연도", options=years_all,
                index=len(years_all) - 1, key="rec_end_year")

        if st.button("🔎 추천 구간 계산", type="primary", key="btn_rec"):
            st.markdown("### 📚 학습기간 추천")
            st.caption(f"기온 고정: {rec_end_year}년 실제 월별 기온 사용 · Poly-3 학습 기간만 변경")
            rec_df = recommend_train_ranges(merged, rec_product, end_year=rec_end_year)
            rec_all = rec_df.copy()
            rec_all.insert(0, "추천순위", range(1, len(rec_all) + 1))
            _render_highlight_table(
                rec_all[["추천순위", "기간", "추천연도", "R2"]],
                headers=["추천순위", "기간", "추천연도", "R²"], pct_cols=["R2"])

            rec_plot = rec_df.sort_values("시작연도")
            fig_r = go.Figure()
            top3 = rec_all.head(3)
            highlight_colors = [
                ("rgba(59,130,246,0.12)", "rgba(59,130,246,0.5)"),
                ("rgba(16,185,129,0.10)", "rgba(16,185,129,0.45)"),
                ("rgba(139,92,246,0.08)", "rgba(139,92,246,0.4)")]
            rank_labels = ["1위 추천", "2위 추천", "3위 추천"]
            for i, (_, row) in enumerate(top3.iterrows()):
                if i >= 3: break
                fill_c, border_c = highlight_colors[i]
                sy, ey = int(row["시작연도"]), int(row["종료연도"])
                fig_r.add_shape(type="rect", xref="x", yref="paper",
                    x0=sy-0.4, x1=ey+0.4, y0=0, y1=1,
                    line=dict(width=1.5, color=border_c, dash="dot"),
                    fillcolor=fill_c, layer="below")
                fig_r.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                    marker=dict(size=10, color=fill_c,
                                line=dict(width=1.5, color=border_c), symbol="square"),
                    name=f"{rank_labels[i]} ({row['추천연도']})", showlegend=True))

            r2_vals = rec_plot["R2"].dropna().values
            data_min, data_max = float(r2_vals.min()), float(r2_vals.max())
            data_range = max(data_max - data_min, 0.0005)
            chart_range = data_range / 0.70
            padding = (chart_range - data_range) / 2
            y_min = max(0, data_min - padding)
            y_max = min(1.0, data_max + padding)

            best_idx = rec_plot["R2"].idxmax()
            best_x, best_y = rec_plot.loc[best_idx, "시작연도"], rec_plot.loc[best_idx, "R2"]

            fig_r.add_trace(go.Scatter(
                x=rec_plot["시작연도"], y=rec_plot["R2"],
                mode="lines+markers+text",
                text=[f"{v:.4f}" if pd.notna(v) else "" for v in rec_plot["R2"]],
                textposition="top center", textfont=dict(size=11, color="#374151"),
                name="R² (Poly-3)",
                hovertemplate="시작연도=%{x}<br>R²=%{y:.6f}<extra></extra>",
                line=dict(color="#2563eb", width=2.5, shape="spline"),
                marker=dict(size=9, color="#2563eb", line=dict(width=2, color="white"))))
            fig_r.add_trace(go.Scatter(
                x=rec_plot["시작연도"], y=rec_plot["R2"],
                mode="lines", showlegend=False, line=dict(width=0),
                fill="tozeroy", fillcolor="rgba(37,99,235,0.06)"))
            fig_r.add_trace(go.Scatter(
                x=[best_x], y=[best_y], mode="markers",
                marker=dict(size=14, color="#f59e0b", line=dict(width=2.5, color="white"), symbol="star"),
                name=f"최적 (R²={best_y:.4f})",
                hovertemplate=f"최적 시작연도={best_x}<br>R²={best_y:.6f}<extra></extra>"))
            fig_r.update_layout(**CHART_LAYOUT)
            fig_r.update_layout(
                title=dict(text=f"학습 시작연도별 R² — {rec_product} (실적연도={rec_end_year})",
                           font=dict(size=15, color="#1f2937")),
                xaxis_title="학습 시작연도", yaxis_title="R² (예측 vs 실적)",
                xaxis_tickmode="linear", xaxis_dtick=1,
                yaxis_range=[y_min, y_max], yaxis_tickformat=".4f",
                margin=dict(t=60, b=80),
                legend=dict(orientation="h", yanchor="bottom", y=-0.25,
                    xanchor="center", x=0.5,
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="rgba(0,0,0,0.08)", borderwidth=1, font=dict(size=10)),
                height=480)
            st.plotly_chart(fig_r, use_container_width=True,
                            config=dict(scrollZoom=True, displaylogo=False))

            if not rec_df.empty:
                best_poly = rec_df.iloc[0]
                st.success(f"📌 **학습기간 추천**: Poly-3 학습 기간 **{best_poly['기간']}** "
                           f"({best_poly['추천연도']}, R²={best_poly['R2']:.4f})")

            st.markdown("---")
            st.markdown("### 🌡️ 기온 설정 추천")
            st.markdown('<div class="sub">과거 N년 평균기온 — 실적연도 검증 (Poly-3 고정)</div>', unsafe_allow_html=True)
            st.caption(f"Poly-3 고정: 최근 3년 학습 · 기온만 과거 N년 월별 평균으로 변경하여 {rec_end_year}년 실적과 비교")
            temp_rec = recommend_temp_period(merged, rec_product, temp_daily, end_year=rec_end_year)
            if not temp_rec.empty:
                temp_rec_show = temp_rec[["기간", "추천연도", "R2"]].copy()
                temp_rec_show = temp_rec_show.sort_values("R2", ascending=False, na_position="last")
                temp_rec_show.insert(0, "추천순위", range(1, len(temp_rec_show) + 1))
                _render_highlight_table(temp_rec_show,
                    headers=["추천순위", "기간", "추천연도", "R²"], pct_cols=["R2"])
                best_temp = temp_rec_show.iloc[0]
                st.info(f"🏆 **추천 기온 기간**: {best_temp['추천연도']} ({best_temp['기간']}, R²={best_temp['R2']:.4f})")
            else:
                st.warning("기온 학습 기간 추천 계산에 필요한 데이터가 부족합니다.")

            # ── 상관도 매트릭스 (가장 하단) ──
            render_factor_corr_matrix(merged, rec_product)

    # ═══ TAB 2: 공급량 예측 검증 ═══
    elif selected_menu == menu_options[1]:
        st.markdown("### 🔍 공급량 예측 검증")
        st.markdown("""
        <div class="info-box">
        선택한 <b>학습 연도</b>로 모델을 만들고, <b>검증 연도</b>의 <u>실제 기온</u>을 넣어
        예측값을 산출한 뒤 실적과 비교합니다.<br>
        4가지 방식을 나란히 비교: <b>① Poly-3 단일</b> · <b>② 분리·3차식</b>(참고) · <b>③ 분리·2차식</b> · <b>④ 단순N년평균</b><br>
        검증 R²/MAE가 양호하면 → 아래 <b>📈 미래 예측</b> 섹션에서 바로 예측을 수행하세요.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            vf_products = st.multiselect("검증 상품 선택", options=available_products,
                default=["개별난방용"] if "개별난방용" in available_products else available_products[:1],
                key="vf_products")
        with c2:
            vf_train_years = st.multiselect("학습 연도 선택", options=years_all,
                default=default_train_years(years_all),
                key="vf_train_years")

        vf_eval_years = st.multiselect(
            "🔎 검증 연도 선택 (실적이 있는 연도 — 예측 vs 실적 비교 대상)",
            options=years_all,
            default=years_all[-2:] if len(years_all) >= 2 else years_all,
            key="vf_eval_years")
        st.caption("👆 검증 연도의 실제 기온으로 예측한 뒤 실적과 비교합니다. "
                   "학습 연도와 겹쳐도 되지만, 겹치지 않을수록 진짜 예측력을 평가할 수 있습니다.")

        if not vf_products or not vf_train_years or not vf_eval_years:
            st.warning("👈 상품, 학습 연도, 검증 연도를 모두 선택해주세요.")
            st.stop()

        train_data_vf = merged[merged["연"].isin(vf_train_years)]
        eval_data_vf  = merged[merged["연"].isin(vf_eval_years)]

        if len(train_data_vf) < 12:
            st.error("학습 데이터가 12건 미만입니다. 학습 연도를 추가해주세요.")
            st.stop()
        if eval_data_vf.empty:
            st.error("검증 연도에 해당하는 데이터가 없습니다.")
            st.stop()

        x_train_vf = train_data_vf["월평균기온"].values.astype(float)

        naive_label = f"단순{len(vf_train_years)}년평균"
        naive_by_product = {}
        for prod in vf_products:
            naive_by_product[prod] = train_data_vf.groupby("월")[prod].mean()

        # ── A. 기온–공급량 상관 (Poly-3, 90% CI) — 일별 데이터 (Sheet 2: 일자·공급량(MJ)·평균기온) ──
        st.markdown("---")
        st.markdown("### 🧮 A. 기온–공급량 상관 (Poly-3, 90% CI)")
        if temp_daily is None or "공급량_MJ" not in temp_daily.columns:
            st.info("일별 공급량 데이터(Sheet 2 '공급량(MJ)' 열)를 불러오지 못해 상관 그래프를 표시할 수 없습니다.")
        else:
            daily_corr = temp_daily[temp_daily["연"].isin(vf_train_years)]
            daily_corr = daily_corr[daily_corr["공급량_MJ"].notna() & (daily_corr["공급량_MJ"] > 0)
                                    & daily_corr["평균기온"].notna()]
            fig_corr, r2_corr, eq_corr = make_temp_supply_corr_chart(
                daily_corr["평균기온"].values.astype(float),
                daily_corr["공급량_MJ"].values.astype(float), marker_size=5)
            if fig_corr is None:
                st.info("선택한 학습 연도에 일별 공급량 데이터가 부족합니다.")
            else:
                _d0, _d1 = daily_corr["일자"].min(), daily_corr["일자"].max()
                st.markdown(f"**R²={r2_corr:.3f} · 식: {eq_corr}**")
                # 마우스 휠로 확대/축소, 드래그로 이동, 더블클릭으로 원래 크기
                st.plotly_chart(fig_corr, use_container_width=True,
                                config=dict(scrollZoom=True, displaylogo=False, doubleClick="reset"),
                                key="vf_corr_daily")
                st.caption("🖱️ 그래프 위에서 마우스 휠: 확대/축소 · 드래그: 이동 · 더블클릭: 원래 크기")
                st.caption(md_safe_corr(
                    f"일일 총공급량(MJ) vs 일평균기온 · 학습 연도 {fmt_years_corr(vf_train_years)} "
                    f"({_d0:%Y-%m-%d}~{_d1:%Y-%m-%d}, {len(daily_corr):,}일) · "
                    f"음영 = Poly-3 회귀선의 90% 신뢰구간 · 출처: 일별 기온/공급량 시트"))

        st.markdown("---")
        st.markdown(f"""
**모델 비교 설명**
- **Poly-3 단일**: 전체 기온 범위를 하나의 3차 다항식으로 학습 (기존 방식)
- **분리·3차식**: 동절기(≤{WINTER_T:.0f}℃)와 하절기(≥{SUMMER_T:.0f}℃)를 각각 3차식으로 분리 학습 (참고용)
- **분리·2차식**: 동절기/하절기를 각각 2차식으로 분리 학습 (하절기 표본 부족 시 3차식보다 안정적)
- **{naive_label}**: 학습 연도의 월별 평균값을 그대로 사용 (기온 무관 베이스라인)
""")

        for prod in vf_products:
            st.markdown(f'<div class="sub">📦 {prod}</div>', unsafe_allow_html=True)
            y_train_vf = train_data_vf[prod].values.astype(float)
            x_eval = eval_data_vf["월평균기온"].values.astype(float)
            y_actual = eval_data_vf[prod].values.astype(float)

            y_pred_v1, r2_train, model_vf, poly_vf = fit_poly3(x_train_vf, y_train_vf, x_eval)

            train_for_split = train_data_vf[["월평균기온", prod]].rename(
                columns={"월평균기온": "기온_split", prod: "공급량_split"})
            models_v2, w_data_v2, s_data_v2 = fit_piecewise_seasonal_models(
                train_for_split, x_col="기온_split", y_col="공급량_split", degree=3)
            has_v2 = models_v2["winter"] is not None and models_v2["summer"] is not None
            y_pred_v2 = predict_piecewise_seasonal(models_v2, x_eval) if has_v2 else np.full_like(x_eval, np.nan)

            models_v3, w_data_v3, s_data_v3 = fit_piecewise_seasonal_models(
                train_for_split, x_col="기온_split", y_col="공급량_split", degree=2)
            has_v3 = models_v3["winter"] is not None and models_v3["summer"] is not None
            y_pred_v3 = predict_piecewise_seasonal(models_v3, x_eval) if has_v3 else np.full_like(x_eval, np.nan)

            naive_vals = eval_data_vf["월"].map(naive_by_product[prod]).values.astype(float)

            valid_mask = ~np.isnan(y_pred_v1) & ~np.isnan(y_actual)
            if valid_mask.sum() < 3:
                st.warning(f"{prod}: 검증 가능한 데이터가 3건 미만입니다.")
                continue

            def _calc_r2_mae(y_true, y_pred_arr):
                vm = ~np.isnan(y_pred_arr) & ~np.isnan(y_true)
                if vm.sum() < 3:
                    return np.nan, np.nan
                return (r2_score(y_true[vm], y_pred_arr[vm]),
                        np.mean(np.abs(y_pred_arr[vm] - y_true[vm])))

            r2_v1, mae_v1 = _calc_r2_mae(y_actual, y_pred_v1)
            r2_v2, mae_v2 = _calc_r2_mae(y_actual, y_pred_v2)
            r2_v3, mae_v3 = _calc_r2_mae(y_actual, y_pred_v3)
            r2_naive, mae_naive = _calc_r2_mae(y_actual, naive_vals)

            metrics_vf = [
                {"label": "Poly-3 단일", "r2": r2_v1, "mae": mae_v1, "delta": None},
            ]
            if has_v2:
                metrics_vf.append({"label": "분리·3차식(참고)", "r2": r2_v2, "mae": mae_v2,
                                   "delta": r2_v2 - r2_v1 if not np.isnan(r2_v2) else None})
            if has_v3:
                metrics_vf.append({"label": "분리·2차식", "r2": r2_v3, "mae": mae_v3,
                                   "delta": r2_v3 - r2_v1 if not np.isnan(r2_v3) else None})
            metrics_vf.append({"label": f"{naive_label}", "r2": r2_naive, "mae": mae_naive, "delta": None})

            valid_maes = [m["mae"] for m in metrics_vf if not np.isnan(m["mae"])]
            best_mae = min(valid_maes) if valid_maes else None
            mcols_vf = st.columns(len(metrics_vf))
            for i, m in enumerate(metrics_vf):
                lbl = f'✅ {m["label"]}' if (best_mae is not None and m["mae"] == best_mae) else m["label"]
                if not np.isnan(m["r2"]) and not np.isnan(m["mae"]):
                    render_r2_mae_card(mcols_vf[i], lbl, m["r2"], m["mae"], delta_r2=m["delta"])
                else:
                    mcols_vf[i].markdown(f'<div style="font-size:0.8rem;color:#666;">{m["label"]}</div>'
                                         '<div style="color:#999;">데이터 부족</div>', unsafe_allow_html=True)

            st.caption(f"Poly-3 학습 R² = {r2_train:.4f} | {poly_eq_text(model_vf)}")

            if has_v3:
                cw_vf = models_v3["winter"].named_steps["linearregression"].coef_
                iw_vf = models_v3["winter"].named_steps["linearregression"].intercept_
                cs_vf = models_v3["summer"].named_steps["linearregression"].coef_
                is_vf = models_v3["summer"].named_steps["linearregression"].intercept_
                r2_w_vf = r2_score(w_data_v3["공급량_split"],
                                   models_v3["winter"].predict(w_data_v3[["기온_split"]]))
                r2_s_vf = r2_score(s_data_v3["공급량_split"],
                                   models_v3["summer"].predict(s_data_v3[["기온_split"]]))
                st.caption(f"분리·2차식 — 동절기(n={len(w_data_v3)}, R²={r2_w_vf:.4f}): "
                           f"{poly_eq_str(cw_vf, iw_vf)} | "
                           f"하절기(n={len(s_data_v3)}, R²={r2_s_vf:.4f}): "
                           f"{poly_eq_str(cs_vf, is_vf)}")

            eval_comp = eval_data_vf[["연", "월"]].copy()
            eval_comp["Year_Month"] = eval_comp.apply(
                lambda r: f"{int(r['연'])}-{int(r['월']):02d}", axis=1)
            eval_comp["실적"] = y_actual
            eval_comp["Poly-3 단일"] = np.round(y_pred_v1).astype(float)
            if has_v2:
                eval_comp["분리·3차식"] = np.round(y_pred_v2).astype(float)
            if has_v3:
                eval_comp["분리·2차식"] = np.round(y_pred_v3).astype(float)
            eval_comp[naive_label] = np.round(naive_vals).astype(float)
            eval_comp["월평균기온"] = x_eval

            chart_cols = ["실적", "Poly-3 단일"]
            if has_v2:
                chart_cols.append("분리·3차식")
            if has_v3:
                chart_cols.append("분리·2차식")
            chart_cols.append(naive_label)

            show_temp_vf = st.checkbox("🌡️ 실제기온 표시", key=f"vf_temp_{prod}")
            render_line_chart(eval_comp, "Year_Month", chart_cols, height=420,
                              secondary_col="월평균기온" if show_temp_vf else None,
                              secondary_name="실제기온(℃)",
                              show_hdd_cdd=show_temp_vf)

            st.markdown("**📌 표에 표시할 항목 선택** (아래 연도별·월별 표에만 반영)")
            selected_vf = st.multiselect(
                "표시할 시리즈", options=chart_cols, default=chart_cols,
                key=f"vf_series_{prod}")
            if not selected_vf:
                st.info("표시할 항목을 1개 이상 선택해주세요.")
                selected_vf = chart_cols
            table_series_vf = _ensure_baseline_cols(selected_vf, "실적", has_plan=False)

            st.markdown("**📆 연도별 실적 대비 차이 요약**")
            yearly_table_vf = render_yearly_diff_table(eval_comp, "실적", table_series_vf,
                                     key_prefix=f"vf_yearly_{prod}",
                                     target_label="실적")

            diff_df = _build_diff_table(eval_comp, "Year_Month", "실적",
                                        table_series_vf, target_label="실적")
            st.markdown("**🗂️ 월별 상세 비교**")
            render_diff_table(diff_df, "Year_Month", target_col="실적",
                              key_prefix=f"vf_monthly_{prod}")

            with st.expander(f"🔎 {prod} — 기온↔공급량 산점도 (학습 데이터)"):
                fig_sc = _make_scatter_chart(x_train_vf, y_train_vf,
                    f"{prod} — 기온 vs 공급량", "기온 (℃)", "공급량 (MJ)", r2_train)
                st.plotly_chart(fig_sc, use_container_width=True,
                                config=dict(scrollZoom=True, displaylogo=False))

            csv_vf = diff_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(f"📥 {prod} 검증 결과 다운로드", data=csv_vf,
                               file_name=f"공급량검증_{prod}.csv", mime="text/csv",
                               key=f"dl_vf_{prod}")
            st.markdown("---")

        # ═══ 검증 탭 내 미래 예측 섹션 ═══
        st.markdown("### 📈 미래 공급량 예측")
        st.markdown("""
        <div class="info-box">
        위 검증에서 사용한 <b>학습 연도·상품</b> 설정을 그대로 이어받아 미래 예측을 수행합니다.<br>
        아래에서 <b>예상기온 산출 기준 연도</b>와 <b>예측 기간</b>을 설정하세요.<br>
        4가지 모델 예측을 비교한 뒤, 하단에서 <b>모델을 선택</b>하면 Best/Conservative 시나리오도 확인할 수 있습니다.
        </div>
        """, unsafe_allow_html=True)

        # 미래 공급량 예측 활성화 버튼 (기본값: 비활성화)
        vf_future_enabled = st.toggle("📈 미래 공급량 예측 활성화", value=False, key="vf_future_enabled")
        if not vf_future_enabled:
            st.caption("👆 활성화하면 기온 시나리오·예측 기간 설정과 미래 공급량 예측 기능이 표시됩니다.")
            st.stop()

        st.markdown('<div class="sub">🌡️ 기온 시나리오 선택</div>', unsafe_allow_html=True)
        vf_temp_scenarios = st.multiselect(
            "시나리오 선택",
            options=["3년 평균", "Max,min제외", "전년도 기온", "이상기온제외", "추세반영기온"],
            default=["3년 평균", "Max,min제외", "전년도 기온", "이상기온제외", "추세반영기온"],
            key="vf_temp_scenarios_v1")

        st.markdown('<div class="sub">📅 예측 기간</div>', unsafe_allow_html=True)
        pc1_vf, pc2_vf, pc3_vf, pc4_vf = st.columns(4)
        with pc1_vf:
            pred_start_y_vf = st.selectbox("시작 연도", list(range(2020, 2036)), index=6, key="pred_sy_vf")
        with pc2_vf:
            pred_start_m_vf = st.selectbox("시작 월", list(range(1, 13)), index=0, key="pred_sm_vf")
        with pc3_vf:
            pred_end_y_vf = st.selectbox("종료 연도", list(range(2020, 2036)), index=7, key="pred_ey_vf")
        with pc4_vf:
            pred_end_m_vf = st.selectbox("종료 월", list(range(1, 13)), index=11, key="pred_em_vf")

        use_y1_temp = st.checkbox(
            "📅 Y-1 기온사용 (예측 종료 연도에 직전연도 기온 적용)",
            key="use_y1_temp")
        if use_y1_temp:
            st.caption("👆 종료 연도에 대해 직전연도(Y-1)의 완료된 월은 해당 기온을, "
                       "미완료 월(현재 월 포함)은 Y-2 기온을 적용하여 해당 연도만 예측합니다.")

        _pred_params = (tuple(sorted(vf_temp_scenarios)),
                        pred_start_y_vf, pred_start_m_vf,
                        pred_end_y_vf, pred_end_m_vf,
                        use_y1_temp)
        if st.session_state.get("_pred_params_last") != _pred_params:
            st.session_state["supply_pred_run"] = False

        if st.button("🧮 공급량 예측 실행", type="primary", key="btn_supply_pred_vf"):
            st.session_state["supply_pred_run"] = True
            st.session_state["_pred_params_last"] = _pred_params

        if st.session_state.get("supply_pred_run", False):
            if not vf_products:
                st.warning("예측할 상품을 선택해주세요 (상단 '검증 상품 선택')."); st.stop()
            if not vf_train_years:
                st.warning("학습 연도를 선택해주세요."); st.stop()
            if not vf_temp_scenarios:
                st.warning("기온 시나리오를 선택해주세요."); st.stop()

            train_data_pred = merged[merged["연"].isin(vf_train_years)]
            if len(train_data_pred) < 12:
                st.error("학습 데이터가 12건 미만입니다. 학습 연도를 추가해주세요."); st.stop()

            all_temp_years = sorted(merged["연"].unique())

            x_train_pred = train_data_pred["월평균기온"].values.astype(float)

            f_start_vf = pd.Timestamp(year=pred_start_y_vf, month=pred_start_m_vf, day=1)
            f_end_vf   = pd.Timestamp(year=pred_end_y_vf,   month=pred_end_m_vf,   day=1)
            if f_end_vf < f_start_vf:
                st.error("예측 종료가 시작보다 앞입니다."); st.stop()

            fut_months_vf = pd.date_range(start=f_start_vf, end=f_end_vf, freq="MS")
            fut_df_vf = pd.DataFrame({"연": fut_months_vf.year, "월": fut_months_vf.month})

            if forecast_temp_df is not None:
                fut_df_vf = fut_df_vf.merge(forecast_temp_df[["연", "월", "예상기온"]],
                    on=["연", "월"], how="left")
            else:
                fut_df_vf["예상기온"] = np.nan

            actual_temp_lookup = temp_monthly.set_index(["연", "월"])["월평균기온"]
            for idx in fut_df_vf.index:
                if pd.isna(fut_df_vf.loc[idx, "예상기온"]):
                    key = (int(fut_df_vf.loc[idx, "연"]), int(fut_df_vf.loc[idx, "월"]))
                    if key in actual_temp_lookup.index:
                        fut_df_vf.loc[idx, "예상기온"] = actual_temp_lookup.loc[key]

            actual_years_set = set(int(y) for y in temp_monthly["연"].unique())

            actual_months_map = {}
            for pred_y in sorted(fut_df_vf["연"].unique()):
                pred_y = int(pred_y)
                filled = fut_df_vf[(fut_df_vf["연"] == pred_y) & fut_df_vf["예상기온"].notna()]
                actual_months_map[pred_y] = sorted(int(m) for m in filled["월"])

            # ── 빈 월을 선택된 첫 번째 시나리오 기온으로 채움 ──
            first_scenario_name = vf_temp_scenarios[0]
            scenario_temps_map = {}  # {pred_y: {시나리오명: {월: 기온}}}
            rolling_3yr_estimates_vf = {}  # 롤링 3년평균용 누적 추정값
            for pred_y in sorted(fut_df_vf["연"].unique()):
                pred_y = int(pred_y)
                missing_mask = (fut_df_vf["연"] == pred_y) & fut_df_vf["예상기온"].isna()
                scenarios_for_y = _compute_temp_scenarios(temp_monthly, list(years_all), pred_y,
                                                          prev_3yr_estimates=rolling_3yr_estimates_vf)
                # 이번 연도의 3년평균 결과를 다음 연도 계산에 사용하도록 저장
                if "3년 평균" in scenarios_for_y:
                    rolling_3yr_estimates_vf[pred_y] = scenarios_for_y["3년 평균"]
                scenario_temps_map[pred_y] = {
                    name: scenarios_for_y[name]
                    for name in vf_temp_scenarios if name in scenarios_for_y
                }
                if not missing_mask.any():
                    continue
                # 첫 번째 선택 시나리오의 기온으로 빈 월 채움
                fill_temps = scenarios_for_y.get(first_scenario_name, {})
                fut_df_vf.loc[missing_mask, "예상기온"] = \
                    fut_df_vf.loc[missing_mask, "월"].map(fill_temps)

            if fut_df_vf["예상기온"].isna().any():
                st.warning("일부 월은 선택한 연도만으로는 예상기온을 정하지 못해, 전체 연도 평균으로 대신 채웠습니다.")
                overall_avg_vf = merged.groupby("월")["월평균기온"].mean()
                miss_vf2 = fut_df_vf["예상기온"].isna()
                fut_df_vf.loc[miss_vf2, "예상기온"] = fut_df_vf.loc[miss_vf2, "월"].map(overall_avg_vf)
            if fut_df_vf["예상기온"].isna().any():
                fallback_single_vf = merged["월평균기온"].mean()
                fut_df_vf["예상기온"] = fut_df_vf["예상기온"].fillna(fallback_single_vf)

            y1_cap_text = None
            if use_y1_temp:
                from datetime import date as _date
                _today = _date.today()
                target_y1_year = pred_end_y_vf
                prev_year = target_y1_year - 1
                prev2_year = target_y1_year - 2

                if prev_year == _today.year:
                    complete_months_y1 = list(range(1, _today.month))
                    incomplete_months_y1 = list(range(_today.month, 13))
                elif prev_year < _today.year:
                    complete_months_y1 = list(range(1, 13))
                    incomplete_months_y1 = []
                else:
                    complete_months_y1 = []
                    incomplete_months_y1 = list(range(1, 13))

                actual_temp_idx_y1 = temp_monthly.set_index(["연", "월"])["월평균기온"]
                y1_temps = {}
                y1_source_info = {}

                for m in range(1, 13):
                    if m in complete_months_y1:
                        key = (prev_year, m)
                        if key in actual_temp_idx_y1.index:
                            y1_temps[m] = actual_temp_idx_y1.loc[key]
                            y1_source_info[m] = f"{prev_year}년"
                        else:
                            key2 = (prev2_year, m)
                            if key2 in actual_temp_idx_y1.index:
                                y1_temps[m] = actual_temp_idx_y1.loc[key2]
                                y1_source_info[m] = f"{prev2_year}년(폴백)"
                    else:
                        key2 = (prev2_year, m)
                        if key2 in actual_temp_idx_y1.index:
                            y1_temps[m] = actual_temp_idx_y1.loc[key2]
                            y1_source_info[m] = f"{prev2_year}년"
                        else:
                            overall_m = temp_monthly[temp_monthly["월"] == m]["월평균기온"].mean()
                            y1_temps[m] = overall_m
                            y1_source_info[m] = "전체평균(폴백)"

                y1_mask = (fut_df_vf["연"] == target_y1_year)
                if y1_mask.any():
                    fut_df_vf.loc[y1_mask, "예상기온"] = \
                        fut_df_vf.loc[y1_mask, "월"].map(y1_temps)

                if complete_months_y1 and incomplete_months_y1:
                    y1_cap_text = (f"{target_y1_year}년: Y-1 기온 적용 "
                                   f"(1~{max(complete_months_y1)}월→{prev_year}년, "
                                   f"{min(incomplete_months_y1)}~12월→{prev2_year}년, "
                                   f"기준일 {_today.strftime('%Y-%m-%d')})")
                elif complete_months_y1:
                    y1_cap_text = f"{target_y1_year}년: Y-1 기온 적용 (1~12월 모두 {prev_year}년)"
                else:
                    y1_cap_text = f"{target_y1_year}년: Y-1 기온 적용 (1~12월 모두 {prev2_year}년)"

            cap_parts = []
            for py in sorted(set(int(y) for y in fut_df_vf["연"].unique())):
                if use_y1_temp and py == pred_end_y_vf and y1_cap_text:
                    cap_parts.append(y1_cap_text)
                    continue
                total_months = len(fut_df_vf[fut_df_vf["연"] == py])
                actual_ms = actual_months_map.get(py, [])
                n_actual = len(actual_ms)
                if n_actual == total_months:
                    cap_parts.append(f"{py}년: 실측기온")
                elif n_actual > 0:
                    max_actual_m = max(actual_ms)
                    cap_parts.append(
                        f"{py}년: 1~{max_actual_m}월 실측, "
                        f"{max_actual_m+1}~12월 {first_scenario_name}")
                else:
                    cap_parts.append(f"{py}년→{first_scenario_name}")
            cap_method = "Y-1 기온 적용" if use_y1_temp else first_scenario_name
            st.caption(f"🌡️ 예상기온 산출 ({cap_method}): " + " | ".join(cap_parts))

            naive_label_pred = "단순평균"

            fut_df_vf["Year_Month"] = fut_df_vf.apply(
                lambda r: f"{int(r['연'])}-{int(r['월']):02d}", axis=1)

            for prod in vf_products:
                y_train_pred = train_data_pred[prod].values.astype(float)
                st.markdown(f'<div class="sub">📦 {prod}</div>', unsafe_allow_html=True)

                x_fut_normal = fut_df_vf["예상기온"].values.astype(float)

                y_p1, r2_tr_p, model_p, poly_p = fit_poly3(x_train_pred, y_train_pred, x_fut_normal)
                y_p1 = np.clip(np.rint(y_p1).astype(np.int64), 0, None)

                train_for_split_p = train_data_pred[["월평균기온", prod]].rename(
                    columns={"월평균기온": "기온_split", prod: "공급량_split"})
                models_p2, _, _ = fit_piecewise_seasonal_models(
                    train_for_split_p, x_col="기온_split", y_col="공급량_split", degree=3)
                has_p2 = models_p2["winter"] is not None and models_p2["summer"] is not None
                y_p2 = np.clip(np.rint(predict_piecewise_seasonal(models_p2, x_fut_normal)).astype(np.int64), 0, None) \
                    if has_p2 else np.full(len(x_fut_normal), np.nan)

                models_p3, _, _ = fit_piecewise_seasonal_models(
                    train_for_split_p, x_col="기온_split", y_col="공급량_split", degree=2)
                has_p3 = models_p3["winter"] is not None and models_p3["summer"] is not None
                y_p3 = np.clip(np.rint(predict_piecewise_seasonal(models_p3, x_fut_normal)).astype(np.int64), 0, None) \
                    if has_p3 else np.full(len(x_fut_normal), np.nan)

                y_p4 = np.full(len(fut_df_vf), np.nan)
                _basis = merged[merged["연"].isin(vf_train_years)]
                _monthly_avg = _basis.groupby("월")[prod].mean()
                for _py in sorted(fut_df_vf["연"].unique()):
                    _py = int(_py)
                    _mask = (fut_df_vf["연"] == _py)
                    y_p4[_mask.values] = fut_df_vf.loc[_mask, "월"].map(_monthly_avg).values

                pred_comp = fut_df_vf[["연", "월", "Year_Month", "예상기온"]].copy()
                pred_comp["Poly-3 단일"] = y_p1
                if has_p2:
                    pred_comp["분리·3차식"] = y_p2
                if has_p3:
                    pred_comp["분리·2차식"] = y_p3
                pred_comp[naive_label_pred] = np.round(y_p4).astype(float)

                fut_years_set = set(int(y) for y in fut_df_vf["연"].unique())
                if prod in supply_df.columns:
                    _sup_tmp = supply_df[[prod]].copy()
                    _sup_tmp["연"] = _sup_tmp.index.year
                    _sup_tmp["월"] = _sup_tmp.index.month
                    _sup_tmp = _sup_tmp[_sup_tmp["연"].isin(fut_years_set)]
                    _sup_tmp = _sup_tmp[_sup_tmp[prod] > 0]
                    actual_in_fut = _sup_tmp[["연", "월", prod]].rename(columns={prod: "실적"})
                else:
                    actual_in_fut = merged[merged["연"].isin(fut_years_set)][["연", "월", prod]].rename(
                        columns={prod: "실적"})
                if not actual_in_fut.empty:
                    pred_comp = pred_comp.merge(actual_in_fut, on=["연", "월"], how="left")
                has_actual_pred = "실적" in pred_comp.columns and pred_comp["실적"].notna().any()

                agg_cols_pred = (["실적"] if has_actual_pred else []) + ["Poly-3 단일"]
                if has_p2:
                    agg_cols_pred.append("분리·3차식")
                if has_p3:
                    agg_cols_pred.append("분리·2차식")
                agg_cols_pred.append(naive_label_pred)

                st.caption(f"Poly-3 Train R² = {r2_tr_p:.4f} | {poly_eq_text(model_p)}")

                show_temp_pred = st.checkbox("🌡️ 예상기온 표시", key=f"pred_temp_{prod}")
                render_line_chart(pred_comp, "Year_Month", agg_cols_pred, height=420,
                                  secondary_col="예상기온" if show_temp_pred else None,
                                  secondary_name="예상기온(℃)",
                                  show_hdd_cdd=show_temp_pred)

                st.markdown("**📌 표에 표시할 항목 선택** (아래 연도별·월별 표에만 반영됩니다)")
                selected_pred = st.multiselect(
                    "표시할 시리즈", options=agg_cols_pred, default=agg_cols_pred,
                    key=f"pred_series_{prod}")
                if not selected_pred:
                    st.info("표시할 항목을 1개 이상 선택해주세요.")
                    selected_pred = agg_cols_pred

                if has_actual_pred:
                    pred_target_col = "실적"
                    table_series_pred = _ensure_baseline_cols(selected_pred, pred_target_col, has_plan=False)
                else:
                    pred_target_col = None
                    table_series_pred = [c for c in selected_pred if c in pred_comp.columns]

                st.markdown("**📆 연도별 시나리오 합산**")
                render_yearly_diff_table(pred_comp, pred_target_col, table_series_pred,
                                         key_prefix=f"pred_yearly_{prod}",
                                         target_label="실적" if has_actual_pred else None,
                                         show_mae=has_actual_pred)

                diff_pred = _build_diff_table(pred_comp, "Year_Month", pred_target_col,
                                               table_series_pred,
                                               target_label="실적" if has_actual_pred else None)
                diff_pred = diff_pred.merge(
                    pred_comp[["Year_Month", "예상기온"]], on="Year_Month", how="left")
                cols_order_pred = ["Year_Month", "예상기온"] + [c for c in diff_pred.columns
                                                                if c not in ("Year_Month", "예상기온")]
                disp_pred = diff_pred[cols_order_pred]
                st.markdown("**🗂️ 월별 시나리오**")
                render_diff_table(disp_pred, "Year_Month",
                                  target_col=pred_target_col if (pred_target_col and pred_target_col in disp_pred.columns) else None,
                                  key_prefix=f"pred_monthly_{prod}",
                                  show_mae=has_actual_pred)

                csv_pred = disp_pred.to_csv(index=False).encode("utf-8-sig")
                st.download_button(f"📥 {prod} 예측 결과 다운로드", data=csv_pred,
                                   file_name=f"공급량예측_{prod}.csv", mime="text/csv",
                                   key=f"dl_pred_{prod}")

                st.markdown("---")
                st.markdown(f'<div class="sub">🎯 {prod} — 모델 선택 시나리오 (Best / Conservative)</div>',
                            unsafe_allow_html=True)

                model_options_sc = ["① Poly-3 단일"]
                if has_p2:
                    model_options_sc.append("② 분리·3차식(참고)")
                if has_p3:
                    model_options_sc.append("③ 분리·2차식")
                model_options_sc.append(f"④ {naive_label_pred}")

                sc_model_sel = st.selectbox(
                    "예측 모델 선택", options=model_options_sc, key=f"sc_model_{prod}")

                sc1_vf, sc2_vf, sc3_vf = st.columns(3)
                with sc1_vf:
                    d_norm_vf = st.number_input("Normal Δ°C", value=0.0, step=0.1,
                                                format="%.1f", key=f"d_norm_{prod}")
                with sc2_vf:
                    d_best_vf = st.number_input("Best Δ°C", value=-1.0, step=0.1,
                                                format="%.1f", key=f"d_best_{prod}")
                with sc3_vf:
                    d_cons_vf = st.number_input("Conservative Δ°C", value=1.0, step=0.1,
                                                format="%.1f", key=f"d_cons_{prod}")

                scenarios_vf = {"Normal": d_norm_vf, "Best": d_best_vf, "Conservative": d_cons_vf}
                scenario_results = {}

                for sname, delta in scenarios_vf.items():
                    x_sc = (fut_df_vf["예상기온"] + delta).values.astype(float)
                    if sc_model_sel.startswith("①"):
                        y_sc, _, _, _ = fit_poly3(x_train_pred, y_train_pred, x_sc)
                        y_sc = np.clip(np.rint(y_sc).astype(np.int64), 0, None)
                    elif sc_model_sel.startswith("②"):
                        y_sc = predict_piecewise_seasonal(models_p2, x_sc)
                        y_sc = np.clip(np.rint(y_sc).astype(np.int64), 0, None)
                    elif sc_model_sel.startswith("③"):
                        y_sc = predict_piecewise_seasonal(models_p3, x_sc)
                        y_sc = np.clip(np.rint(y_sc).astype(np.int64), 0, None)
                    else:
                        y_sc = np.round(y_p4).astype(np.int64)
                    scenario_results[sname] = y_sc

                sc_table = fut_df_vf[["연", "월"]].copy()
                for sname in scenarios_vf:
                    sc_table[sname] = scenario_results[sname]

                # ── 연도별 합계 박스 (Normal 대비 차이·비율) ──
                sc_yearly_totals = {}
                for sname in scenarios_vf:
                    sc_table[sname] = sc_table[sname].astype(float)
                    yearly_sums = sc_table.groupby("연")[sname].sum()
                    for y_val, s_val in yearly_sums.items():
                        if y_val not in sc_yearly_totals:
                            sc_yearly_totals[y_val] = {}
                        sc_yearly_totals[y_val][sname] = int(s_val)

                # (1) Normal/Best/Conservative 비교 박스 — 첫 번째 예측연도만
                sc_box_bg = {"Normal": "#f1f5f9", "Best": "#dbeafe", "Conservative": "#fef3c7"}
                sc_box_bd = {"Normal": "#94a3b8", "Best": "#3b82f6", "Conservative": "#f59e0b"}
                sc_box_tx = {"Normal": "#334155", "Best": "#1e40af", "Conservative": "#92400e"}

                first_year = min(sc_yearly_totals.keys())
                st.markdown(f"**📊 {int(first_year)}년 시나리오별 연간 총량 (Normal 대비)**")
                sc_box_cols = st.columns(len(scenarios_vf))
                normal_total_first = sc_yearly_totals[first_year].get("Normal", 0)
                for i, sname in enumerate(scenarios_vf):
                    total_val = sc_yearly_totals[first_year].get(sname, 0)
                    bg = sc_box_bg.get(sname, "#f1f5f9")
                    bd = sc_box_bd.get(sname, "#94a3b8")
                    tx = sc_box_tx.get(sname, "#334155")
                    diff_html = ""
                    if sname != "Normal" and normal_total_first > 0:
                        diff_val = total_val - normal_total_first
                        ratio_val = (total_val / normal_total_first - 1) * 100
                        diff_sign = "+" if diff_val >= 0 else ""
                        ratio_sign = "+" if ratio_val >= 0 else ""
                        diff_color = "#dc2626" if diff_val < 0 else "#166534"
                        diff_html = (f'<div style="font-size:0.75rem; color:{diff_color}; margin-top:4px;">'
                                     f'차이: {diff_sign}{diff_val:,.0f}<br>'
                                     f'비율: {ratio_sign}{ratio_val:.1f}%</div>')
                    sc_box_cols[i].markdown(f"""
<div style="background:{bg}; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid {bd};">
<div style="font-size:0.85rem; color:{tx}; font-weight:600;">{sname}</div>
<div style="font-size:1.5rem; font-weight:700; color:#1f2937;">{total_val:,}</div>
{diff_html}
</div>""", unsafe_allow_html=True)
                st.caption("※ Normal 대비 차이·비율 표시")

                # (2) 연도별 총합 박스 (Y-1 대비 차이·비율)
                sorted_sc_years = sorted(sc_yearly_totals.keys())
                if len(sorted_sc_years) > 0:
                    st.markdown("**📊 연도별 총합 (Normal 기준, Y-1 대비)**")
                    yr_box_cols = st.columns(len(sorted_sc_years))
                    yr_bg_list = ["#f1f5f9", "#e2e8f0", "#dbeafe", "#e0e7ff", "#ede9fe"]
                    yr_bd_list = ["#94a3b8", "#64748b", "#3b82f6", "#6366f1", "#8b5cf6"]
                    yr_tx_list = ["#334155", "#1e293b", "#1e40af", "#4338ca", "#5b21b6"]
                    for idx, y_val in enumerate(sorted_sc_years):
                        ci = idx % len(yr_bg_list)
                        normal_val = sc_yearly_totals[y_val].get("Normal", 0)
                        diff_html_yr = ""
                        prev_y = y_val - 1
                        if prev_y in sc_yearly_totals:
                            prev_normal = sc_yearly_totals[prev_y].get("Normal", 0)
                            if prev_normal > 0:
                                d_val = normal_val - prev_normal
                                r_val = (normal_val / prev_normal - 1) * 100
                                ds = "+" if d_val >= 0 else ""
                                rs = "+" if r_val >= 0 else ""
                                dc = "#dc2626" if d_val < 0 else "#166534"
                                diff_html_yr = (f'<div style="font-size:0.75rem; color:{dc}; margin-top:4px;">'
                                                f'차이: {ds}{d_val:,.0f}<br>'
                                                f'비율: {rs}{r_val:.1f}%</div>')
                        yr_box_cols[idx].markdown(f"""
<div style="background:{yr_bg_list[ci]}; border-radius:8px; padding:12px 16px; text-align:center; border:2px solid {yr_bd_list[ci]};">
<div style="font-size:0.85rem; color:{yr_tx_list[ci]}; font-weight:600;">{int(y_val)}년 총합</div>
<div style="font-size:1.5rem; font-weight:700; color:#1f2937;">{normal_val:,}</div>
{diff_html_yr}
</div>""", unsafe_allow_html=True)
                    st.caption("※ Y-1(전년도) 대비 차이·비율 표시")

                # ── 월별 상세 테이블 ──
                sum_row_sc = {"연": "합계", "월": ""}
                for sname in scenarios_vf:
                    sum_row_sc[sname] = int(sc_table[sname].sum())
                sc_table_full = pd.concat([sc_table, pd.DataFrame([sum_row_sc])], ignore_index=True)
                render_centered_table(sc_table_full, int_cols=list(scenarios_vf.keys()))

                # ── Best/Conservative 다운로드 (CSV + Excel) ──
                sc_info_lines = [
                    f"# 상품: {prod}",
                    f"# 학습연도: {', '.join(str(y) for y in sorted(vf_train_years))}",
                    f"# 기온적용: 월평균기온 (전월 1일~당월 말일 평균)",
                    f"# 기온시나리오: {', '.join(vf_temp_scenarios)}",
                    f"# 예측모델: {sc_model_sel}",
                    f"# Normal Δ°C={d_norm_vf}, Best Δ°C={d_best_vf}, Conservative Δ°C={d_cons_vf}",
                ]
                sc_header = "\n".join(sc_info_lines) + "\n"
                sc_dl_df = sc_table_full.copy()
                sc_dl_df[list(scenarios_vf.keys())] = sc_dl_df[list(scenarios_vf.keys())].apply(
                    lambda c: pd.to_numeric(c, errors='coerce'))

                sc_csv = (sc_header + sc_dl_df.to_csv(index=False)).encode("utf-8-sig")

                dl_sc1, dl_sc2 = st.columns(2)
                with dl_sc1:
                    st.download_button(
                        f"📥 {prod} Best/Conservative CSV 다운로드",
                        data=sc_csv,
                        file_name=f"Best_Conservative_{prod}.csv",
                        mime="text/csv",
                        key=f"dl_sc_csv_{prod}")
                with dl_sc2:
                    import io as _io
                    sc_xlsx_buf = _io.BytesIO()
                    with pd.ExcelWriter(sc_xlsx_buf, engine="openpyxl") as writer:
                        # 정보 시트
                        info_df = pd.DataFrame({"설정정보": [
                            f"상품: {prod}",
                            f"학습연도: {', '.join(str(y) for y in sorted(vf_train_years))}",
                            f"기온적용: 월평균기온 (전월 1일~당월 말일 평균)",
                            f"기온시나리오: {', '.join(vf_temp_scenarios)}",
                            f"예측모델: {sc_model_sel}",
                            f"Normal Δ°C={d_norm_vf}, Best Δ°C={d_best_vf}, Conservative Δ°C={d_cons_vf}",
                        ]})
                        info_df.to_excel(writer, sheet_name="설정정보", index=False)
                        sc_dl_df.to_excel(writer, sheet_name="Best_Conservative", index=False)
                    st.download_button(
                        f"📥 {prod} Best/Conservative Excel 다운로드",
                        data=sc_xlsx_buf.getvalue(),
                        file_name=f"Best_Conservative_{prod}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"dl_sc_xlsx_{prod}")

                st.markdown("---")

    # ═══ TAB 3: 공급량 예측 ═══
    elif selected_menu == menu_options[3]:
        st.markdown("### 📈 공급량 예측 (Poly-3)")
        c1, c2 = st.columns(2)
        with c1:
            pred_products = st.multiselect("예측 상품 선택", options=available_products,
                default=["개별난방용"] if "개별난방용" in available_products else available_products[:1],
                key="pred_products")
        with c2:
            train_years = st.multiselect("학습 연도 선택", options=years_all,
                default=default_train_years(years_all),
                key="train_years")

        st.caption("👆 학습 연도: Poly-3 모델(기온↔공급량 관계식)을 학습할 때 사용할 연도")
        _max_temp_year = max(years_all)
        default_temp_years = sorted([y for y in (_max_temp_year, _max_temp_year - 1, _max_temp_year - 2)
                                     if y in years_all])
        if not default_temp_years:
            default_temp_years = years_all[-3:] if len(years_all) >= 3 else years_all
        temp_avg_years = st.multiselect(
            "🌡️ 학습 기온 선택 (예상기온 산출 기준 연도 · 기본값: 최근 3년 평균)",
            options=years_all,
            default=default_temp_years,
            key="temp_avg_years_v2")
        st.caption("👆 미래(예측 기간)의 '예상기온'을 계산할 때 평균낼 연도. 학습 연도와 별개로 원하는 연도만 골라 "
                   "월별 평균기온을 낼 수 있습니다 (예: 최근 3년, 5년, 혹은 특정 연도들만).")

        st.markdown('<div class="sub">🌡️ 시나리오 Δ°C (예상기온 보정)</div>', unsafe_allow_html=True)
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            d_norm = st.number_input("Normal Δ°C", value=0.0, step=0.1, format="%.1f", key="d_norm")
        with sc2:
            d_best = st.number_input("Best Δ°C", value=-1.0, step=0.1, format="%.1f", key="d_best")
        with sc3:
            d_cons = st.number_input("Conservative Δ°C", value=1.0, step=0.1, format="%.1f", key="d_cons")

        st.markdown('<div class="sub">📅 예측 기간</div>', unsafe_allow_html=True)
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            pred_start_y = st.selectbox("시작 연도", list(range(2020, 2036)), index=6, key="pred_sy")
        with pc2:
            pred_start_m = st.selectbox("시작 월", list(range(1, 13)), index=0, key="pred_sm")
        with pc3:
            pred_end_y = st.selectbox("종료 연도", list(range(2020, 2036)), index=6, key="pred_ey")
        with pc4:
            pred_end_m = st.selectbox("종료 월", list(range(1, 13)), index=11, key="pred_em")

        if st.button("🧮 공급량 예측 실행", type="primary", key="btn_supply_pred"):
            if not pred_products:
                st.warning("예측할 상품을 선택해주세요."); st.stop()
            if not train_years:
                st.warning("학습 연도를 선택해주세요."); st.stop()
            if not temp_avg_years:
                st.warning("학습 기온(예상기온 산출 기준) 연도를 선택해주세요."); st.stop()
            train_data = merged[merged["연"].isin(train_years)]
            if len(train_data) < 12:
                st.error("학습 데이터가 12건 미만입니다. 학습 연도를 추가해주세요."); st.stop()
            temp_basis_data = merged[merged["연"].isin(temp_avg_years)]
            if temp_basis_data.empty:
                st.error("학습 기온 연도에 해당하는 데이터가 없습니다. 다른 연도를 선택해주세요."); st.stop()
            x_train = train_data["월평균기온"].values.astype(float)
            f_start = pd.Timestamp(year=pred_start_y, month=pred_start_m, day=1)
            f_end   = pd.Timestamp(year=pred_end_y,   month=pred_end_m,   day=1)
            if f_end < f_start:
                st.error("예측 종료가 시작보다 앞입니다."); st.stop()
            fut_months = pd.date_range(start=f_start, end=f_end, freq="MS")
            fut_df = pd.DataFrame({"연": fut_months.year, "월": fut_months.month})
            monthly_avg = temp_basis_data.groupby("월")["월평균기온"].mean()
            if forecast_temp_df is not None:
                fut_df = fut_df.merge(forecast_temp_df[["연", "월", "예상기온"]],
                    on=["연", "월"], how="left")
                miss = fut_df["예상기온"].isna()
                if miss.any():
                    fut_df.loc[miss, "예상기온"] = fut_df.loc[miss, "월"].map(monthly_avg)
            else:
                fut_df["예상기온"] = fut_df["월"].map(monthly_avg)
            if fut_df["예상기온"].isna().any():
                st.warning("일부 월은 '학습 기온 선택' 연도만으로는 예상기온을 정하지 못해, "
                          "전체 연도 평균으로 대신 채웠습니다.")
                overall_avg = merged.groupby("월")["월평균기온"].mean()
                miss = fut_df["예상기온"].isna()
                fut_df.loc[miss, "예상기온"] = fut_df.loc[miss, "월"].map(overall_avg)
            if fut_df["예상기온"].isna().any():
                st.warning("일부 월은 참고할 기온 데이터가 전혀 없어, 전체 평균기온 1개 값으로 대체했습니다.")
                fallback_single = merged["월평균기온"].mean()
                fut_df["예상기온"] = fut_df["예상기온"].fillna(fallback_single)
            st.caption(f"🌡️ 예상기온 산출 기준: {', '.join(str(y) for y in sorted(temp_avg_years))}년 월별 평균")
            scenarios = {"Normal": d_norm, "Best": d_best, "Conservative": d_cons}
            for prod in pred_products:
                y_train = train_data[prod].values.astype(float)
                st.markdown(f'<div class="sub">📦 {prod}</div>', unsafe_allow_html=True)
                _, r2_train, model, poly = fit_poly3(x_train, y_train, x_train)
                st.caption(f"Poly-3 Train R² = {r2_train:.4f} | {poly_eq_text(model)}")
                scenario_tables = {}
                for sname, delta in scenarios.items():
                    x_fut = (fut_df["예상기온"] + delta).values.astype(float)
                    y_pred, _, _, _ = fit_poly3(x_train, y_train, x_fut)
                    y_pred = np.clip(np.rint(y_pred).astype(np.int64), 0, None)
                    tbl = fut_df[["연", "월"]].copy()
                    tbl["예상기온"] = fut_df["예상기온"] + delta
                    tbl[prod] = y_pred
                    scenario_tables[sname] = tbl

                naive_label = f"단순{len(temp_avg_years)}년평균"
                naive_monthly = temp_basis_data.groupby("월")[prod].mean()
                naive_vals_by_month = {m: naive_monthly.get(m, np.nan) for m in range(1, 13)}

                fig = go.Figure()
                for y in sorted(years_all)[-3:]:
                    act = merged[merged["연"] == y][["월", prod, "월평균기온"]].sort_values("월")
                    if act.empty: continue
                    fig.add_trace(go.Scatter(
                        x=[f"{int(m)}월" for m in act["월"]], y=act[prod],
                        customdata=np.round(act["월평균기온"].values, 2),
                        mode="lines+markers", name=f"{y} 실적",
                        hovertemplate="%{x} %{y:,.0f} MJ<br>기온 %{customdata:.1f}℃<extra></extra>"))
                for y in sorted(fut_df["연"].unique()):
                    tbl = scenario_tables["Normal"]
                    row = tbl[tbl["연"] == y].sort_values("월")
                    fig.add_trace(go.Scatter(
                        x=[f"{int(m)}월" for m in row["월"]], y=row[prod],
                        customdata=np.round(row["예상기온"].values, 2),
                        mode="lines", name=f"예측(Normal) {y}", line=dict(dash="dash"),
                        hovertemplate="%{x} %{y:,.0f} MJ<br>기온 %{customdata:.1f}℃<extra></extra>"))
                fig.add_trace(go.Scatter(
                    x=[f"{m}월" for m in range(1, 13)],
                    y=[naive_vals_by_month[m] for m in range(1, 13)],
                    mode="lines+markers",
                    name=f"{naive_label}({min(temp_avg_years)}~{max(temp_avg_years)})",
                    line=dict(dash="dot", color="#7c3aed", width=2.5),
                    marker=dict(symbol="diamond", size=7),
                    hovertemplate="%{x} %{y:,.0f} MJ<extra></extra>"))
                fig.update_layout(**CHART_LAYOUT)
                fig.update_layout(
                    title=f"{prod} — Poly-3 예측 (Train R²={r2_train:.4f})",
                    xaxis_title="월", yaxis_title="공급량 (MJ)", yaxis_rangemode="tozero",
                    margin=dict(t=60, b=80), dragmode="pan",
                    legend=dict(orientation="h", yanchor="top", y=-0.13,
                                xanchor="center", x=0.5, font=dict(size=10)))
                st.plotly_chart(fig, use_container_width=True,
                                config=dict(scrollZoom=True, displaylogo=False))
                st.caption(f"🟣 점선(다이아몬드)이 '{naive_label}' — 기온 회귀식 없이 최근 "
                          f"{len(temp_avg_years)}개년({', '.join(str(y) for y in sorted(temp_avg_years))}) "
                          "실적을 월별로 그대로 평균낸 참고선입니다.")
                st.markdown(f'<div class="sub">📋 {prod} — 시나리오별 월별 예측</div>',
                            unsafe_allow_html=True)
                compare_tbl = fut_df[["연", "월"]].copy()
                for sname in scenarios:
                    compare_tbl[sname] = scenario_tables[sname][prod].values
                compare_tbl[naive_label] = compare_tbl["월"].map(naive_vals_by_month)
                sum_row = {"연": "합계", "월": ""}
                for sname in scenarios:
                    sum_row[sname] = compare_tbl[sname].sum()
                sum_row[naive_label] = compare_tbl[naive_label].sum()
                compare_full = pd.concat([compare_tbl, pd.DataFrame([sum_row])], ignore_index=True)
                render_centered_table(compare_full, int_cols=list(scenarios.keys()) + [naive_label])
                with st.expander(f"🔎 {prod} — 기온↔공급량 산점도 (학습 데이터)"):
                    fig_sc = _make_scatter_chart(x_train, y_train,
                        f"{prod} — 기온 vs 공급량", "기온 (℃)", "공급량 (MJ)", r2_train)
                    st.plotly_chart(fig_sc, use_container_width=True,
                                    config=dict(scrollZoom=True, displaylogo=False))
            buf = BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                for sname in scenarios:
                    all_prods = fut_df[["연", "월"]].copy()
                    for prod in pred_products:
                        all_prods[prod] = scenario_tables[sname][prod].values if sname in scenario_tables else 0
                    all_prods.to_excel(writer, sheet_name=sname, index=False)
            st.download_button("⬇️ 예측 결과 엑셀 다운로드", data=buf.getvalue(),
                file_name="공급량_예측_결과.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # ═══ 총 공급량 예측 ═══
    elif selected_menu == menu_options[7]:
        render_total_supply_tab(supply_df, temp_daily, years_all, forecast_temp_df)

    # ═══ TAB 4: 판매량 예측 (냉방용) ═══
    elif selected_menu == menu_options[4]:
        render_cooling_analysis()

    # ═══ TAB 5: 판매량 vs 공급량 ═══
    elif selected_menu == menu_options[5]:
        if sales_df is not None and not sales_df.empty:
            render_sales_vs_supply(supply_df, sales_df)
        else:
            st.error("판매량 데이터(Sheet3)를 불러오지 못해 이 탭을 사용할 수 없습니다.")

    # ═══ TAB 6: 개별난방용 Simulation ═══
    elif selected_menu == menu_options[2]:
        render_simulation_tab(merged, temp_monthly, supply_df, available_products, years_all)

    # ═══ TAB 7: 냉방용 Simulation ═══
    elif selected_menu == menu_options[6]:
        render_cooling_simulation_tab(merged, meter_temp_monthly, temp_monthly, supply_df, available_products, years_all)


def _parse_uploaded_temp(uploaded_file):
    try:
        name = getattr(uploaded_file, "name", "")
        if name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        df.columns = [str(c).strip() for c in df.columns]
        if "연" not in df.columns and "월" not in df.columns:
            date_col = None
            for c in df.columns:
                if c in ["날짜", "일자", "date", "Date"]:
                    date_col = c; break
            if date_col is None:
                date_col = df.columns[0]
            df["날짜"] = pd.to_datetime(df[date_col], errors="coerce")
            df["연"] = df["날짜"].dt.year
            df["월"] = df["날짜"].dt.month
        temp_col = None
        for c in df.columns:
            if "예상" in c or "평균기온" in c or "기온" in c or "temp" in c.lower():
                temp_col = c; break
        if temp_col is None:
            for c in df.columns:
                if c not in ["연", "월", "날짜", "일자"] and pd.api.types.is_numeric_dtype(df[c]):
                    temp_col = c; break
        if temp_col is None:
            st.sidebar.error("예상기온 파일에서 기온 열을 찾지 못했습니다.")
            return None
        result = pd.DataFrame({
            "연": df["연"].astype(int), "월": df["월"].astype(int),
            "예상기온": pd.to_numeric(df[temp_col], errors="coerce"),
        }).dropna()
        return result
    except Exception as e:
        st.sidebar.error(f"예상기온 파일 파싱 실패: {e}")
        return None


if __name__ == "__main__":
    main()
