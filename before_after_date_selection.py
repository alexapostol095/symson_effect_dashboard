from datetime import date
from io import BytesIO

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =========================
# Page & Styling
# =========================
st.set_page_config(layout="wide", page_title="Price Sensitivity Dashboard")

st.markdown("""
<style>
.attn {
  background:#F9F6F0;
  border:2px solid #3C37FF;
  border-radius:12px;
  padding:16px 18px;
  font-size:18px;
  color:#12123B;
  box-shadow:0 4px 6px rgba(0,0,0,0.08);
  margin: 8px 0 14px 0;
}
.attn b { color:#12123B; }
</style>
""", unsafe_allow_html=True)


def attention_banner(text: str):
    st.markdown(f"<div class='attn'><b>Next step:</b> {text}</div>", unsafe_allow_html=True)


st.markdown(
    """
    <style>
    body, .stApp { background-color: #E8F0FF; }
    .stSidebar { background-color: #3C37FF !important; }
    .stSidebar div { color: white !important; }
    .stMarkdown, .stText, .stSubheader, .stMetric, .stTitle, .stHeader, .stTable {
        color: #12123B !important;
    }
    label, .stSelectbox label, .stMultiSelect label, .streamlit-expanderHeader, details > summary {
        color: #12123B !important; font-size: 16px;
    }
    .stButton>button { background-color: #3C37FF !important; color: white !important; border-radius: 8px; border: none; }
    .stMetric { color: #E8F0FF !important; }
    .metric-box {
        width: 250px; height: 250px; padding: 15px; border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        display: flex; flex-direction: column; justify-content: space-between;
        background-color: #F9F6F0; margin-bottom: 10px;
    }
    .main-title, .column-title { color: #12123B !important; }
    div[data-testid="stSlider"] span {
        color: #12123B !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("""
<style>
.stSidebar .stButton > button {
  width: 100% !important;
  height: 48px !important;
  background: linear-gradient(180deg, #3C37FF 0%, #2E29F8 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 700 !important;
  font-size: 16px !important;
  letter-spacing: .2px !important;
  margin: 10px 0 6px 0 !important;
  box-shadow: 0 6px 14px rgba(60,55,255,.35) !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: transform .03s ease-out, box-shadow .2s ease !important;
}
.stSidebar .stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 10px 18px rgba(60,55,255,.45) !important;
}
.stSidebar .stButton > button:active {
  transform: translateY(0);
  box-shadow: 0 4px 10px rgba(60,55,255,.35) !important;
}
.stSidebar .stButton > button:disabled {
  opacity: .55 !important;
  cursor: not-allowed !important;
}
</style>
""", unsafe_allow_html=True)


# =========================
# Helpers
# =========================
@st.cache_data
def _load_csv(file):
    return pd.read_csv(file)

def _mode_or_first(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return np.nan
    m = s.mode(dropna=True)
    return m.iloc[0] if not m.empty else s.iloc[0]

def _ensure_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce") if not pd.api.types.is_datetime64_any_dtype(s) else s

def style_pct_change(pct_change):
    color = "green" if pct_change >= 0 else "red"
    return f'<span style="color: {color};">{pct_change}%</span>'

def build_before_after_per_product(
    orderlines: pd.DataFrame,
    *,
    product_col: str,
    date_col: str,
    price_col: str,
    qty_col: str,
    margin_col: str,
    period1: tuple[pd.Timestamp, pd.Timestamp],
    period2: tuple[pd.Timestamp, pd.Timestamp],
    intersect_only: bool = False,
) -> pd.DataFrame:
    df = orderlines.copy()
    df[product_col] = df[product_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    qty   = pd.to_numeric(df[qty_col], errors="coerce").fillna(0)
    price = pd.to_numeric(df[price_col], errors="coerce").fillna(0)
    mpu   = pd.to_numeric(df[margin_col], errors="coerce").fillna(0)
    cost  = pd.to_numeric(df[cost_col], errors="coerce").fillna(0)

    df["_Quantity"] = qty
    df["_Revenue"]  = price * qty
    df["_Margin"]   = mpu * qty
    df["_Cost"]     = cost * qty

    p1s, p1e = pd.Timestamp(period1[0]), pd.Timestamp(period1[1])
    p2s, p2e = pd.Timestamp(period2[0]), pd.Timestamp(period2[1])
    mask_p1 = (df[date_col] >= p1s) & (df[date_col] <= p1e)
    mask_p2 = (df[date_col] >= p2s) & (df[date_col] <= p2e)

    products_p1 = pd.unique(df.loc[mask_p1, product_col].astype(str))
    products_p2 = pd.unique(df.loc[mask_p2, product_col].astype(str))
    if intersect_only:
        products = pd.Index(products_p1).intersection(products_p2).unique().to_numpy()
    else:
        products = pd.unique(df.loc[mask_p1 | mask_p2, product_col].astype(str))

    out = pd.DataFrame({"ProductId": products})

    def _agg(mask, prefix: str) -> pd.DataFrame:
        g = (
            df.loc[mask]
              .groupby(product_col, as_index=False)
              .agg(**{
                  f"{prefix}_Revenue":  ("_Revenue",  "sum"),
                  f"{prefix}_Margin":   ("_Margin",   "sum"),
                  f"{prefix}_Quantity": ("_Quantity", "sum"),
                  f"{prefix}_Cost":     ("_Cost",     "sum"),
              })
        )
        g.rename(columns={product_col: "ProductId"}, inplace=True)
        g["ProductId"] = g["ProductId"].astype(str)
        return g

    out = (
        out
        .merge(_agg(mask_p1, "Period_1"), on="ProductId", how="left")
        .merge(_agg(mask_p2, "Period_2"), on="ProductId", how="left")
        .fillna(0)
    )

    out = out.rename(columns={
        "Period_1_Revenue":  "Revenue Before",
        "Period_1_Margin":   "Margin Before",
        "Period_1_Quantity": "Quantity Before",
        "Period_2_Revenue":  "Revenue After",
        "Period_2_Margin":   "Margin After",
        "Period_2_Quantity": "Quantity After",
        "Period_1_Cost":     "Cost Before",
        "Period_2_Cost":     "Cost After",
    })

    cols = [
        "ProductId",
        "Revenue Before", "Revenue After",
        "Margin Before",  "Margin After",
        "Cost Before",    "Cost After",
        "Quantity Before","Quantity After",
    ]
    out = out[cols]

    if intersect_only:
        left_nonzero  = out[["Revenue Before","Margin Before","Quantity Before"]].sum(axis=1) != 0
        right_nonzero = out[["Revenue After","Margin After","Quantity After"]].sum(axis=1)  != 0
        out = out.loc[left_nonzero & right_nonzero].reset_index(drop=True)

    return out


def make_agg_df(product_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    after_col  = f"{metric} After"
    before_col = f"{metric} Before"
    return pd.DataFrame([{"After": product_df[after_col].sum(), "Before": product_df[before_col].sum()}])

def compute_percentage_change(df, column_after, column_before):
    before = df[column_before].sum()
    after  = df[column_after].sum()
    return round(((after - before) / before) * 100, 2) if before != 0 else 0.0


# =========================
# Effect Analysis Helpers
# =========================
def build_effect_analysis(orderlines, *, product_col, date_col, price_col, qty_col, margin_col,
                           period1, period2, all_products: bool = False):
    df = orderlines.copy()
    df[product_col] = df[product_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    qty   = pd.to_numeric(df[qty_col],    errors="coerce").fillna(0)
    price = pd.to_numeric(df[price_col],  errors="coerce").fillna(0)
    mpu   = pd.to_numeric(df[margin_col], errors="coerce").fillna(0)

    df["_Revenue"]  = price * qty
    df["_Quantity"] = qty
    df["_Margin"]   = mpu * qty

    p1s, p1e = pd.Timestamp(period1[0]), pd.Timestamp(period1[1])
    p2s, p2e = pd.Timestamp(period2[0]), pd.Timestamp(period2[1])
    mask_p1 = (df[date_col] >= p1s) & (df[date_col] <= p1e)
    mask_p2 = (df[date_col] >= p2s) & (df[date_col] <= p2e)

    def _agg(mask, suffix):
        g = (df.loc[mask]
               .groupby(product_col, as_index=False)
               .agg(**{
                   f"Revenue_{suffix}":  ("_Revenue",  "sum"),
                   f"Quantity_{suffix}": ("_Quantity", "sum"),
                   f"Margin_{suffix}":   ("_Margin",   "sum"),
               }))
        g.rename(columns={product_col: "ProductId"}, inplace=True)
        return g

    df1 = _agg(mask_p1, "P1")
    df2 = _agg(mask_p2, "P2")

    if all_products:
        comp = df1.merge(df2, on="ProductId", how="outer").fillna(0).copy()
        comp = comp[(comp["Quantity_P1"] > 0) | (comp["Quantity_P2"] > 0)].copy()
    else:
        comp = (df1.merge(df2, on="ProductId", how="inner")
                   .query("Quantity_P1 > 0 and Quantity_P2 > 0")
                   .copy())

    comp["In_P1_Only"] = (comp["Quantity_P1"] > 0) & (comp["Quantity_P2"] == 0)
    comp["In_P2_Only"] = (comp["Quantity_P2"] > 0) & (comp["Quantity_P1"] == 0)

    comp["Price_P1"]  = np.where(comp["Quantity_P1"] > 0, comp["Revenue_P1"] / comp["Quantity_P1"], 0)
    comp["Price_P2"]  = np.where(comp["Quantity_P2"] > 0, comp["Revenue_P2"] / comp["Quantity_P2"], 0)
    comp["MarPU_P1"]  = np.where(comp["Quantity_P1"] > 0, comp["Margin_P1"]  / comp["Quantity_P1"], 0)
    comp["MarPU_P2"]  = np.where(comp["Quantity_P2"] > 0, comp["Margin_P2"]  / comp["Quantity_P2"], 0)

    total_qty_p1 = comp["Quantity_P1"].sum()
    total_qty_p2 = comp["Quantity_P2"].sum()
    comp["Qty_mix"] = comp["Quantity_P2"] * (total_qty_p1 / total_qty_p2) if total_qty_p2 > 0 else comp["Quantity_P2"]

    comp["Rev_base"]   = comp["Price_P1"] * comp["Quantity_P1"]
    comp["Rev_mix"]    = comp["Price_P1"] * comp["Qty_mix"]
    comp["Rev_vol"]    = comp["Price_P1"] * comp["Quantity_P2"]
    comp["Rev_actual"] = comp["Price_P2"] * comp["Quantity_P2"]

    comp["Mar_base"]   = comp["MarPU_P1"] * comp["Quantity_P1"]
    comp["Mar_mix"]    = comp["MarPU_P1"] * comp["Qty_mix"]
    comp["Mar_vol"]    = comp["MarPU_P1"] * comp["Quantity_P2"]
    comp["Mar_actual"] = comp["MarPU_P2"] * comp["Quantity_P2"]

    comp["Vol_Rev"]   = comp["Rev_mix"]    - comp["Rev_base"]
    comp["Mix_Rev"]   = comp["Rev_vol"]    - comp["Rev_mix"]
    comp["Price_Rev"] = comp["Rev_actual"] - comp["Rev_vol"]

    comp["Vol_Mar"]   = comp["Mar_mix"]    - comp["Mar_base"]
    comp["Mix_Mar"]   = comp["Mar_vol"]    - comp["Mar_mix"]
    comp["Price_Mar"] = comp["Mar_actual"] - comp["Mar_vol"]

    comp["CostPU_P1"] = comp["Price_P1"] - comp["MarPU_P1"]
    comp["CostPU_P2"] = comp["Price_P2"] - comp["MarPU_P2"]

    comp["Cost_base"]   = comp["CostPU_P1"] * comp["Quantity_P1"]
    comp["Cost_mix"]    = comp["CostPU_P1"] * comp["Qty_mix"]
    comp["Cost_vol"]    = comp["CostPU_P1"] * comp["Quantity_P2"]
    comp["Cost_actual"] = comp["CostPU_P2"] * comp["Quantity_P2"]
    comp["Cost_Effect"] = comp["Cost_actual"] - comp["Cost_vol"]

    overall = pd.Series({
        "Rev_P1":      comp["Rev_base"].sum(),
        "Rev_P2":      comp["Rev_actual"].sum(),
        "Vol_Rev":     comp["Vol_Rev"].sum(),
        "Mix_Rev":     comp["Mix_Rev"].sum(),
        "Price_Rev":   comp["Price_Rev"].sum(),
        "Mar_P1":      comp["Mar_base"].sum(),
        "Mar_P2":      comp["Mar_actual"].sum(),
        "Vol_Mar":     comp["Vol_Mar"].sum(),
        "Mix_Mar":     comp["Mix_Mar"].sum(),
        "Price_Mar":   comp["Price_Mar"].sum(),
        "Cost_P1":     comp["Cost_base"].sum(),
        "Cost_P2":     comp["Cost_actual"].sum(),
        "Cost_Effect": comp["Cost_Effect"].sum(),
        "N_products":  len(comp),
        "N_p1_only":   comp["In_P1_Only"].sum(),
        "N_p2_only":   comp["In_P2_Only"].sum(),
    })

    return comp, overall


def make_waterfall_plotly(start, end, vol, mix, price, metric_name, p1_label, p2_label):
    labels  = [f"{metric_name} {p1_label}", "Volume Effect", "Mix Effect", "Price Effect", f"{metric_name} {p2_label}"]
    values  = [start, vol, mix, price, end]
    measure = ["absolute", "relative", "relative", "relative", "total"]
    pct_total = ((end - start) / start * 100) if start != 0 else 0

    text = [
        f"€{start:,.0f}",
        f"€{vol:+,.0f}<br>({vol/start*100:+.1f}%)" if start != 0 else f"€{vol:+,.0f}",
        f"€{mix:+,.0f}<br>({mix/start*100:+.1f}%)" if start != 0 else f"€{mix:+,.0f}",
        f"€{price:+,.0f}<br>({price/start*100:+.1f}%)" if start != 0 else f"€{price:+,.0f}",
        f"€{end:,.0f}<br>({pct_total:+.1f}%)",
    ]

    fig = go.Figure(go.Waterfall(
        name=metric_name, orientation="v", measure=measure, x=labels, y=values,
        text=text, textposition="auto",
        connector={"line": {"color": "#3C37FF", "width": 1.5, "dash": "dot"}},
        increasing={"marker": {"color": "#3C37FF"}},
        decreasing={"marker": {"color": "#FF6F61"}},
        totals={"marker": {"color": "#0B0B45"}},
        textfont={"size": 13, "color": "#12123B", "family": "Arial Black, Arial, sans-serif"},
    ))
    fig.update_layout(
        title=dict(text=f"{metric_name} Bridge: {p1_label} -> {p2_label}",
                   font=dict(size=17, color="#12123B", family="Arial Black, Arial, sans-serif")),
        plot_bgcolor="#F9F6F0", paper_bgcolor="#F9F6F0",
        font=dict(color="#12123B", size=13, family="Arial, sans-serif"),
        yaxis=dict(tickformat=",.0f", tickprefix="€", gridcolor="#C8C8C8",
                   tickfont=dict(size=12, color="#12123B")),
        xaxis=dict(tickfont=dict(size=12, color="#12123B"), tickangle=-20),
        showlegend=False, height=700, margin=dict(t=140, b=80, l=90, r=40),
    )
    return fig


def make_contribution_bar(comp_df, metric_name, p1_label, p2_label, group_col=None, top_n=15):
    vol_col   = "Vol_Rev"   if metric_name == "Revenue" else "Vol_Mar"
    mix_col   = "Mix_Rev"   if metric_name == "Revenue" else "Mix_Mar"
    price_col = "Price_Rev" if metric_name == "Revenue" else "Price_Mar"
    total_col = "Total_Change"

    df = comp_df.copy()
    df[total_col] = df[vol_col] + df[mix_col] + df[price_col]

    if group_col and group_col in df.columns:
        df = df.groupby(group_col, as_index=False).agg(
            {vol_col: "sum", mix_col: "sum", price_col: "sum", total_col: "sum"})
        x_col = group_col
    else:
        x_col = "ProductId"

    df["_abs"] = df[total_col].abs()
    df = df.nlargest(top_n, "_abs").sort_values(total_col, ascending=True)

    fig = go.Figure()
    colors = {"Volume": "#3C37FF", "Mix": "#7B78FF", "Price": "#0B0B45"}
    for effect, col in [("Volume", vol_col), ("Mix", mix_col), ("Price", price_col)]:
        fig.add_trace(go.Bar(
            name=effect, x=df[x_col].astype(str), y=df[col],
            marker_color=colors[effect],
            text=[f"€{v:+,.0f}" for v in df[col]],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white", size=11, family="Arial, sans-serif"),
        ))

    fig.update_layout(
        barmode="relative",
        title=dict(text=f"{metric_name} Change Decomposition by {'Group' if group_col else 'Product'} (Top {top_n} by absolute change)",
                   font=dict(size=15, color="#12123B", family="Arial Black, Arial, sans-serif")),
        plot_bgcolor="#F9F6F0", paper_bgcolor="#F9F6F0",
        font=dict(color="#12123B", size=13, family="Arial, sans-serif"),
        yaxis=dict(tickformat=",.0f", tickprefix="€", gridcolor="#C8C8C8",
                   tickfont=dict(size=12, color="#12123B")),
        xaxis=dict(tickangle=-40, tickfont=dict(size=11, color="#12123B")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=13, color="#12123B")),
        height=500, margin=dict(t=90, b=130, l=90, r=40),
    )
    return fig


# =========================
# Sidebar: Upload & Map & Build
# =========================
st.sidebar.title("Upload & Build")

uploaded_raw = st.sidebar.file_uploader("Upload orderlines CSV", type="csv")
if not uploaded_raw:
    st.sidebar.info("Upload your raw orderlines CSV to continue.")
    st.stop()

raw_df = _load_csv(uploaded_raw)
cols   = raw_df.columns.tolist()

# Optional Symson CSV
uploaded_symson = st.sidebar.file_uploader("Upload Symson product CSV (optional)", type="csv")
symson_df = _load_csv(uploaded_symson) if uploaded_symson else None

st.sidebar.markdown("### Map columns")

def _guess(*names):
    for n in names:
        if n in cols:
            return cols.index(n) + 1
    return 0

product_col = st.sidebar.selectbox("ProductId column",    options=[""] + cols, index=_guess("ProductId","SKU","ItemId"))
date_col    = st.sidebar.selectbox("InvoiceDate column",  options=[""] + cols, index=_guess("InvoiceDate","Date","OrderDate","CreatedDate"))
price_col   = st.sidebar.selectbox("Price column",        options=[""] + cols, index=_guess("PricePerUnit","Price"))
qty_col     = st.sidebar.selectbox("Quantity column",     options=[""] + cols, index=_guess("Quantity","Qty","OrderQty"))
margin_col  = st.sidebar.selectbox("Margin column",       options=[""] + cols, index=_guess("MarginPerUnit","Margin","Profit","GrossProfit"))
cost_col    = st.sidebar.selectbox("Cost column",         options=[""] + cols, index=_guess("TotalCostPerUnit","CostPerUnit","Cost"))

# Symson column mapping (only shown if file uploaded)
symson_product_col  = None
symson_price_col    = None
if symson_df is not None:
    scols = symson_df.columns.tolist()
    def _sguess(*names):
        for n in names:
            if n in scols:
                return scols.index(n) + 1
        return 0
    st.sidebar.markdown("### Map Symson columns")
    symson_product_col = st.sidebar.selectbox("Symson ProductId column", options=[""] + scols,
                                               index=_sguess("ProductId","SKU","ItemId"))
    symson_price_col   = st.sidebar.selectbox("Symson price column",     options=[""] + scols,
                                               index=_sguess("SymsonPrice","AdjustedPrice","Price"))

missing = [n for n, v in {
    "ProductId": product_col, "InvoiceDate": date_col, "Price": price_col,
    "Quantity": qty_col, "Margin": margin_col, "Cost": cost_col,
}.items() if not v]
if missing:
    st.sidebar.error("Please map required columns: " + ", ".join(missing))

st.sidebar.markdown("### Select date ranges")
c1, c2 = st.sidebar.columns(2)
with c1:
    p1_start = st.sidebar.date_input("Period 1 start", value=date(2025,1,1))
    p1_end   = st.sidebar.date_input("Period 1 end",   value=date(2025,3,31))
with c2:
    p2_start = st.sidebar.date_input("Period 2 start", value=date(2025,4,1))
    p2_end   = st.sidebar.date_input("Period 2 end",   value=date(2025,6,30))

p1_label = f"{p1_start.strftime('%d %b %Y')} - {p1_end.strftime('%d %b %Y')}"
p2_label = f"{p2_start.strftime('%d %b %Y')} - {p2_end.strftime('%d %b %Y')}"

dt_series  = _ensure_datetime(raw_df[date_col].copy())
mask_p1    = (dt_series >= pd.Timestamp(p1_start)) & (dt_series <= pd.Timestamp(p1_end))
mask_p2    = (dt_series >= pd.Timestamp(p2_start)) & (dt_series <= pd.Timestamp(p2_end))
mask_union = mask_p1 | mask_p2

df_for_attrs = raw_df.loc[mask_union].copy()
df_for_attrs[product_col] = df_for_attrs[product_col].astype(str)

measure_cols       = {product_col, date_col, price_col, qty_col, margin_col}
candidate_attr_cols = [c for c in df_for_attrs.columns if c not in measure_cols]

with st.sidebar.expander("Extra product-level attributes (optional)", expanded=False):
    st.markdown(
        "Select columns to include in the per-product table. "
        "These must be attributes you can group at product level "
        "(i.e., each ProductId has one consistent value). "
        "If a column varies per ProductId, we'll use the most frequent value (mode)."
    )
    extra_attr_cols = st.multiselect(
        "Choose attributes to add",
        options=sorted(candidate_attr_cols),
        help="Examples: Brand, MainGroup, SubGroup, AttributeA, etc."
    )

    if extra_attr_cols:
        gp = df_for_attrs.groupby(product_col, dropna=False)
        stability_lines = []
        for c in extra_attr_cols:
            nun      = gp[c].nunique(dropna=True)
            unstable = (nun > 1).sum()
            total    = nun.shape[0]
            stable_pct = (1 - unstable / total) * 100 if total else 100.0
            stability_lines.append(f"- {c}: {stable_pct:.1f}% products stable ({unstable} with multiple values)")
        st.caption("Stability check across selected periods:")
        for line in stability_lines:
            st.write(line)
        st.caption("We'll fill per product using its mode (most frequent non-null value) if needed.")

    st.session_state["extra_attr_cols"] = extra_attr_cols

st.sidebar.markdown("### Options")
intersect_only = st.sidebar.checkbox(
    "Select only products present in both periods",
    value=False,
    help="Keeps only products purchased at least once in both Period 1 and Period 2."
)

build_clicked = st.sidebar.button(
    "Build per-product table", type="primary", use_container_width=True,
    help="Create the per-product Before/After table"
)
if build_clicked:
    extra_cols = st.session_state.get("extra_attr_cols", [])

    product_df = build_before_after_per_product(
        orderlines=raw_df, product_col=product_col, date_col=date_col,
        price_col=price_col, qty_col=qty_col, margin_col=margin_col,
        period1=(pd.Timestamp(p1_start), pd.Timestamp(p1_end)),
        period2=(pd.Timestamp(p2_start), pd.Timestamp(p2_end)),
        intersect_only=intersect_only,
    )

    attrs_agg = None
    if extra_cols:
        attrs_df  = df_for_attrs[[product_col] + extra_cols].copy()
        agg_map   = {c: _mode_or_first for c in extra_cols}
        attrs_agg = (
            attrs_df.groupby(product_col, as_index=False).agg(agg_map)
            .rename(columns={product_col: "ProductId"})
        )
        attrs_agg["ProductId"] = attrs_agg["ProductId"].astype(str)
        product_df = product_df.merge(attrs_agg, on="ProductId", how="left")

    st.session_state["product_df"] = product_df

    for all_p in [False, True]:
        comp_df, overall = build_effect_analysis(
            raw_df, product_col=product_col, date_col=date_col,
            price_col=price_col, qty_col=qty_col, margin_col=margin_col,
            period1=(pd.Timestamp(p1_start), pd.Timestamp(p1_end)),
            period2=(pd.Timestamp(p2_start), pd.Timestamp(p2_end)),
            all_products=all_p,
        )
        if attrs_agg is not None:
            comp_df = comp_df.merge(attrs_agg, on="ProductId", how="left")
        key = "effect_all" if all_p else "effect_intersect"
        st.session_state[f"{key}_comp_df"] = comp_df
        st.session_state[f"{key}_overall"]  = overall


product_df = st.session_state.get("product_df")
if product_df is None:
    attention_banner("Build the per product table from the sidebar to continue.")
    st.stop()

# =========================
# Global Filter
# =========================
st.sidebar.title("Global Filter")
st.sidebar.caption(
    "These filters apply to the whole dashboard below. "
    "Choose product-level attributes (one consistent value per ProductId)."
)

if st.session_state.pop("_gf_reset_trigger", False):
    st.rerun()

def _reset_global_filters():
    for k in list(st.session_state.keys()):
        if k.startswith("gf_"):
            st.session_state.pop(k, None)
    st.session_state.pop("global_filter_cols", None)
    st.session_state.pop("global_search_q", None)
    st.session_state["_gf_reset_trigger"] = True

st.sidebar.button("Reset global filters", use_container_width=True, on_click=_reset_global_filters)

metric_cols    = {f"{m} {p}" for m in ["Revenue", "Margin", "Quantity"] for p in ["Before", "After"]}
excluded       = metric_cols.union({"ProductId"})
filterable_cols = [c for c in product_df.columns if c not in excluded]

global_filter_cols = st.sidebar.multiselect(
    "Filter by columns", options=sorted(filterable_cols), key="global_filter_cols",
    help="Examples: Brand, MainGroup, SubGroup, AttributeA, Name, Sensitivity, etc."
)

active_filters = {}
for col in global_filter_cols:
    choices = sorted(product_df[col].dropna().astype(str).unique())
    picked  = st.sidebar.multiselect(f"{col}", options=choices, key=f"gf_{col}")
    if picked:
        active_filters[col] = picked

search_q = st.sidebar.text_input(
    "Search ProductId or Name (contains)",
    value=st.session_state.get("global_search_q", ""),
    key="global_search_q",
)

filtered_product_df = product_df.copy()
for col, vals in active_filters.items():
    filtered_product_df = filtered_product_df[filtered_product_df[col].astype(str).isin(vals)]

if search_q:
    mask = filtered_product_df["ProductId"].astype(str).str.contains(search_q, case=False, na=False)
    if "Name" in filtered_product_df.columns:
        mask |= filtered_product_df["Name"].astype(str).str.contains(search_q, case=False, na=False)
    filtered_product_df = filtered_product_df[mask]

st.sidebar.caption(f"Showing {len(filtered_product_df):,} of {len(product_df):,} products")
product_df = filtered_product_df

# =========================
# Navigation
# =========================
st.sidebar.title("Select a View")
pages = ["Home", "Per Product Performance", "Effect Analysis", "Cost Analysis", "Price Analysis", "Keep Profit"]
if symson_df is not None and symson_product_col and symson_price_col:
    pages.append("Symson Effect")
page = st.sidebar.radio("Go to", pages)

# =========================
# HOME
# =========================
if page == "Home":
    revenue_df  = make_agg_df(product_df, "Revenue")
    margin_df   = make_agg_df(product_df, "Margin")
    quantity_df = make_agg_df(product_df, "Quantity")

    revenue_pct  = compute_percentage_change(revenue_df,  'After', 'Before')
    margin_pct   = compute_percentage_change(margin_df,   'After', 'Before')
    quantity_pct = compute_percentage_change(quantity_df, 'After', 'Before')

    rev_before = revenue_df['Before'].sum()
    rev_after  = revenue_df['After'].sum()
    mar_before = margin_df['Before'].sum()
    mar_after  = margin_df['After'].sum()

    margin_pct_before = (mar_before / rev_before * 100) if rev_before != 0 else 0.0
    margin_pct_after  = (mar_after  / rev_after  * 100) if rev_after  != 0 else 0.0
    margin_pct_delta  = margin_pct_after - margin_pct_before

    st.markdown("<h1 class='main-title'>Before/After Dashboard</h1>", unsafe_allow_html=True)
    margin_pct_delta_color = "green" if margin_pct_delta >= 0 else "red"

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<h2 class='column-title'>Revenue</h2>", unsafe_allow_html=True)
        st.markdown(f"""
            <div style="background-color:#F9F6F0; padding:15px; border-radius:0px; margin-bottom:10px; box-shadow:0 4px 6px rgba(0,0,0,0.1);">
                <h5 style="margin:0; color:#414168;">This period</h5>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#12123B;">€{round(rev_after):,}</h3>
                    <p style="margin:0; color:#414168;">% Change: {style_pct_change(revenue_pct)}</p>
                </div>
                <p style="margin:0; color:#414168;">Last period: €{round(rev_before):,}</p>
            </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("<h2 class='column-title'>Margin</h2>", unsafe_allow_html=True)
        st.markdown(f"""
            <div style="background-color:#F9F6F0; padding:15px; border-radius:0px; margin-bottom:10px; box-shadow:0 4px 6px rgba(0,0,0,0.1);">
                <h5 style="margin:0; color:#414168;">This period</h5>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#12123B;">€{round(mar_after):,}</h3>
                    <p style="margin:0; color:#414168;">% Change: {style_pct_change(margin_pct)}</p>
                </div>
                <p style="margin:0; color:#414168;">Last period: €{round(mar_before):,}</p>
                <p style="margin:4px 0 0 0; color:#414168; font-size:12px;">
                    Margin %: <b style="color:#12123B;">{margin_pct_after:.1f}%</b> &nbsp;|&nbsp;
                    Last period: {margin_pct_before:.1f}% &nbsp;|&nbsp;
                    Change: <span style="color:{margin_pct_delta_color};">{margin_pct_delta:+.2f}pp</span>
                </p>
            </div>""", unsafe_allow_html=True)

    with col3:
        st.markdown("<h2 class='column-title'>Quantity</h2>", unsafe_allow_html=True)
        st.markdown(f"""
            <div style="background-color:#F9F6F0; padding:15px; border-radius:0px; margin-bottom:10px; box-shadow:0 4px 6px rgba(0,0,0,0.1);">
                <h5 style="margin:0; color:#414168;">This period</h5>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#12123B;">{round(quantity_df['After'].sum()):,}</h3>
                    <p style="margin:0; color:#414168;">% Change: {style_pct_change(quantity_pct)}</p>
                </div>
                <p style="margin:0; color:#414168;">Last period: {round(quantity_df['Before'].sum()):,}</p>
            </div>""", unsafe_allow_html=True)

    categories = ['Revenue Change', 'Margin Change', 'Quantity Change']
    values     = [revenue_pct, margin_pct, quantity_pct]
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#F9F6F0')
    ax.set_facecolor('#F9F6F0')
    bar_colors = ['#3C37FF' if v >= 0 else '#FF6F61' for v in values]
    bars = ax.bar(range(len(categories)), values, 0.5, color=bar_colors)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                f'{val:.2f}%', ha='center', va='center', fontsize=13, fontweight='bold', color='white')
    ax.set_xlabel('Category', color='#12123B', fontsize=13)
    ax.set_ylabel('Percentage Change (%)', color='#12123B', fontsize=13)
    ax.set_title('Percentage Changes in Revenue, Margin, and Quantity', color='#12123B', fontsize=15, fontweight='bold', pad=14)
    ax.set_xticks(list(range(len(categories))))
    ax.set_xticklabels(categories, color='#12123B', fontsize=12)
    ax.tick_params(axis='y', colors='#12123B', labelsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#C8C8C8'); ax.spines['bottom'].set_color('#C8C8C8')
    ax.yaxis.grid(True, color='#C8C8C8', linestyle='--', linewidth=0.7)
    ax.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("### Revenue, Margin and Quantity Trend")

    granularity = st.selectbox(
        "Granularity",
        ["Monthly", "Weekly", "Daily"],
        key="home_granularity",
    )

    freq_map = {"Monthly": "ME", "Weekly": "W", "Daily": "D"}
    freq     = freq_map[granularity]

    # Build trend from raw orderlines filtered to union of both periods
    dt_trend = _ensure_datetime(raw_df[date_col].copy())
    mask_trend = (
        (dt_trend >= pd.Timestamp(p1_start)) & (dt_trend <= pd.Timestamp(p1_end))
    ) | (
        (dt_trend >= pd.Timestamp(p2_start)) & (dt_trend <= pd.Timestamp(p2_end))
    )
    raw_trend = raw_df.loc[mask_trend].copy()
    raw_trend[product_col]  = raw_trend[product_col].astype(str)
    raw_trend["_date"]      = dt_trend[mask_trend].values
    raw_trend["_price_num"] = pd.to_numeric(raw_trend[price_col], errors="coerce")
    raw_trend["_qty_num"]   = pd.to_numeric(raw_trend[qty_col],   errors="coerce")
    raw_trend["_margin_num"]= pd.to_numeric(raw_trend[margin_col],errors="coerce")
    raw_trend["_revenue"]   = raw_trend["_price_num"]  * raw_trend["_qty_num"]
    raw_trend["_margin"]    = raw_trend["_margin_num"] * raw_trend["_qty_num"]

    # Apply global product filter to trend data
    valid_ids_trend = product_df["ProductId"].astype(str).unique()
    raw_trend = raw_trend[raw_trend[product_col].isin(valid_ids_trend)]

    raw_trend["_period"] = pd.to_datetime(raw_trend["_date"]).dt.to_period(
        "M" if granularity == "Monthly" else ("W" if granularity == "Weekly" else "D")
    ).dt.to_timestamp()

    trend_agg = (raw_trend.groupby("_period", as_index=False)
                 .agg(Revenue=("_revenue", "sum"),
                      Margin=("_margin", "sum"),
                      Quantity=("_qty_num", "sum")))
    trend_agg = trend_agg.sort_values("_period")
    trend_agg["_period_str"] = trend_agg["_period"].dt.strftime(
        "%b %Y" if granularity == "Monthly" else ("%d %b %Y"))

    trend_metric = st.selectbox(
        "Metric",
        ["Revenue", "Margin", "Quantity"],
        key="home_trend_metric",
    )

    y_prefix = "€" if trend_metric in ["Revenue", "Margin"] else ""

    fig_trend = px.bar(
        trend_agg,
        x="_period_str",
        y=trend_metric,
        title=f"{trend_metric} Trend ({granularity})",
        text=trend_metric,
    )
    fig_trend.update_traces(
        marker_color="#3C37FF",
        texttemplate=f"{y_prefix}%{{text:,.0f}}",
        textposition="outside",
        textfont=dict(color="#12123B", size=10),
    )

    # Shade the two periods
    p1_start_ts = pd.Timestamp(p1_start)
    p1_end_ts   = pd.Timestamp(p1_end)
    p2_start_ts = pd.Timestamp(p2_start)
    p2_end_ts   = pd.Timestamp(p2_end)

    fig_trend.add_vrect(
        x0=trend_agg.loc[trend_agg["_period"] >= p1_start_ts, "_period_str"].iloc[0]
           if not trend_agg.loc[trend_agg["_period"] >= p1_start_ts].empty else trend_agg["_period_str"].iloc[0],
        x1=trend_agg.loc[trend_agg["_period"] <= p1_end_ts, "_period_str"].iloc[-1]
           if not trend_agg.loc[trend_agg["_period"] <= p1_end_ts].empty else trend_agg["_period_str"].iloc[0],
        fillcolor="#3C37FF", opacity=0.08, line_width=0,
        annotation_text=f"Period 1", annotation_position="top left",
        annotation_font=dict(color="#3C37FF", size=11),
    )
    fig_trend.add_vrect(
        x0=trend_agg.loc[trend_agg["_period"] >= p2_start_ts, "_period_str"].iloc[0]
           if not trend_agg.loc[trend_agg["_period"] >= p2_start_ts].empty else trend_agg["_period_str"].iloc[-1],
        x1=trend_agg.loc[trend_agg["_period"] <= p2_end_ts, "_period_str"].iloc[-1]
           if not trend_agg.loc[trend_agg["_period"] <= p2_end_ts].empty else trend_agg["_period_str"].iloc[-1],
        fillcolor="#FF6F61", opacity=0.08, line_width=0,
        annotation_text=f"Period 2", annotation_position="top left",
        annotation_font=dict(color="#FF6F61", size=11),
    )

    fig_trend.update_layout(
        plot_bgcolor="#F9F6F0",
        paper_bgcolor="#F9F6F0",
        font=dict(color="#12123B", size=13, family="Arial, sans-serif"),
        title=dict(font=dict(size=15, color="#12123B", family="Arial Black, Arial, sans-serif")),
        xaxis=dict(tickfont=dict(size=11, color="#12123B"), tickangle=-45, title=None),
        yaxis=dict(
            tickprefix=y_prefix,
            tickformat=",.0f",
            gridcolor="#C8C8C8",
            tickfont=dict(size=11, color="#12123B"),
            title=dict(text=trend_metric, font=dict(color="#12123B", size=13))
        ),
        height=450,
        margin=dict(t=80, b=120, l=80, r=40),
        showlegend=False,
    )
    st.plotly_chart(fig_trend, use_container_width=True)


# =========================
# PER PRODUCT PERFORMANCE
# =========================
if page == "Per Product Performance":
    perf_df = product_df.copy()
    perf_df["ProductId"] = perf_df["ProductId"].astype(str)

    st.markdown("<h1 style='color:#12123B;'>Per Product Performance</h1>", unsafe_allow_html=True)

    with st.expander("Filter Products by Attributes", expanded=True):
        filter_columns = st.multiselect("Select attributes to filter on", perf_df.columns.tolist())
        filters = {}
        for col in filter_columns:
            unique_vals  = perf_df[col].dropna().unique()
            selected_vals = st.multiselect(f"Select values for '{col}'", sorted(unique_vals.astype(str)), key=col)
            if selected_vals:
                filters[col] = selected_vals
        filtered_df = perf_df.copy()
        for col, vals in filters.items():
            filtered_df = filtered_df[filtered_df[col].astype(str).isin(vals)]
    st.dataframe(filtered_df, use_container_width=True)

    if not filtered_df.empty:
        def calc_pct(df, after_col, before_col):
            after  = df[after_col].sum()
            before = df[before_col].sum()
            return (round(((after - before) / before) * 100, 2) if before != 0 else 0.0, after, before)

        rev_pct, rev_after, rev_before = calc_pct(filtered_df, 'Revenue After', 'Revenue Before')
        mar_pct, mar_after, mar_before = calc_pct(filtered_df, 'Margin After',  'Margin Before')
        qty_pct, qty_after, qty_before = calc_pct(filtered_df, 'Quantity After','Quantity Before')

        mar_pct_before      = (mar_before / rev_before * 100) if rev_before != 0 else 0.0
        mar_pct_after       = (mar_after  / rev_after  * 100) if rev_after  != 0 else 0.0
        mar_pct_delta       = mar_pct_after - mar_pct_before
        mar_pct_delta_color = "green" if mar_pct_delta >= 0 else "red"

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("<h2 class='column-title'>Revenue</h2>", unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:15px; border-radius:0px; margin-bottom:10px;">
                    <h5 style="margin:0; color:#414168;">This period</h5>
                    <div style="display:flex; justify-content:space-between;">
                        <h3 style="margin:0; color:#12123B;">€{rev_after:,.0f}</h3>
                        <p style="margin:0; color:#414168;">% Change: {style_pct_change(rev_pct)}</p>
                    </div>
                    <p style="margin:0; color:#414168;">Last period: €{rev_before:,.0f}</p>
                </div>""", unsafe_allow_html=True)

        with col2:
            st.markdown("<h2 class='column-title'>Margin</h2>", unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:15px; border-radius:0px; margin-bottom:10px;">
                    <h5 style="margin:0; color:#414168;">This period</h5>
                    <div style="display:flex; justify-content:space-between;">
                        <h3 style="margin:0; color:#12123B;">€{mar_after:,.0f}</h3>
                        <p style="margin:0; color:#414168;">% Change: {style_pct_change(mar_pct)}</p>
                    </div>
                    <p style="margin:0; color:#414168;">Last period: €{mar_before:,.0f}</p>
                    <p style="margin:4px 0 0 0; color:#414168; font-size:12px;">
                        Margin %: <b style="color:#12123B;">{mar_pct_after:.1f}%</b> &nbsp;|&nbsp;
                        Last period: {mar_pct_before:.1f}% &nbsp;|&nbsp;
                        Change: <span style="color:{mar_pct_delta_color};">{mar_pct_delta:+.2f}pp</span>
                    </p>
                </div>""", unsafe_allow_html=True)

        with col3:
            st.markdown("<h2 class='column-title'>Quantity</h2>", unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:15px; border-radius:0px; margin-bottom:10px;">
                    <h5 style="margin:0; color:#414168;">This period</h5>
                    <div style="display:flex; justify-content:space-between;">
                        <h3 style="margin:0; color:#12123B;">{qty_after:,.0f}</h3>
                        <p style="margin:0; color:#414168;">% Change: {style_pct_change(qty_pct)}</p>
                    </div>
                    <p style="margin:0; color:#414168;">Last period: {qty_before:,.0f}</p>
                </div>""", unsafe_allow_html=True)

    st.markdown("<br><h2 class='column-title'>Create a Visual Comparison</h2>", unsafe_allow_html=True)
    with st.container():
        agg_method = st.selectbox("Select Aggregation Method", ["Sum", "Average"])
        metric     = st.selectbox("Select Metric for Visual", ["Quantity", "Revenue", "Margin"])

        group1_cols   = st.multiselect("Select Group 1 Columns", product_df.columns.tolist(), key="group1_cols")
        filters_group1 = {}
        for col in group1_cols:
            filter_vals = st.multiselect(f"Select values for Group 1 ({col})",
                                         sorted(product_df[col].dropna().unique().astype(str)), key=f"group1_{col}")
            if filter_vals:
                filters_group1[col] = filter_vals

        group2_cols   = st.multiselect("Select Group 2 Columns", product_df.columns.tolist(), key="group2_cols")
        filters_group2 = {}
        for col in group2_cols:
            filter_vals = st.multiselect(f"Select values for Group 2 ({col})",
                                         sorted(product_df[col].dropna().unique().astype(str)), key=f"group2_{col}")
            if filter_vals:
                filters_group2[col] = filter_vals

        agg_func   = np.sum if agg_method == "Sum" else np.mean
        before_col = f"{metric} Before"
        after_col  = f"{metric} After"

        df_group1 = product_df.copy()
        for col, vals in filters_group1.items():
            df_group1 = df_group1[df_group1[col].astype(str).isin(vals)]

        if filters_group2:
            df_group2 = product_df.copy()
            for col, vals in filters_group2.items():
                df_group2 = df_group2[df_group2[col].astype(str).isin(vals)]
        else:
            df_group2 = pd.DataFrame()

        g1_before = agg_func(df_group1[before_col]) if not df_group1.empty else 0
        g1_after  = agg_func(df_group1[after_col])  if not df_group1.empty else 0
        g2_before = agg_func(df_group2[before_col]) if not df_group2.empty else None
        g2_after  = agg_func(df_group2[after_col])  if not df_group2.empty else None

        plot_df = [{"Group": "Group 1", "Period": "Before", "Value": g1_before},
                   {"Group": "Group 1", "Period": "After",  "Value": g1_after}]
        if not df_group2.empty:
            plot_df += [{"Group": "Group 2", "Period": "Before", "Value": g2_before},
                        {"Group": "Group 2", "Period": "After",  "Value": g2_after}]
        plot_df = pd.DataFrame(plot_df)

        fig = px.line(plot_df, x="Period", y="Value", color="Group", markers=True,
                      title=f"{agg_method} {metric} Comparison Before and After")
        fig.update_layout(xaxis_title="Period", yaxis_title=metric, legend_title="Group")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br><h2 class='column-title'>Top and Bottom Products</h2>", unsafe_allow_html=True)
    df_for_top = filtered_df if 'filtered_df' in locals() else perf_df

    selected_metric = st.selectbox("Select a Metric:", ["Revenue", "Margin", "Quantity"], index=0)
    top_x           = st.selectbox("Select the Number of Top Products to Display:", [5, 10, 15, 20, 30], index=0)
    selected_column = f"{selected_metric} After"

    top_products    = df_for_top[df_for_top[selected_column] > 0].nlargest(top_x, selected_column).copy()
    bottom_products = df_for_top[df_for_top[selected_column] > 0].nsmallest(top_x, selected_column).copy()
    for d in (top_products, bottom_products):
        d[selected_column] = d[selected_column].round(2)
        d["ProductId"]     = d["ProductId"].astype(str)

    fig_top = px.bar(top_products, x="ProductId", y=selected_column,
                     title=f"Top {top_x} Products by {selected_metric}", text=selected_column)
    fig_top.update_xaxes(type="category")
    st.plotly_chart(fig_top, use_container_width=True)

    fig_bottom = px.bar(bottom_products, x="ProductId", y=selected_column,
                        title=f"Bottom {top_x} Products by {selected_metric}", text=selected_column)
    fig_bottom.update_xaxes(type="category")
    st.plotly_chart(fig_bottom, use_container_width=True)

    st.markdown("---")
    st.markdown("<h2 style='color:#12123B;'>Outlier Analysis</h2>", unsafe_allow_html=True)

    outlier_metric = st.selectbox("Select Metric for Outlier Analysis", ["Revenue", "Margin", "Quantity"])
    metric_columns = {
        "Revenue":  ("Revenue Before",  "Revenue After"),
        "Margin":   ("Margin Before",   "Margin After"),
        "Quantity": ("Quantity Before", "Quantity After"),
    }
    before_col, after_col = metric_columns[outlier_metric]

    excluded_cols   = set(col for cols in metric_columns.values() for col in cols)
    filterable_cols = [col for col in perf_df.columns if col not in excluded_cols and col != "ProductId"]

    with st.expander("Filter Outlier Table", expanded=False):
        filter_columns = st.multiselect("Select attributes to filter on", filterable_cols)
        filters = {}
        for col in filter_columns:
            unique_vals   = perf_df[col].dropna().unique()
            selected_vals = st.multiselect(f"Select values for '{col}'", sorted(unique_vals.astype(str)), key=f"outlier_{col}")
            if selected_vals:
                filters[col] = selected_vals
        filtered_perf_df = perf_df.copy()
        for col, vals in filters.items():
            filtered_perf_df = filtered_perf_df[filtered_perf_df[col].astype(str).isin(vals)]

    attribute_cols = [col for col in filtered_perf_df.columns if col not in excluded_cols and col != "ProductId"]
    outlier_df     = filtered_perf_df[["ProductId"] + attribute_cols + [before_col, after_col]].copy()
    outlier_df["Delta"] = outlier_df[after_col] - outlier_df[before_col]
    outlier_df[[before_col, after_col, "Delta"]] = outlier_df[[before_col, after_col, "Delta"]].round(2)
    outlier_df = outlier_df.sort_values("Delta", ascending=True)

    styled_df = outlier_df.style.background_gradient(subset=["Delta"], cmap='RdYlGn', low=0.2, high=0.8).format(precision=2)
    st.dataframe(styled_df, use_container_width=True)


# =========================
# EFFECT ANALYSIS
# =========================
if page == "Effect Analysis":
    st.markdown("<h1 style='color:#12123B;'>Effect Analysis</h1>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:#414168; font-size:15px;'>Decomposing revenue and margin changes between "
        f"<b>{p1_label}</b> and <b>{p2_label}</b> into <b>Volume</b>, <b>Mix</b> and <b>Price</b> effects.</p>",
        unsafe_allow_html=True,
    )

    ea_inclusion = st.selectbox(
        "Product inclusion",
        options=["All products (zero-fill missing period)", "Both periods only"],
        key="ea_inclusion",
        help=(
            "All products: includes products sold in only one period — their full change lands in Volume effect. "
            "Both periods only: cleaner decomposition but excludes new/discontinued products."
        ),
    )
    use_all   = ea_inclusion == "All products (zero-fill missing period)"
    cache_key = "effect_all" if use_all else "effect_intersect"

    comp_df = st.session_state.get(f"{cache_key}_comp_df")
    overall = st.session_state.get(f"{cache_key}_overall")

    if comp_df is None or overall is None:
        attention_banner("Rebuild the per-product table from the sidebar to populate the Effect Analysis.")
        st.stop()

    comp_df_filtered = comp_df.copy()
    for col, vals in active_filters.items():
        if col in comp_df_filtered.columns:
            comp_df_filtered = comp_df_filtered[comp_df_filtered[col].astype(str).isin(vals)]
    if search_q and "ProductId" in comp_df_filtered.columns:
        comp_df_filtered = comp_df_filtered[
            comp_df_filtered["ProductId"].astype(str).str.contains(search_q, case=False, na=False)
        ]

    def _recompute_overall(df):
        return pd.Series({
            "Rev_P1":     df["Rev_base"].sum(),    "Rev_P2":     df["Rev_actual"].sum(),
            "Vol_Rev":    df["Vol_Rev"].sum(),       "Mix_Rev":    df["Mix_Rev"].sum(),
            "Price_Rev":  df["Price_Rev"].sum(),
            "Mar_P1":     df["Mar_base"].sum(),     "Mar_P2":     df["Mar_actual"].sum(),
            "Vol_Mar":    df["Vol_Mar"].sum(),       "Mix_Mar":    df["Mix_Mar"].sum(),
            "Price_Mar":  df["Price_Mar"].sum(),
            "N_products": len(df),
            "N_p1_only":  int(df["In_P1_Only"].sum()) if "In_P1_Only" in df.columns else 0,
            "N_p2_only":  int(df["In_P2_Only"].sum()) if "In_P2_Only" in df.columns else 0,
        })

    ov = _recompute_overall(comp_df_filtered)

    if use_all and (ov["N_p1_only"] > 0 or ov["N_p2_only"] > 0):
        st.markdown(f"""
            <div style="background-color:#F9F6F0; border-left:4px solid #3C37FF; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    <b>{int(ov['N_p1_only']):,}</b> products sold only in Period 1 (discontinued) and
                    <b>{int(ov['N_p2_only']):,}</b> sold only in Period 2 (new) are included.
                    Their full revenue/margin change appears in the Volume effect.
                </span>
            </div>""", unsafe_allow_html=True)

    st.markdown("### Summary")

    def _pct(after, before):
        return round((after - before) / before * 100, 2) if before != 0 else 0.0

    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    kpi_data = [
        ("Products analysed",      f"{int(ov['N_products']):,}",              None,                                                    kpi_col1),
        ("Revenue change",         f"€{ov['Rev_P2'] - ov['Rev_P1']:+,.0f}",   _pct(ov['Rev_P2'], ov['Rev_P1']),                        kpi_col2),
        ("Margin change",          f"€{ov['Mar_P2'] - ov['Mar_P1']:+,.0f}",   _pct(ov['Mar_P2'], ov['Mar_P1']),                        kpi_col3),
        ("Price effect on revenue",f"€{ov['Price_Rev']:+,.0f}",               _pct(ov['Price_Rev'], ov['Rev_P1']) if ov['Rev_P1'] != 0 else 0.0, kpi_col4),
    ]

    for label, value, pct, col in kpi_data:
        pct_html = (f"<span style='color:{'green' if pct >= 0 else 'red'}; font-size:13px;'>{pct:+.2f}%</span>"
                    if pct is not None else "<span style='visibility:hidden; font-size:13px;'>+0.00%</span>")
        with col:
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:16px; border-radius:8px;
                            box-shadow:0 4px 6px rgba(0,0,0,0.08); margin-bottom:12px;
                            height:130px; display:flex; flex-direction:column; justify-content:space-between;">
                    <p style="margin:0; color:#414168; font-size:13px;">{label}</p>
                    <h3 style="margin:4px 0 2px 0; color:#12123B;">{value}</h3>
                    {pct_html}
                </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Effect Breakdown")
    eff_col1, eff_col2 = st.columns(2)

    def _effect_card(label, vol, mix, price, baseline, col):
        def _fmt(v):
            pct = (v / baseline * 100) if baseline != 0 else 0
            c   = "green" if v >= 0 else "#FF6F61"
            return f"<span style='color:{c};'>€{v:+,.0f} ({pct:+.1f}%)</span>"
        with col:
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:16px; border-radius:8px;
                            box-shadow:0 4px 6px rgba(0,0,0,0.08); margin-bottom:12px;">
                    <h4 style="margin:0 0 10px 0; color:#12123B;">{label}</h4>
                    <table style="width:100%; border-collapse:collapse;">
                        <tr><td style="color:#414168; padding:4px 0;">Volume effect</td><td style="text-align:right;">{_fmt(vol)}</td></tr>
                        <tr><td style="color:#414168; padding:4px 0;">Mix effect</td><td style="text-align:right;">{_fmt(mix)}</td></tr>
                        <tr><td style="color:#414168; padding:4px 0;">Price effect</td><td style="text-align:right;">{_fmt(price)}</td></tr>
                    </table>
                </div>""", unsafe_allow_html=True)

    _effect_card("Revenue decomposition", ov["Vol_Rev"], ov["Mix_Rev"], ov["Price_Rev"], ov["Rev_P1"], eff_col1)
    _effect_card("Margin decomposition",  ov["Vol_Mar"], ov["Mix_Mar"], ov["Price_Mar"], ov["Mar_P1"], eff_col2)

    with st.expander("How are effects calculated?", expanded=False):
        st.markdown("""
        | Step | What's held constant | What changes | Effect captured |
        |---|---|---|---|
        | Base | P1 price & P1 mix | - | Baseline |
        | Mix-adjusted | P1 price | P2 quantities rescaled to P1 total volume | Volume effect |
        | Volume-adjusted | P1 price | P2 actual quantities | Mix effect |
        | Actual | P2 price | P2 actual quantities | Price effect |
        """)

    st.markdown("### Value Bridge")
    bridge_metric = st.selectbox("Select metric", ["Revenue", "Margin"], key="bridge_metric")
    if bridge_metric == "Revenue":
        fig = make_waterfall_plotly(ov["Rev_P1"], ov["Rev_P2"], ov["Vol_Rev"], ov["Mix_Rev"], ov["Price_Rev"], "Revenue", p1_label, p2_label)
    else:
        fig = make_waterfall_plotly(ov["Mar_P1"], ov["Mar_P2"], ov["Vol_Mar"], ov["Mix_Mar"], ov["Price_Mar"], "Margin",  p1_label, p2_label)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Contribution Drill-Down")
    ea_metric = st.selectbox("Metric", ["Revenue", "Margin"], key="ea_metric")

    attr_cols_available = [c for c in comp_df_filtered.columns if c not in {
        "ProductId","Rev_base","Rev_mix","Rev_vol","Rev_actual","Mar_base","Mar_mix","Mar_vol","Mar_actual",
        "Vol_Rev","Mix_Rev","Price_Rev","Vol_Mar","Mix_Mar","Price_Mar",
        "Price_P1","Price_P2","MarPU_P1","MarPU_P2","Qty_mix",
        "Quantity_P1","Quantity_P2","Revenue_P1","Revenue_P2","Margin_P1","Margin_P2",
        "In_P1_Only","In_P2_Only"}]

    ea_group = st.selectbox("Group by", ["Product level"] + attr_cols_available, key="ea_group")
    ea_top_n = st.selectbox("Show top N by absolute change", [10, 15, 20, 30, 50], key="ea_top_n")

    group_col   = None if ea_group == "Product level" else ea_group
    fig_contrib = make_contribution_bar(comp_df_filtered, metric_name=ea_metric,
                                        p1_label=p1_label, p2_label=p2_label,
                                        group_col=group_col, top_n=ea_top_n)
    st.plotly_chart(fig_contrib, use_container_width=True)

    st.markdown("---")
    st.markdown("### Decomposition Table")
    table_metric = st.selectbox("Metric", ["Revenue", "Margin"], key="ea_table_metric")

    vol_col_   = "Vol_Rev"    if table_metric == "Revenue" else "Vol_Mar"
    mix_col_   = "Mix_Rev"    if table_metric == "Revenue" else "Mix_Mar"
    price_col_ = "Price_Rev"  if table_metric == "Revenue" else "Price_Mar"
    base_col   = "Rev_base"   if table_metric == "Revenue" else "Mar_base"
    act_col    = "Rev_actual" if table_metric == "Revenue" else "Mar_actual"

    display_cols = ["ProductId"] + attr_cols_available + [base_col, act_col, vol_col_, mix_col_, price_col_]
    display_cols = [c for c in display_cols if c in comp_df_filtered.columns]

    table_df = comp_df_filtered[display_cols].copy().rename(columns={
        base_col: f"{table_metric} P1", act_col: f"{table_metric} P2",
        vol_col_: "Volume Effect", mix_col_: "Mix Effect", price_col_: "Price Effect",
    })
    table_df["Total Change"] = table_df["Volume Effect"] + table_df["Mix Effect"] + table_df["Price Effect"]
    for c in [f"{table_metric} P1", f"{table_metric} P2", "Volume Effect", "Mix Effect", "Price Effect", "Total Change"]:
        table_df[c] = table_df[c].round(2)
    table_df = table_df.sort_values("Total Change", ascending=True)

    styled_table = table_df.style.background_gradient(subset=["Total Change"], cmap="RdYlGn", low=0.2, high=0.8).format(precision=2)
    st.dataframe(styled_table, use_container_width=True)


# =========================
# COST ANALYSIS
# =========================
if page == "Cost Analysis":
    st.markdown("<h1 style='color:#12123B;'>Cost Analysis</h1>", unsafe_allow_html=True)

    product_df = st.session_state.get("product_df")
    if product_df is None:
        attention_banner("Build the per-product table first.")
        st.stop()

    df = product_df.copy()
    df["ProductId"] = df["ProductId"].astype(str)

    def _dark_layout(fig, height=500):
        fig.update_layout(template="plotly_dark",
                          font=dict(color="#FFFFFF", size=13, family="Arial, sans-serif"),
                          height=height, margin=dict(t=80, b=100, l=80, r=40))
        return fig

    st.markdown("### Summary")
    total_cost_before = df["Cost Before"].sum()
    total_cost_after  = df["Cost After"].sum()
    cost_change       = total_cost_after - total_cost_before
    qty_before        = df["Quantity Before"].sum()
    qty_after         = df["Quantity After"].sum()
    cpu_before        = total_cost_before / qty_before if qty_before != 0 else 0
    cpu_after         = total_cost_after  / qty_after  if qty_after  != 0 else 0
    cpu_change_pct    = ((cpu_after - cpu_before) / cpu_before * 100) if cpu_before != 0 else 0

    def _pct(after, before):
        return round((after - before) / before * 100, 2) if before != 0 else 0.0

    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    kpi_data = [
        ("Total Cost Change",      f"€{cost_change:+,.0f}",   _pct(total_cost_after, total_cost_before), kpi_col1),
        ("Cost per Unit (Before)", f"€{cpu_before:,.2f}",      None,                                      kpi_col2),
        ("Cost per Unit (After)",  f"€{cpu_after:,.2f}",       None,                                      kpi_col3),
        ("CPU Change",             f"{cpu_change_pct:+.2f}%",  cpu_change_pct,                            kpi_col4),
    ]
    for label, value, pct, col in kpi_data:
        pct_html = (f"<span style='color:{'green' if pct >= 0 else 'red'}; font-size:13px;'>{pct:+.2f}%</span>"
                    if pct is not None else "<span style='visibility:hidden;'>+0.00%</span>")
        with col:
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:16px; border-radius:8px;
                            box-shadow:0 4px 6px rgba(0,0,0,0.08); margin-bottom:12px;
                            height:130px; display:flex; flex-direction:column; justify-content:space-between;">
                    <p style="margin:0; color:#414168; font-size:13px;">{label}</p>
                    <h3 style="margin:4px 0 2px 0; color:#12123B;">{value}</h3>
                    {pct_html}
                </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Product Cost Diagnostics")

    df["CPU Before"]  = df["Cost Before"] / df["Quantity Before"].replace(0, np.nan)
    df["CPU After"]   = df["Cost After"]  / df["Quantity After"].replace(0, np.nan)
    df["Cost Change"] = df["Cost After"]  - df["Cost Before"]
    df["CPU Change"]  = df["CPU After"]   - df["CPU Before"]

    price_counts = (raw_df.groupby(product_col)[price_col].nunique().reset_index()
                    .rename(columns={product_col: "ProductId", price_col: "Unique Prices"}))
    price_counts["ProductId"] = price_counts["ProductId"].astype(str)
    df = df.merge(price_counts, on="ProductId", how="left")

    st.dataframe(df[["ProductId","Cost Before","Cost After","Cost Change",
                      "CPU Before","CPU After","CPU Change","Unique Prices"]]
                 .round(2).sort_values("Cost Change", ascending=False), use_container_width=True)

    st.markdown("---")
    st.markdown("### Top Cost Increases")

    cost_view = st.selectbox("View", ["Total Cost Change", "Cost per Unit Change"], key="cost_view")
    if cost_view == "Total Cost Change":
        top_cost = df.sort_values("Cost Change", ascending=False).head(15)
        y_col, title = "Cost Change", "Top Total Cost Increase by Product"
    else:
        top_cost = df.sort_values("CPU Change", ascending=False).head(15)
        y_col, title = "CPU Change", "Top Cost per Unit Increase by Product"

    fig_top = px.bar(top_cost, x="ProductId", y=y_col, title=title, text=y_col)
    fig_top.update_traces(marker_color="#3C37FF",
                          texttemplate="€%{text:.2f}" if "CPU" in y_col else "€%{text:.0f}",
                          textposition="outside", textfont=dict(color="#FFFFFF", size=11))
    _dark_layout(fig_top)
    fig_top.update_layout(title=dict(font=dict(size=15, family="Arial Black, Arial, sans-serif")),
                          xaxis=dict(tickangle=-45),
                          yaxis=dict(tickprefix="€", tickformat=",.2f" if "CPU" in y_col else ",.0f"))
    st.plotly_chart(fig_top, use_container_width=True)

    st.markdown("---")

    dt_series_raw = _ensure_datetime(raw_df[date_col].copy())
    mask_combined = (
        (dt_series_raw >= pd.Timestamp(p1_start)) & (dt_series_raw <= pd.Timestamp(p1_end))
    ) | (
        (dt_series_raw >= pd.Timestamp(p2_start)) & (dt_series_raw <= pd.Timestamp(p2_end))
    )
    raw_window = raw_df.loc[mask_combined].copy()
    raw_window[product_col] = raw_window[product_col].astype(str)
    valid_ids = df["ProductId"].astype(str).unique()

    st.markdown("### Cost Volatility Table")
    raw_window["_qty_num"]  = pd.to_numeric(raw_window[qty_col],  errors="coerce")
    raw_window["_cost_num"] = pd.to_numeric(raw_window[cost_col], errors="coerce")
    raw_window["_cpu_line"] = raw_window["_cost_num"] / raw_window["_qty_num"].replace(0, np.nan)

    cost_vol = (raw_window.groupby(product_col)["_cpu_line"]
                .agg(CPU_Mean="mean", CPU_Median="median", CPU_Std="std",
                     CPU_Min="min", CPU_Max="max",
                     CPU_Range=lambda x: x.max() - x.min(), Order_Lines="count")
                .reset_index().rename(columns={product_col: "ProductId"}))
    cost_vol["ProductId"] = cost_vol["ProductId"].astype(str)
    cost_vol["CV_CPU"]    = (cost_vol["CPU_Std"] / cost_vol["CPU_Mean"].replace(0, np.nan) * 100).round(2)
    cost_vol              = cost_vol.fillna(0)
    cost_vol              = cost_vol[cost_vol["ProductId"].isin(valid_ids)].copy()

    cv_col1, cv_col2 = st.columns(2)
    with cv_col1:
        vol_top_n = st.selectbox("Show top N most volatile products", [10, 15, 20, 30, 50], key="vol_top_n")
    with cv_col2:
        vol_sort = st.selectbox("Rank by", ["CV_CPU","CPU_Range","CPU_Std","Order_Lines"], key="vol_sort")

    cost_vol_top = cost_vol.sort_values(vol_sort, ascending=False).head(vol_top_n)
    high_vol     = cost_vol[cost_vol["CV_CPU"] > 10]

    vc1, vc2, vc3 = st.columns(3)
    for col_w, label, value in [
        (vc1, "Products with CV% > 10",  f"{len(high_vol):,}"),
        (vc2, "Avg CPU Range (top N)",   f"€{cost_vol_top['CPU_Range'].mean():,.2f}"),
        (vc3, "Max CPU Range observed",  f"€{cost_vol['CPU_Range'].max():,.2f}"),
    ]:
        with col_w:
            st.markdown(f"""
                <div style="background-color:#E8F4FD; padding:14px; border-radius:8px;
                            border-left:4px solid #3C37FF; margin-bottom:12px;">
                    <p style="margin:0; color:#12123B; font-size:13px;">{label}</p>
                    <h3 style="margin:4px 0 0 0; color:#0B0B45;">{value}</h3>
                </div>""", unsafe_allow_html=True)

    display_vol_cols = [c for c in ["ProductId","CPU_Mean","CPU_Median","CPU_Std","CPU_Min","CPU_Max","CPU_Range","CV_CPU","Order_Lines"]
                        if c in cost_vol_top.columns]
    styled_vol = (cost_vol_top[display_vol_cols]
                  .rename(columns={"CPU_Mean":"Avg CPU (€)","CPU_Median":"Median CPU (€)","CPU_Std":"Std Dev (€)",
                                   "CPU_Min":"Min CPU (€)","CPU_Max":"Max CPU (€)","CPU_Range":"CPU Range (€)",
                                   "CV_CPU":"CV% (CPU)","Order_Lines":"Order Lines"})
                  .round(2)
                  .style.background_gradient(subset=["CV% (CPU)"], cmap="YlOrRd", low=0.1, high=0.9)
                  .background_gradient(subset=["CPU Range (€)"], cmap="Blues", low=0.1, high=0.9))
    st.dataframe(styled_vol, use_container_width=True)

    fig_cv = px.bar(cost_vol_top.sort_values("CV_CPU", ascending=True), x="CV_CPU", y="ProductId",
                    orientation="h", title=f"Top {vol_top_n} Products by Cost-per-Unit CV%",
                    labels={"CV_CPU": "CV% (Cost per Unit)", "ProductId": "Product"}, text="CV_CPU")
    fig_cv.update_traces(marker_color="#3C37FF", texttemplate="%{text:.1f}%",
                         textposition="outside", textfont=dict(color="#FFFFFF", size=11))
    _dark_layout(fig_cv, height=max(350, vol_top_n * 28))
    fig_cv.update_layout(title=dict(font=dict(size=15, family="Arial Black, Arial, sans-serif")),
                         xaxis=dict(ticksuffix="%"), margin=dict(l=120, r=80, t=60, b=40))
    st.plotly_chart(fig_cv, use_container_width=True)

    with st.expander("How to interpret this table", expanded=False):
        st.markdown("""
        | Column | What it tells you |
        |---|---|
        | Avg / Median CPU (€) | Central tendency of cost per unit across order lines |
        | Std Dev (€) | Absolute spread around the mean |
        | CPU Range (€) | Max minus min CPU seen |
        | CV% (CPU) | Coefficient of variation: std / mean x 100 |
        | Order Lines | More lines = more reliable estimate |

        Rules of thumb: CV% < 5% stable, 5-15% monitor, > 15% investigate.
        """)


# =========================
# PRICE ANALYSIS
# =========================
if page == "Price Analysis":
    st.markdown("<h1 style='color:#12123B;'>Price Analysis</h1>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:#414168; font-size:15px;'>Analysing price consistency across all order lines "
        f"in <b>{p1_label}</b> and <b>{p2_label}</b>.</p>", unsafe_allow_html=True)

    product_df_pa = st.session_state.get("product_df")
    if product_df_pa is None:
        attention_banner("Build the per-product table first.")
        st.stop()

    df_pa = product_df_pa.copy()
    df_pa["ProductId"] = df_pa["ProductId"].astype(str)

    def _dark_layout_pa(fig, height=500):
        fig.update_layout(template="plotly_dark",
                          font=dict(color="#FFFFFF", size=13, family="Arial, sans-serif"),
                          height=height, margin=dict(t=80, b=100, l=80, r=40))
        return fig

    dt_series_raw = _ensure_datetime(raw_df[date_col].copy())
    mask_combined = (
        (dt_series_raw >= pd.Timestamp(p1_start)) & (dt_series_raw <= pd.Timestamp(p1_end))
    ) | (
        (dt_series_raw >= pd.Timestamp(p2_start)) & (dt_series_raw <= pd.Timestamp(p2_end))
    )
    raw_window = raw_df.loc[mask_combined].copy()
    raw_window[product_col] = raw_window[product_col].astype(str)
    raw_window["_price_num"] = pd.to_numeric(raw_window[price_col], errors="coerce")

    price_stats = (raw_window.groupby(product_col)["_price_num"]
                   .agg(Unique_Prices="nunique", Min_Price="min", Max_Price="max",
                        Avg_Price="mean", Median_Price="median", Std_Price="std", Order_Lines="count")
                   .reset_index().rename(columns={product_col: "ProductId"}))
    price_stats["ProductId"]   = price_stats["ProductId"].astype(str)
    price_stats["Price_Range"] = price_stats["Max_Price"] - price_stats["Min_Price"]
    price_stats["CV_Price"]    = (price_stats["Std_Price"] / price_stats["Avg_Price"].replace(0, np.nan) * 100).round(2)
    price_stats = price_stats.fillna(0)

    valid_ids   = df_pa["ProductId"].astype(str).unique()
    price_stats = price_stats[price_stats["ProductId"].isin(valid_ids)].copy()

    col_thresh, col_metric = st.columns(2)
    with col_thresh:
        max_unique        = int(price_stats["Unique_Prices"].max()) if not price_stats.empty else 10
        anomaly_threshold = st.slider("Flag products with more than N unique prices",
                                      min_value=1, max_value=max(max_unique, 2),
                                      value=min(5, max(max_unique, 2)), step=1, key="anomaly_threshold")
    with col_metric:
        sort_by_anomaly = st.selectbox("Sort table by",
                                       ["Unique_Prices","CV_Price","Price_Range","Order_Lines"], key="sort_anomaly")

    flagged         = price_stats[price_stats["Unique_Prices"] > anomaly_threshold].sort_values(sort_by_anomaly, ascending=False)
    total_flagged   = len(flagged)
    pct_flagged     = total_flagged / len(price_stats) * 100 if len(price_stats) > 0 else 0
    avg_unique_flag = flagged["Unique_Prices"].mean() if not flagged.empty else 0

    st.markdown("### Summary")
    flag_c1, flag_c2, flag_c3 = st.columns(3)
    for col_widget, label, value in [
        (flag_c1, "Flagged Products",            f"{total_flagged:,}"),
        (flag_c2, "% of Product Base",            f"{pct_flagged:.1f}%"),
        (flag_c3, "Avg Unique Prices (flagged)",  f"{avg_unique_flag:.1f}"),
    ]:
        with col_widget:
            st.markdown(f"""
                <div style="background-color:#FFF3CD; padding:14px; border-radius:8px;
                            border-left:4px solid #FFC107; margin-bottom:12px;">
                    <p style="margin:0; color:#6D5500; font-size:13px;">{label}</p>
                    <h3 style="margin:4px 0 0 0; color:#3D3000;">{value}</h3>
                </div>""", unsafe_allow_html=True)

    st.markdown("### Unique Prices Anomaly Flag")

    if flagged.empty:
        st.success(f"No products exceed {anomaly_threshold} unique prices in the selected periods.")
    else:
        show_cols = [c for c in ["ProductId","Unique_Prices","Min_Price","Max_Price",
                                  "Price_Range","Avg_Price","Median_Price","CV_Price","Order_Lines"] if c in flagged.columns]
        styled_flagged = (flagged[show_cols]
                          .rename(columns={"Unique_Prices":"# Unique Prices","Min_Price":"Min Price (€)",
                                           "Max_Price":"Max Price (€)","Price_Range":"Price Range (€)",
                                           "Avg_Price":"Avg Price (€)","Median_Price":"Median Price (€)",
                                           "CV_Price":"CV% (Price)","Order_Lines":"Order Lines"})
                          .round(2)
                          .style.background_gradient(subset=["# Unique Prices"], cmap="YlOrRd", low=0.1, high=0.9))
        st.dataframe(styled_flagged, use_container_width=True)

    with st.expander("How to interpret this table", expanded=False):
        st.markdown("""
        | Column | What it tells you |
        |---|---|
        | # Unique Prices | How many distinct invoice prices this product had across both periods |
        | Price Range (€) | Max minus min price |
        | CV% (Price) | Coefficient of variation: std / mean x 100. High CV = high relative variability |
        | Order Lines | Total order lines in window |

        Typical causes: manual overrides, VAT rounding, tiered pricing, data entry errors.
        """)

    st.markdown("---")
    st.markdown("### Distribution of Unique Price Counts")

    dist_data = price_stats["Unique_Prices"].value_counts().sort_index().reset_index()
    dist_data.columns = ["Unique Prices", "Product Count"]
    dist_data["Flagged"] = dist_data["Unique Prices"] > anomaly_threshold

    fig_dist = px.bar(dist_data, x="Unique Prices", y="Product Count", color="Flagged",
                      color_discrete_map={True: "#FF6F61", False: "#3C37FF"},
                      title="Distribution of Unique Price Counts Across Products",
                      labels={"Unique Prices": "# Unique Prices", "Product Count": "# Products"})
    _dark_layout_pa(fig_dist)
    fig_dist.update_layout(title=dict(font=dict(size=15, family="Arial Black, Arial, sans-serif")),
                           xaxis=dict(tickmode="linear"),
                           legend=dict(title_text="Anomalous", font=dict(size=13)))
    st.plotly_chart(fig_dist, use_container_width=True)


# =========================
# KEEP PROFIT
# =========================
if page == "Keep Profit":
    st.markdown("<h1 style='color:#12123B;'>Keep Profit</h1>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:#414168; font-size:15px;'>How much margin was retained because cost "
        f"reductions were not fully passed on to customers, between "
        f"<b>{p1_label}</b> and <b>{p2_label}</b>.</p>", unsafe_allow_html=True)

    product_df_kp = st.session_state.get("product_df")
    if product_df_kp is None:
        attention_banner("Build the per-product table first.")
        st.stop()

    def _dark_layout_kp(fig, height=500):
        fig.update_layout(template="plotly_dark",
                          font=dict(color="#FFFFFF", size=13, family="Arial, sans-serif"),
                          height=height, margin=dict(t=80, b=100, l=80, r=40))
        return fig

    # =========================
    # METHOD SELECTION
    # =========================
    kp_method = st.selectbox(
        "Price and cost calculation method",
        options=["Period average", "Most recent orderline"],
        key="kp_method",
        help=(
            "Period average: uses total revenue / total quantity and total cost / total quantity for each period. "
            "Most recent: uses the last orderline price and cost seen in each period per product."
        ),
    )

    df_kp = product_df_kp.copy()
    df_kp["ProductId"] = df_kp["ProductId"].astype(str)

    if kp_method == "Period average":
        # Weighted average price and cost per unit across the full period
        df_kp["Price_Before"] = df_kp["Revenue Before"] / df_kp["Quantity Before"].replace(0, np.nan)
        df_kp["Price_After"]  = df_kp["Revenue After"]  / df_kp["Quantity After"].replace(0, np.nan)
        df_kp["CPU_Before"]   = df_kp["Cost Before"]    / df_kp["Quantity Before"].replace(0, np.nan)
        df_kp["CPU_After"]    = df_kp["Cost After"]     / df_kp["Quantity After"].replace(0, np.nan)

    else:
        # Most recent orderline price and cost per product in each period
        dt_raw = _ensure_datetime(raw_df[date_col].copy())
        raw_kp = raw_df.copy()
        raw_kp[product_col]   = raw_kp[product_col].astype(str)
        raw_kp["_date"]       = dt_raw
        raw_kp["_price_num"]  = pd.to_numeric(raw_kp[price_col],  errors="coerce")
        raw_kp["_cost_num"]   = pd.to_numeric(raw_kp[cost_col],   errors="coerce")

        mask_p1_kp = (raw_kp["_date"] >= pd.Timestamp(p1_start)) & (raw_kp["_date"] <= pd.Timestamp(p1_end))
        mask_p2_kp = (raw_kp["_date"] >= pd.Timestamp(p2_start)) & (raw_kp["_date"] <= pd.Timestamp(p2_end))

        def _last_price_cost(mask, suffix):
            sub = raw_kp.loc[mask].sort_values("_date")
            last = sub.groupby(product_col, as_index=False).last()[
                [product_col, "_price_num", "_cost_num"]
            ].rename(columns={
                product_col:  "ProductId",
                "_price_num": f"Price_{suffix}",
                "_cost_num":  f"CPU_{suffix}",
            })
            last["ProductId"] = last["ProductId"].astype(str)
            return last

        last_p1 = _last_price_cost(mask_p1_kp, "Before")
        last_p2 = _last_price_cost(mask_p2_kp, "After")

        df_kp = df_kp.merge(last_p1, on="ProductId", how="left")
        df_kp = df_kp.merge(last_p2, on="ProductId", how="left")

    df_kp = df_kp.dropna(subset=["Price_Before","Price_After","CPU_Before","CPU_After"])
    df_kp = df_kp[(df_kp["Quantity Before"] > 0) & (df_kp["Quantity After"] > 0)].copy()

    df_kp["Cost_Reduction"]       = df_kp["CPU_Before"]    - df_kp["CPU_After"]
    df_kp["Price_Reduction"]      = df_kp["Price_Before"]   - df_kp["Price_After"]
    df_kp["Keep_Profit_Per_Unit"] = df_kp["Cost_Reduction"] - df_kp["Price_Reduction"]
    df_kp["Keep_Profit_Total"]    = df_kp["Keep_Profit_Per_Unit"] * df_kp["Quantity After"]
    df_kp["Keep_Profit_Flag"]     = (df_kp["Keep_Profit_Per_Unit"] > 0) & (df_kp["Cost_Reduction"] > 0)
    df_kp["Expected_Price"]       = df_kp["Price_Before"] - df_kp["Cost_Reduction"]
    df_kp["Keep_Profit_Check"]    = (df_kp["Price_After"] - df_kp["Expected_Price"]) * df_kp["Quantity After"]

    total_kp         = df_kp.loc[df_kp["Keep_Profit_Flag"], "Keep_Profit_Total"].sum()
    n_products_kp    = df_kp["Keep_Profit_Flag"].sum()
    n_products_total = len(df_kp)
    avg_kp_per_unit  = df_kp.loc[df_kp["Keep_Profit_Flag"], "Keep_Profit_Per_Unit"].mean()

    # =========================
    # STRATEGY FILTER
    # =========================
    strategy_col = "StrategyBoxName"
    if symson_df is not None and strategy_col in symson_df.columns and symson_product_col:
        sy_strategy = symson_df[[symson_product_col, strategy_col]].copy()
        sy_strategy[symson_product_col] = sy_strategy[symson_product_col].astype(str)
        sy_strategy = sy_strategy.drop_duplicates(symson_product_col).rename(
            columns={symson_product_col: "ProductId"})
        df_kp = df_kp.merge(sy_strategy, on="ProductId", how="left")

        strategy_options = sorted(df_kp[strategy_col].dropna().unique().astype(str))
        if strategy_options:
            selected_strategies = st.multiselect(
                "Filter by Strategy (StrategyBoxName)",
                options=strategy_options,
                key="kp_strategy_filter",
                help="Filter products by their Symson pricing strategy.",
            )
            if selected_strategies:
                df_kp = df_kp[df_kp[strategy_col].astype(str).isin(selected_strategies)].copy()

    total_kp         = df_kp.loc[df_kp["Keep_Profit_Flag"], "Keep_Profit_Total"].sum()
    n_products_kp    = df_kp["Keep_Profit_Flag"].sum()
    n_products_total = len(df_kp)
    avg_kp_per_unit  = df_kp.loc[df_kp["Keep_Profit_Flag"], "Keep_Profit_Per_Unit"].mean()

    st.markdown("### Summary")
    kp_pct_of_total = (n_products_kp / n_products_total * 100) if n_products_total > 0 else 0.0

    kp_c1, kp_c2, kp_c3 = st.columns(3)
    for col_w, label, value, subtext in [
        (kp_c1, "Total Keep Profit",         f"€{total_kp:,.0f}",                                       None),
        (kp_c2, "Products with Keep Profit", f"{n_products_kp:,} / {n_products_total:,}",               f"{kp_pct_of_total:.1f}%"),
        (kp_c3, "Avg Keep Profit per Unit",  f"€{avg_kp_per_unit:,.2f}" if n_products_kp > 0 else "—",  None),
    ]:
        with col_w:
            if subtext:
                value_html = f"""<div style="display:flex; align-items:baseline;">
                    <h3 style="margin:4px 0 0 0; color:#12123B;">{value}</h3>
                    <span style="color:#414168; font-size:13px; margin-left:8px;">{subtext}</span>
                </div>"""
            else:
                value_html = f'<h3 style="margin:4px 0 0 0; color:#12123B;">{value}</h3>'
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:16px; border-radius:8px;
                            box-shadow:0 4px 6px rgba(0,0,0,0.08); margin-bottom:12px;
                            height:110px; display:flex; flex-direction:column; justify-content:space-between;">
                    <p style="margin:0; color:#414168; font-size:13px;">{label}</p>
                    {value_html}
                </div>""", unsafe_allow_html=True)

    with st.expander("How is Keep Profit calculated?", expanded=False):
        st.markdown(f"""
        | Step | Formula |
        |---|---|
        | Cost Reduction per unit | `CPU_before - CPU_after` |
        | Price Reduction per unit | `Price_before - Price_after` |
        | Keep Profit per unit | `Cost Reduction - Price Reduction` |
        | Keep Profit total | `Keep Profit per unit x Quantity_after` |

        A product qualifies only when cost actually decreased (`Cost Reduction > 0`) and the price did not fall by as much. Products where costs rose, or where the price dropped more than the cost, appear in the Margin Leakage table instead.

        Only products present in both periods with valid cost and price data are included.

        **Current method: {kp_method}**
        - *Period average*: price and cost per unit are derived by dividing total period revenue / cost by total period quantity. Smooths out within-period variation.
        - *Most recent orderline*: uses the last invoiced price and cost seen within each period per product. Closer to the actual price in effect at the end of the period.
        """)

    st.markdown("### Margin Bridge including Keep Profit")
    df_kp["MarPU_Before"] = df_kp["Price_Before"] - df_kp["CPU_Before"]
    df_kp["MarPU_After"]  = df_kp["Price_After"]  - df_kp["CPU_After"]

    margin_before_wf     = (df_kp["MarPU_Before"] * df_kp["Quantity Before"]).sum()
    margin_after_wf      = (df_kp["MarPU_After"]  * df_kp["Quantity After"]).sum()
    volume_effect_kp     = ((df_kp["Quantity After"] - df_kp["Quantity Before"]) * df_kp["MarPU_Before"]).sum()
    margin_effect_kp     = (df_kp["Quantity After"] * (df_kp["MarPU_After"] - df_kp["MarPU_Before"])).sum()
    keep_profit_total_wf = df_kp.loc[df_kp["Keep_Profit_Flag"], "Keep_Profit_Total"].sum()
    margin_effect_excl   = margin_effect_kp - keep_profit_total_wf

    labels_wf  = [f"Margin {p1_label}", "Volume Effect", "Margin Effect", "Keep Profit", f"Margin {p2_label}"]
    values_wf  = [margin_before_wf, volume_effect_kp, margin_effect_excl, keep_profit_total_wf, margin_after_wf]
    measure_wf = ["absolute", "relative", "relative", "relative", "total"]

    text_wf = []
    for v, m in zip(values_wf, measure_wf):
        pct = (v / margin_before_wf * 100) if margin_before_wf != 0 else 0
        text_wf.append(f"€{v:,.0f}" if m == "absolute" else f"€{v:,.0f}<br>({pct:+.1f}%)" if m == "total" else f"€{v:+,.0f}<br>({pct:+.1f}%)")

    fig_wf = go.Figure(go.Waterfall(
        orientation="v", measure=measure_wf, x=labels_wf, y=values_wf,
        text=text_wf, textposition="auto",
        connector={"line": {"color": "#3C37FF", "width": 1.5, "dash": "dot"}},
        increasing={"marker": {"color": "#3C37FF"}},
        decreasing={"marker": {"color": "#FF6F61"}},
        totals={"marker": {"color": "#0B0B45"}},
        textfont={"size": 12, "color": "white", "family": "Arial, sans-serif"},
    ))
    fig_wf.update_layout(
        template="plotly_dark",
        title=dict(text=f"Margin Bridge: {p1_label} vs {p2_label}",
                   font=dict(size=16, family="Arial Black, Arial, sans-serif")),
        yaxis=dict(tickprefix="€", tickformat=",.0f"), xaxis=dict(tickangle=-15),
        height=550, margin=dict(t=100, b=80, l=90, r=40), showlegend=False,
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    st.markdown("---")
    st.markdown("### Top Products by Keep Profit")
    kp_positive = df_kp[df_kp["Keep_Profit_Flag"]].copy()

    kp_view_col, kp_n_col = st.columns(2)
    with kp_view_col:
        kp_sort = st.selectbox("Rank by",
                               ["Keep_Profit_Total","Keep_Profit_Per_Unit","Cost_Reduction"], key="kp_sort",
                               format_func=lambda x: {"Keep_Profit_Total":"Total Keep Profit (€)",
                                                       "Keep_Profit_Per_Unit":"Keep Profit per Unit (€)",
                                                       "Cost_Reduction":"Cost Reduction per Unit (€)"}[x])
    with kp_n_col:
        kp_top_n = st.selectbox("Show top N", [10, 15, 20, 30], key="kp_top_n")

    kp_top  = kp_positive.nlargest(kp_top_n, kp_sort)
    fig_kp  = px.bar(kp_top.sort_values(kp_sort, ascending=True), x=kp_sort, y="ProductId",
                     orientation="h", title=f"Top {kp_top_n} Products by {kp_sort.replace('_',' ')}",
                     text=kp_sort)
    fig_kp.update_traces(marker_color="#3C37FF", texttemplate="€%{text:,.2f}",
                         textposition="outside", textfont=dict(color="#FFFFFF", size=11))
    _dark_layout_kp(fig_kp, height=max(350, kp_top_n * 28))
    fig_kp.update_layout(title=dict(font=dict(size=15, family="Arial Black, Arial, sans-serif")),
                         xaxis=dict(tickprefix="€", tickformat=",.2f"), margin=dict(l=120, r=80, t=60, b=40))
    st.plotly_chart(fig_kp, use_container_width=True)

    st.markdown("---")
    st.markdown("### Product-Level Detail")

    display_kp_cols = [c for c in ["ProductId","Quantity After","CPU_Before","CPU_After","Cost_Reduction",
                                    "Price_Before","Price_After","Price_Reduction",
                                    "Keep_Profit_Per_Unit","Keep_Profit_Total"] if c in kp_positive.columns]
    styled_kp = (kp_positive[display_kp_cols]
                 .rename(columns={"Quantity After":"Qty (After)","CPU_Before":"Cost/Unit Before (€)",
                                  "CPU_After":"Cost/Unit After (€)","Cost_Reduction":"Cost Reduction/Unit (€)",
                                  "Price_Before":"Price/Unit Before (€)","Price_After":"Price/Unit After (€)",
                                  "Price_Reduction":"Price Reduction/Unit (€)",
                                  "Keep_Profit_Per_Unit":"Keep Profit/Unit (€)",
                                  "Keep_Profit_Total":"Keep Profit Total (€)"})
                 .round(2).sort_values("Keep Profit Total (€)", ascending=False)
                 .style.background_gradient(subset=["Keep Profit Total (€)"], cmap="Blues", low=0.1, high=0.9))
    st.dataframe(styled_kp, use_container_width=True)

    st.markdown("---")
    st.markdown("### Margin Leakage")
    st.markdown("Products where the price dropped more than the cost did. Candidates for pricing discipline review.")

    kp_leakage = df_kp[(~df_kp["Keep_Profit_Flag"]) & (df_kp["Cost_Reduction"] > 0)].copy()
    kp_leakage["Leakage_Per_Unit"] = kp_leakage["Keep_Profit_Per_Unit"].abs()
    kp_leakage["Leakage_Total"]    = kp_leakage["Leakage_Per_Unit"] * kp_leakage["Quantity After"]

    total_leakage   = kp_leakage["Leakage_Total"].sum()
    n_leakage       = len(kp_leakage)
    avg_leakage_pu  = kp_leakage["Leakage_Per_Unit"].mean() if n_leakage > 0 else 0.0
    lk_pct_of_total = (n_leakage / n_products_total * 100) if n_products_total > 0 else 0.0

    lk_c1, lk_c2, lk_c3 = st.columns(3)
    for col_w, label, value, subtext in [
        (lk_c1, "Total Margin Leakage",  f"€{total_leakage:,.0f}",                                  None),
        (lk_c2, "Products with Leakage", f"{n_leakage:,} / {n_products_total:,}",                   f"{lk_pct_of_total:.1f}%"),
        (lk_c3, "Avg Leakage per Unit",  f"€{avg_leakage_pu:,.2f}" if n_leakage > 0 else "—",      None),
    ]:
        with col_w:
            if subtext:
                value_html = f"""<div style="display:flex; align-items:baseline;">
                    <h3 style="margin:4px 0 0 0; color:#3D0A04;">{value}</h3>
                    <span style="color:#6D1A10; font-size:13px; margin-left:8px;">{subtext}</span>
                </div>"""
            else:
                value_html = f'<h3 style="margin:4px 0 0 0; color:#3D0A04;">{value}</h3>'
            st.markdown(f"""
                <div style="background-color:#FFF0EE; padding:16px; border-radius:8px;
                            border-left:4px solid #FF6F61; margin-bottom:12px; height:110px;
                            display:flex; flex-direction:column; justify-content:space-between;">
                    <p style="margin:0; color:#6D1A10; font-size:13px;">{label}</p>
                    {value_html}
                </div>""", unsafe_allow_html=True)

    if kp_leakage.empty:
        st.success("No margin leakage detected — all products with cost reductions held their price.")
    else:
        display_lk_cols = [c for c in ["ProductId","Quantity After","CPU_Before","CPU_After","Cost_Reduction",
                                        "Price_Before","Price_After","Price_Reduction",
                                        "Leakage_Per_Unit","Leakage_Total"] if c in kp_leakage.columns]
        styled_lk = (kp_leakage[display_lk_cols]
                     .rename(columns={"Quantity After":"Qty (After)","CPU_Before":"Cost/Unit Before (€)",
                                      "CPU_After":"Cost/Unit After (€)","Cost_Reduction":"Cost Reduction/Unit (€)",
                                      "Price_Before":"Price/Unit Before (€)","Price_After":"Price/Unit After (€)",
                                      "Price_Reduction":"Price Reduction/Unit (€)",
                                      "Leakage_Per_Unit":"Leakage/Unit (€)","Leakage_Total":"Leakage Total (€)"})
                     .round(2).sort_values("Leakage Total (€)", ascending=False)
                     .style.background_gradient(subset=["Leakage Total (€)"], cmap="Reds", low=0.1, high=0.9))
        st.dataframe(styled_lk, use_container_width=True)


# =========================
# SYMSON EFFECT
# =========================
if page == "Symson Effect":
    st.markdown("<h1 style='color:#12123B;'>Symson Effect</h1>", unsafe_allow_html=True)

    if symson_df is None or not symson_product_col or not symson_price_col:
        attention_banner("Upload the Symson product CSV and map its columns in the sidebar to use this page.")
        st.stop()

    def _dark_layout_sy(fig, height=500):
        fig.update_layout(template="plotly_dark",
                          font=dict(color="#FFFFFF", size=13, family="Arial, sans-serif"),
                          height=height, margin=dict(t=80, b=100, l=80, r=40))
        return fig

    # =========================
    # DATE SELECTION
    # =========================
    # Read PriceUpdatedOn from the Symson CSV and offer unique dates as options
    price_updated_col      = "PriceUpdatedOn"
    prev_price_col         = "PreviousAdjustedPrice"
    actual_price_col       = "AdjustedPrice"
    cost_col_sy            = "ProductTotalCost"

    required_sy_cols = [symson_product_col, price_updated_col, prev_price_col, actual_price_col, cost_col_sy]
    missing_sy_cols  = [c for c in required_sy_cols if c not in symson_df.columns]
    if missing_sy_cols:
        st.markdown(f"""
            <div style="background-color:#F9F6F0; border-left:4px solid #FF6F61; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    <b>Missing columns:</b> The Symson CSV is missing required columns: {', '.join(missing_sy_cols)}
                </span>
            </div>""", unsafe_allow_html=True)
        st.stop()

    sy_full = symson_df.copy()
    sy_full[symson_product_col]  = sy_full[symson_product_col].astype(str)
    sy_full[price_updated_col]   = pd.to_datetime(sy_full[price_updated_col], errors="coerce")
    sy_full[prev_price_col]      = pd.to_numeric(sy_full[prev_price_col],     errors="coerce")
    sy_full[actual_price_col]    = pd.to_numeric(sy_full[actual_price_col],   errors="coerce")
    sy_full[cost_col_sy]         = pd.to_numeric(sy_full[cost_col_sy],        errors="coerce")

    # Only keep rows where price actually changed
    sy_full = sy_full.dropna(subset=[price_updated_col, prev_price_col, actual_price_col, cost_col_sy])
    sy_full = sy_full[sy_full[actual_price_col] != sy_full[prev_price_col]].copy()

    if sy_full.empty:
        st.markdown("""
            <div style="background-color:#F9F6F0; border-left:4px solid #FF6F61; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    <b>No price changes found</b> in the Symson CSV — AdjustedPrice equals PreviousAdjustedPrice for all rows.
                </span>
            </div>""", unsafe_allow_html=True)
        st.stop()

    unique_dates = sorted(sy_full[price_updated_col].dt.date.unique(), reverse=True)

    st.markdown("<p style='color:#414168; font-size:15px;'>Select one or more price update dates, then define the orderlines window used to measure quantity sold after those updates.</p>", unsafe_allow_html=True)

    date_col1, date_col2, date_col3 = st.columns(3)
    with date_col1:
        selected_update_dates = st.multiselect(
            "Price update date(s) (PriceUpdatedOn)",
            options=unique_dates,
            default=[unique_dates[0]] if unique_dates else [],
            format_func=lambda d: d.strftime("%d %b %Y"),
            key="sy_update_dates",
        )
    with date_col2:
        sy_start_date = st.date_input(
            "Orderlines window start",
            value=unique_dates[0] if unique_dates else date.today(),
            key="sy_start_date",
            help="Start of the period used to measure quantity sold under the new price.",
        )
    with date_col3:
        sy_end_date = st.date_input(
            "Orderlines window end",
            value=unique_dates[0] if unique_dates else date.today(),
            key="sy_end_date",
            help="End of the period used to measure quantity sold under the new price.",
        )

    if not selected_update_dates:
        st.markdown("""
            <div style="background-color:#F9F6F0; border-left:4px solid #3C37FF; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    Select at least one price update date to continue.
                </span>
            </div>""", unsafe_allow_html=True)
        st.stop()

    # Filter Symson CSV to all selected update dates, keep most recent entry per product if duplicated
    sy_on_dates = sy_full[sy_full[price_updated_col].dt.date.isin(selected_update_dates)].copy()
    sy_on_dates = sy_on_dates.sort_values(price_updated_col, ascending=False)
    sy_on_dates = sy_on_dates.rename(columns={
        symson_product_col: "ProductId",
        prev_price_col:     "VVP_old",
        actual_price_col:   "AdjustedPrice",
        cost_col_sy:        "CostPerUnit",
    })
    sy_on_dates["PriceUpdatedOn_date"] = sy_on_dates[price_updated_col].dt.date
    sy_on_dates = sy_on_dates[["ProductId", "VVP_old", "AdjustedPrice", "CostPerUnit", "PriceUpdatedOn_date"]].drop_duplicates("ProductId")

    if sy_on_dates.empty:
        st.markdown("""
            <div style="background-color:#F9F6F0; border-left:4px solid #FF6F61; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    <b>No products with a price change</b> found on the selected dates.
                </span>
            </div>""", unsafe_allow_html=True)
        st.stop()

    # Filter orderlines to the defined window
    dt_series_raw = _ensure_datetime(raw_df[date_col].copy())
    mask_sy = (
        (dt_series_raw >= pd.Timestamp(sy_start_date)) &
        (dt_series_raw <= pd.Timestamp(sy_end_date))
    )
    raw_sy = raw_df.loc[mask_sy].copy()
    raw_sy[product_col]  = raw_sy[product_col].astype(str)
    raw_sy["_price_num"] = pd.to_numeric(raw_sy[price_col], errors="coerce")
    raw_sy["_qty_num"]   = pd.to_numeric(raw_sy[qty_col],   errors="coerce")

    if raw_sy.empty:
        st.markdown("""
            <div style="background-color:#F9F6F0; border-left:4px solid #FF6F61; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    <b>No orderlines found</b> in the selected orderlines window. Try adjusting the start or end date.
                </span>
            </div>""", unsafe_allow_html=True)
        st.stop()

    # Aggregate orderlines: Revenue and Quantity per product
    ol_agg = (raw_sy.groupby(product_col, as_index=False)
              .agg(
                  Revenue_window  = ("_price_num", lambda x: (x * raw_sy.loc[x.index, "_qty_num"]).sum()),
                  Quantity_window = ("_qty_num",   "sum"),
              )
              .rename(columns={product_col: "ProductId"}))
    ol_agg["ProductId"]      = ol_agg["ProductId"].astype(str)
    ol_agg["ActualPrice_ol"] = ol_agg["Revenue_window"] / ol_agg["Quantity_window"].replace(0, np.nan)

    # Merge: only products present in Symson on selected dates AND in orderlines
    sy_merged = sy_on_dates.merge(ol_agg, on="ProductId", how="inner")
    sy_merged = sy_merged.dropna(subset=["VVP_old", "AdjustedPrice", "CostPerUnit", "ActualPrice_ol"])
    sy_merged = sy_merged[sy_merged["Quantity_window"] > 0].copy()

    if sy_merged.empty:
        st.markdown("""
            <div style="background-color:#F9F6F0; border-left:4px solid #FF6F61; border-radius:8px;
                        padding:14px 18px; margin-bottom:16px; box-shadow:0 2px 4px rgba(0,0,0,0.06);">
                <span style="color:#12123B; font-size:14px;">
                    <b>No matching products</b> found between the selected Symson price updates and the orderlines window.
                    Try widening the orderlines window dates.
                </span>
            </div>""", unsafe_allow_html=True)
        st.stop()

    # =========================
    # SYMSON EFFECT FORMULA
    # VVP_old        = PreviousAdjustedPrice (baseline price)
    # AdjustedPrice  = current Symson-set price
    # CostPerUnit    = ProductTotalCost
    # Quantity       = from orderlines in defined window
    #
    # BaselineRevenue = Quantity * VVP_old
    # BaselineMargin  = BaselineRevenue - (Quantity * CostPerUnit)
    # ActualMargin    = (Quantity * AdjustedPrice) - (Quantity * CostPerUnit)
    # SymsonEffect    = ActualMargin - BaselineMargin
    #                 = Quantity * (AdjustedPrice - VVP_old)
    # =========================
    sy_merged["BaselineRevenue"] = sy_merged["Quantity_window"] * sy_merged["VVP_old"]
    sy_merged["BaselineMargin"]  = sy_merged["BaselineRevenue"] - (sy_merged["Quantity_window"] * sy_merged["CostPerUnit"])
    sy_merged["ActualMargin"]    = (sy_merged["Quantity_window"] * sy_merged["AdjustedPrice"]) - (sy_merged["Quantity_window"] * sy_merged["CostPerUnit"])
    sy_merged["SymsonEffect"]    = sy_merged["ActualMargin"] - sy_merged["BaselineMargin"]
    sy_merged["PriceDelta"]      = sy_merged["AdjustedPrice"] - sy_merged["VVP_old"]

    n_matched       = len(sy_merged)
    n_on_dates      = len(sy_on_dates)
    total_sy_effect = sy_merged["SymsonEffect"].sum()
    n_positive      = (sy_merged["SymsonEffect"] > 0).sum()
    n_negative      = (sy_merged["SymsonEffect"] < 0).sum()

    dates_label  = ", ".join(d.strftime("%d %b %Y") for d in sorted(selected_update_dates))
    window_label = f"{sy_start_date.strftime('%d %b %Y')} - {sy_end_date.strftime('%d %b %Y')}"
    st.markdown(
        f"<p style='color:#414168; font-size:15px;'>Price update dates: <b>{dates_label}</b> "
        f"&nbsp;|&nbsp; Orderlines window: <b>{window_label}</b> "
        f"&nbsp;|&nbsp; Products with price change: <b>{n_on_dates:,}</b> "
        f"&nbsp;|&nbsp; Matched to orderlines: <b>{n_matched:,}</b></p>",
        unsafe_allow_html=True,
    )

    # =========================
    # KPI CARDS
    # =========================
    st.markdown("### Summary")
    sy_c1, sy_c2, sy_c3, sy_c4 = st.columns(4)
    for col_w, label, value in [
        (sy_c1, "Total Symson Effect",        f"€{total_sy_effect:+,.0f}"),
        (sy_c2, "Products analysed",          f"{n_matched:,}"),
        (sy_c3, "Price increased vs baseline",f"{n_positive:,}"),
        (sy_c4, "Price decreased vs baseline",f"{n_negative:,}"),
    ]:
        with col_w:
            st.markdown(f"""
                <div style="background-color:#F9F6F0; padding:16px; border-radius:8px;
                            box-shadow:0 4px 6px rgba(0,0,0,0.08); margin-bottom:12px;
                            height:110px; display:flex; flex-direction:column; justify-content:space-between;">
                    <p style="margin:0; color:#414168; font-size:13px;">{label}</p>
                    <h3 style="margin:4px 0 0 0; color:#12123B;">{value}</h3>
                </div>""", unsafe_allow_html=True)

    with st.expander("How is the Symson Effect calculated?", expanded=False):
        st.markdown("""
        | Step | Formula |
        |---|---|
        | Baseline Revenue | `Quantity x PreviousAdjustedPrice (VVP_old)` |
        | Baseline Margin | `Baseline Revenue - (Quantity x CostPerUnit)` |
        | Actual Margin | `(Quantity x AdjustedPrice) - (Quantity x CostPerUnit)` |
        | Symson Effect | `Actual Margin - Baseline Margin` |
        | | = `Quantity x (AdjustedPrice - VVP_old)` |

        Only products whose price changed on the selected `PriceUpdatedOn` date are included.
        Quantity is taken from orderlines from that date to the selected end date.
        A positive Symson Effect means the new price is higher than the old baseline — margin gained.
        A negative effect means the price was cut — margin given up.
        """)

    # =========================
    # DISTRIBUTION: price increase vs decrease
    # =========================
    st.markdown("### Price Change Direction")

    sy_merged["Direction"] = sy_merged["PriceDelta"].apply(
        lambda v: "Price increased" if v > 0 else ("Price decreased" if v < 0 else "Unchanged"))

    dir_counts = sy_merged["Direction"].value_counts().reset_index()
    dir_counts.columns = ["Direction", "Products"]

    fig_dir = px.bar(dir_counts, x="Direction", y="Products", color="Direction",
                     color_discrete_map={"Price increased": "#3C37FF", "Price decreased": "#FF6F61", "Unchanged": "#C8C8C8"},
                     title="Products by Price Change Direction vs Previous Price",
                     text="Products")
    fig_dir.update_traces(textposition="outside", textfont=dict(color="#FFFFFF", size=11))
    _dark_layout_sy(fig_dir, height=400)
    fig_dir.update_layout(title=dict(font=dict(size=15, family="Arial Black, Arial, sans-serif")), showlegend=False)
    st.plotly_chart(fig_dir, use_container_width=True)

    st.markdown("---")

    # =========================
    # TOP / BOTTOM PRODUCTS
    # =========================
    st.markdown("### Top Products by Symson Effect")

    sy_top_col, sy_n_col = st.columns(2)
    with sy_top_col:
        sy_view = st.selectbox("Show", ["Top gainers (price increased)", "Top laggards (price decreased)"], key="sy_view")
    with sy_n_col:
        sy_top_n = st.selectbox("Show top N", [10, 15, 20, 30], key="sy_top_n")

    if sy_view == "Top gainers (price increased)":
        sy_top      = sy_merged.nlargest(sy_top_n, "SymsonEffect")
        bar_color   = "#3C37FF"
        chart_title = f"Top {sy_top_n} Products — Margin Gained from Price Increase"
    else:
        sy_top      = sy_merged.nsmallest(sy_top_n, "SymsonEffect")
        bar_color   = "#FF6F61"
        chart_title = f"Top {sy_top_n} Products — Margin Lost from Price Decrease"

    fig_sy = px.bar(sy_top.sort_values("SymsonEffect", ascending=True),
                    x="SymsonEffect", y="ProductId", orientation="h",
                    title=chart_title, text="SymsonEffect")
    fig_sy.update_traces(marker_color=bar_color, texttemplate="€%{text:+,.0f}",
                         textposition="outside", textfont=dict(color="#FFFFFF", size=11))
    _dark_layout_sy(fig_sy, height=max(350, sy_top_n * 28))
    fig_sy.update_layout(title=dict(font=dict(size=15, family="Arial Black, Arial, sans-serif")),
                         xaxis=dict(tickprefix="€", tickformat=",.0f"),
                         margin=dict(l=120, r=80, t=60, b=40))
    st.plotly_chart(fig_sy, use_container_width=True)

    st.markdown("---")

    # =========================
    # FULL PRODUCT TABLE
    # =========================
    st.markdown("### Product-Level Detail")

    display_sy_cols = ["ProductId", "PriceUpdatedOn_date", "Quantity_window", "VVP_old", "AdjustedPrice",
                       "PriceDelta", "CostPerUnit", "BaselineMargin", "ActualMargin", "SymsonEffect"]
    display_sy_cols = [c for c in display_sy_cols if c in sy_merged.columns]

    styled_sy = (sy_merged[display_sy_cols]
                 .rename(columns={
                     "PriceUpdatedOn_date": "Price Update Date",
                     "Quantity_window":     "Quantity",
                     "VVP_old":             "Previous Price (€)",
                     "AdjustedPrice":       "New Price (€)",
                     "PriceDelta":          "Price Change (€)",
                     "CostPerUnit":         "Cost/Unit (€)",
                     "BaselineMargin":      "Baseline Margin (€)",
                     "ActualMargin":        "Actual Margin (€)",
                     "SymsonEffect":        "Symson Effect (€)",
                 })
                 .round(2)
                 .sort_values("Symson Effect (€)", ascending=False)
                 .style.background_gradient(subset=["Symson Effect (€)"], cmap="RdYlGn", low=0.2, high=0.8))
    st.dataframe(styled_sy, use_container_width=True)