"""Small Altair chart helpers: one palette, thin marks, hover tooltips, and a table view beside every chart."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

# Reference palette (validated default): categorical slots in fixed order; blue is the sequential hue.
SERIES = ["#257de0", "#f47230", "#00b894"]          # at most three series in any chart
SEQ = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
GRAY = "#9c9c9c"
TEXT = "#8a8a8a"   # mid-gray label ink: readable on light and dark Streamlit themes


def _show(chart, df, key, height=None):
    st.altair_chart(chart.properties(height=height or 260), width="stretch")
    with st.expander("Table view", expanded=False):
        st.dataframe(df, width="stretch", hide_index=True, key=f"tbl-{key}")


def bars(df, x, y, key, title=None, fmt=",.0f", sort="-x", height=None, x_title=None, domain=None):
    """Horizontal bars, one series: magnitude per category."""
    xs = alt.X(f"{x}:Q", title=x_title or x, scale=alt.Scale(domain=domain) if domain else alt.Undefined)
    base = alt.Chart(df, title=title or "")
    chart = base.mark_bar(color=SERIES[0], cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=xs, y=alt.Y(f"{y}:N", sort=sort, title=None),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt)])
    labels = base.mark_text(align="left", dx=4, fontSize=11, color=TEXT).encode(
        x=f"{x}:Q", y=alt.Y(f"{y}:N", sort=sort), text=alt.Text(f"{x}:Q", format=fmt))
    _show(chart + labels, df, key, height or max(140, 26 * len(df)))


def grouped_bars(df, x, y, color, key, title=None, fmt=".2f", domain=None, height=None):
    """Up to three series side by side, legend plus tooltips."""
    order = list(dict.fromkeys(df[color]))[:3]
    chart = alt.Chart(df, title=title or "").mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{x}:Q", title=x, scale=alt.Scale(domain=domain) if domain else alt.Undefined),
        y=alt.Y(f"{y}:N", title=None, sort=None), yOffset=alt.YOffset(f"{color}:N", sort=order),
        color=alt.Color(f"{color}:N", scale=alt.Scale(domain=order, range=SERIES[:len(order)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{color}:N"), alt.Tooltip(f"{x}:Q", format=fmt)])
    n = df[y].nunique()
    _show(chart, df, key, height or max(160, 22 * n * len(order) + 40))


def scatter(df, x, y, color, label, key, title=None, x_fmt="$.3f", y_fmt=".3f", x_title=None, y_title=None):
    """Accuracy against cost: each point a configuration, at most three colour groups, direct labels."""
    order = list(dict.fromkeys(df[color]))[:3]
    base = alt.Chart(df, title=title or "")
    pts = base.mark_circle(size=140, opacity=1, stroke="white", strokeWidth=2).encode(
        x=alt.X(f"{x}:Q", title=x_title or x, axis=alt.Axis(format=x_fmt), scale=alt.Scale(zero=True)),
        y=alt.Y(f"{y}:Q", title=y_title or y, axis=alt.Axis(format=y_fmt), scale=alt.Scale(zero=False)),
        color=alt.Color(f"{color}:N", scale=alt.Scale(domain=order, range=SERIES[:len(order)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{x}:Q", format=x_fmt), alt.Tooltip(f"{y}:Q", format=y_fmt)])
    layers = pts
    pos = df["label_pos"] if "label_pos" in df else pd.Series(["above"] * len(df), index=df.index)
    for where, dy in (("above", -12), ("below", 14)):
        part = df[pos == where]
        if len(part):
            layers = layers + alt.Chart(part).mark_text(align="left", dx=8, dy=dy, fontSize=11, color=TEXT).encode(
                x=f"{x}:Q", y=f"{y}:Q", text=f"{label}:N")
    _show(layers, df, key, 300)


def heatmap(df, x, y, value, key, title=None, sort=None):
    """Confusion matrix: sequential blue, counts written in each cell."""
    base = alt.Chart(df, title=title or "")
    cells = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=2).encode(
        x=alt.X(f"{x}:N", sort=sort, title=x, axis=alt.Axis(labelAngle=-40)),
        y=alt.Y(f"{y}:N", sort=sort, title=y),
        color=alt.Color(f"{value}:Q", scale=alt.Scale(range=SEQ), legend=None),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{value}:Q")])
    text = base.mark_text(fontSize=11).encode(
        x=alt.X(f"{x}:N", sort=sort), y=alt.Y(f"{y}:N", sort=sort), text=f"{value}:Q",
        color=alt.condition(alt.datum[value] > df[value].max() / 2, alt.value("white"), alt.value("#191919")))
    _show(cells + text, df, key, 420)


def columns_hist(df, x, y, key, title=None, x_title=None, rule=None, rule_label=None):
    """Vertical columns for a distribution, with an optional reference line (e.g. the 7-day window)."""
    base = alt.Chart(df, title=title or "")
    chart = base.mark_bar(color=SERIES[0], cornerRadiusEnd=4).encode(
        x=alt.X(f"{x}:O", title=x_title or x, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=y), tooltip=[alt.Tooltip(f"{x}:O"), alt.Tooltip(f"{y}:Q")])
    if rule is not None:
        r = alt.Chart(pd.DataFrame({x: [rule], "label": [rule_label or ""]}))
        chart = chart + r.mark_rule(color="#191919", strokeDash=[4, 3]).encode(x=f"{x}:O") + \
            r.mark_text(align="left", dx=4, dy=-110, fontSize=11, color=TEXT).encode(x=f"{x}:O", text="label:N")
    _show(chart, df, key, 240)
