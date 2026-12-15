"""Profil utama dan eksplorasi pelanggan dari RFM historis."""

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import data as d
from . import ui as u

ACTIONS = {
    0: "Uji penawaran reaktivasi yang relevan dengan riwayat pembelian.",
    1: "Dorong transaksi kedua dengan pengingat dan rekomendasi produk terkait.",
    2: "Pertahankan pembelian berulang melalui program loyalitas dan penawaran yang relevan.",
    3: "Uji paket produk pelengkap untuk meningkatkan frekuensi dan nilai pembelian.",
}
AXES = {
    "Recency": "Recency (hari)",
    "Frequency": "Frequency (invoice)",
    "Monetary": "Monetary (£)",
    "PC1": "Komponen utama 1",
    "PC2": "Komponen utama 2",
}


def profiles(rfm):
    profile = d.load("profiles").sort_values("Cluster")
    if set(profile.Cluster) != set(u.NAMES) or profile.Customer_Count.sum() != len(rfm):
        raise d.DataIssue("Profil dan data anggota tidak cocok dengan empat segmen utama.")
    st.caption(
        "Median RFM tiap segmen · Recency yang lebih kecil berarti pembelian terakhir lebih baru."
    )
    for i, row in enumerate(profile.itertuples(index=False)):
        if i % 2 == 0:
            cols = st.columns(2)
        cid = int(row.Cluster)
        with cols[i % 2], u.panel(f"seg_{cid}"):
            st.html(
                f'<div class="ori"><div class="seg-id"><span class="dot" style="background:{u.SEG_COLORS[cid]}"></span>'
                f"C{cid} &nbsp; · &nbsp; {u.num(row.Customer_Count)} pelanggan &nbsp; · &nbsp; {u.pct(row.Customer_Share_Percent, 2)}</div>"
                f'<div class="seg-title">{u.NAMES[cid]}</div><div class="seg-row">'
                f'<div class="small">Recency<b>{u.num(row.Recency_Median)} hari</b></div>'
                f'<div class="small">Frequency<b>{u.num(row.Frequency_Median)} invoice</b></div>'
                f'<div class="small">Monetary<b>{u.gbp(row.Monetary_Median)}</b></div></div>'
                f'<div class="small">{ACTIONS[cid]}</div></div>'
            )
    u.note(
        "ID cluster hanya label. “Pembeli Satu Kali” merujuk pada median satu invoice. Sebagian anggotanya membeli lebih dari sekali. Nama segmen merupakan interpretasi bisnis tim."
    )
    with u.panel("rfm_share"):
        st.subheader("Pangsa pelanggan dan nilai pembelian")
        by_id = rfm.groupby("Cluster").Monetary.sum()
        p = profile.set_index("Cluster")
        labels = [f"C{i} · {u.NAMES[i]}" for i in p.index]
        fig = go.Figure()
        for metric, vals, color in [
            ("Pelanggan", p.Customer_Share_Percent, u.BLUE),
            ("Monetary", by_id.reindex(p.index) / by_id.sum() * 100, u.TEAL),
        ]:
            fig.add_bar(
                x=vals,
                y=labels,
                orientation="h",
                name=metric,
                marker_color=color,
                hovertemplate="%{y}<br>%{x:.2f}%<extra>" + metric + "</extra>",
            )
        fig.update_xaxes(range=[0, 100], ticksuffix="%")
        fig.update_yaxes(autorange="reversed")
        u.show(fig, 315)
        st.caption(
            f"Penyebut pangsa Monetary adalah {u.gbp(by_id.sum())} dari pelanggan teridentifikasi. Invoice anonim hanya masuk dalam data penjualan dan Apriori."
        )
    with st.expander("Profil lengkap, rata-rata dan median"):
        u.table(profile)
        u.download(profile, "profil_segmen")
    st.caption(
        "Tanggal acuan Recency adalah satu hari setelah transaksi terakhir. Frequency menghitung invoice unik. Monetary menjumlahkan nilai pembelian pelanggan."
    )


def scatter(rfm, label, features, main=False, key="map"):
    projection = st.radio(
        "Tampilan titik", ["PCA 2D", "Pasangan fitur"], horizontal=True, key="projection_" + key
    )
    if projection == "PCA 2D":
        x, y = "PC1", "PC2"
        if main:
            pca = d.load("pca")
            st.caption(
                f"PC1 dan PC2 mencakup {u.pct(100 * pca.Cumulative_Explained_Variance.iloc[1], 2)} variasi. "
                "PCA hanya untuk visualisasi. K-Means memakai tiga fitur RFM setelah log1p dan standardisasi."
            )
    else:
        a, b = st.columns(2)
        x = a.selectbox("Sumbu X", features, key="x_" + key)
        y = b.selectbox("Sumbu Y", [f for f in features if f != x], key="y_" + key)
        st.caption("Sumbu menampilkan nilai RFM asli.")
    fig = go.Figure()
    symbols = ["circle", "diamond", "square", "triangle-up", "cross", "star", "triangle-down", "x"]
    for i, (cid, frame) in enumerate(rfm.groupby(label)):
        name = f"C{cid} · {u.NAMES[cid]}" if main else f"ID {cid}"
        color = u.SEG_COLORS[cid] if main else u.COLORS[i % len(u.COLORS)]
        fig.add_trace(
            go.Scattergl(
                x=frame[x],
                y=frame[y],
                name=name,
                mode="markers",
                customdata=frame["Customer ID"].astype(str).tolist(),
                marker={
                    "size": 6,
                    "opacity": 0.61,
                    "color": color,
                    "symbol": symbols[i % len(symbols)],
                },
                hovertemplate="ID %{customdata}<br>"
                + x
                + " %{x:.2f}<br>"
                + y
                + " %{y:.2f}<extra>"
                + name
                + "</extra>",
            )
        )
    fig.update_layout(dragmode="select")
    fig.update_xaxes(title=AXES[x])
    fig.update_yaxes(title=AXES[y])
    event = u.show(fig, 485, key=f"points_{key}_{x}_{y}", select=True)
    if event and event.selection.points:
        picks = [str(p.get("customdata")) for p in event.selection.points]
        sample = rfm[rfm["Customer ID"].isin(picks)]
        if not sample.empty:
            st.caption(f"Pilihan pada peta · {u.num(len(sample))} pelanggan")
            u.table(sample[["Customer ID", label, *d.FEATURES, "Country"]], 225)
            u.download(sample, "pelanggan_pada_peta")


def explorer(rfm):
    with u.panel("client_lookup"):
        st.subheader("Cari pelanggan")
        a, b = st.columns(2)
        query = a.text_input("Customer ID", placeholder="Misalnya 12347")
        ids = b.multiselect(
            "Segmen",
            sorted(u.NAMES),
            format_func=lambda k: f"C{k} · {u.NAMES[k]}",
            placeholder="Semua segmen",
        )
        countries = st.multiselect(
            "Negara yang paling sering muncul",
            sorted(rfm.Country.unique()),
            placeholder="Semua wilayah",
        )
        view = d.search_rows(rfm, ["Customer ID"], query)
        if ids:
            view = view[view.Cluster.isin(ids)]
        if countries:
            view = view[view.Country.isin(countries)]
        if view.empty:
            st.info("Tidak ada pelanggan yang cocok. Perluas pencarian.")
            return
        view = view.assign(Segmen=view.Cluster.map(u.NAMES))
        st.caption(
            f"{u.num(len(view))} pelanggan · Filter hanya membatasi daftar anggota. RFM memakai seluruh histori."
        )
        u.table(
            view[["Customer ID", "Segmen", *d.FEATURES, "Country", "Cluster"]],
            425,
            {"Monetary": "£%.2f"},
        )
        u.download(view, "daftar_pelanggan")


def insights(rfm):
    with u.panel("rfm_concentration"):
        st.subheader("Konsentrasi nilai pembelian")
        totals = rfm.Monetary.sort_values(ascending=False)
        n = math.ceil(0.1 * len(totals))
        cum = totals.cumsum() / totals.sum() * 100
        u.note(
            f"Sepuluh persen pelanggan teratas ({u.num(n)} orang, dibulatkan ke atas) menyumbang {u.pct(cum.iloc[n - 1], 2)} dari total Monetary pelanggan ber-ID."
        )
        fig = go.Figure(
            go.Scatter(
                x=np.arange(1, len(totals) + 1),
                y=cum,
                mode="lines",
                line_color=u.TEAL,
                hovertemplate="%{x} pelanggan<br>%{y:.2f}% kumulatif<extra></extra>",
            )
        )
        fig.add_vline(x=n, line_dash="dot", line_color=u.BLUE)
        fig.update_xaxes(title="Jumlah pelanggan teratas menurut Monetary")
        fig.update_yaxes(range=[0, 105], ticksuffix="%")
        u.show(fig, 270)
    with u.panel("dist"):
        st.subheader("Distribusi RFM per segmen")
        feature = st.selectbox("Fitur", d.FEATURES, format_func=AXES.get)
        fig = go.Figure()
        for i, frame in rfm.groupby("Cluster"):
            fig.add_box(
                y=frame[feature],
                name=f"C{i}",
                marker_color=u.SEG_COLORS[i],
                boxpoints="outliers",
                marker_size=3,
                boxmean=True,
            )
        fig.update_yaxes(title=AXES[feature])
        fig.update_layout(showlegend=False)
        u.show(fig)
        st.caption(
            "Kotak menunjukkan kuartil dan median. Titik ekstrem tetap ditampilkan. Gunakan zoom untuk melihat nilai yang rapat."
        )
    with u.panel("spearman"):
        st.subheader("Korelasi Spearman")
        corr = rfm[d.FEATURES].corr(method="spearman")
        fig = go.Figure(
            go.Heatmap(
                x=d.FEATURES,
                y=d.FEATURES,
                z=corr.values,
                zmin=-1,
                zmax=1,
                colorscale=[[0, "#DDA8B6"], [0.5, "#F6F9FB"], [1, "#72C7BB"]],
                texttemplate="%{z:.3f}",
                textfont={"color": u.INK, "size": 15},
                xgap=3,
                ygap=3,
                colorbar={"thickness": 10},
                hovertemplate="%{x} × %{y}<br>ρ = %{z:.4f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
        u.show(fig, 265)
        st.caption(
            "Koefisien mengukur arah dan kekuatan hubungan monotonik. Korelasi tidak membuktikan sebab-akibat."
        )


def render():
    rfm = d.load("rfm")
    if set(rfm.Cluster) != set(u.NAMES):
        raise d.DataIssue("Label cluster utama tidak sesuai dengan empat segmen tim.")
    u.header(
        "Segmentasi pelanggan",
        "K = 4 dipilih sementara untuk membedakan kebutuhan bisnis. K = 2 unggul pada metrik internal notebook.",
        f"{u.num(len(rfm))} pelanggan · K-Means",
        "Pelanggan",
    )
    sub = u.navtabs(
        ["Profil segmen", "Peta pelanggan", "Daftar anggota", "Distribusi & korelasi"], "clients"
    )
    with st.sidebar:
        st.caption("Seluruh histori pelanggan ber-ID. Filter transaksi tidak mengubah model.")
        st.button(
            "Uji parameter K-Means", icon=":material/tune:", on_click=u.jump, args=("lab", "Eksperimen")
        )
    if sub == "Profil segmen":
        profiles(rfm)
    elif sub == "Peta pelanggan":
        with u.panel("pca"):
            st.subheader("Peta pelanggan")
            st.caption(
                "Pilih area untuk memeriksa anggota atau gunakan legenda untuk menyembunyikan segmen."
            )
            scatter(rfm, "Cluster", d.FEATURES, True)
    elif sub == "Daftar anggota":
        explorer(rfm)
    else:
        insights(rfm)
