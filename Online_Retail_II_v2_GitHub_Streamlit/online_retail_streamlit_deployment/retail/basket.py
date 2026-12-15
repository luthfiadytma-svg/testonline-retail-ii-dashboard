"""Apriori, eksplorasi aturan dan simulasi keranjang berbasis ekspor tim."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import data as d
from . import ui as u

DEFAULT = (0.5, 30.0, 1.0, None)
ORDER = ["Rekomendasi", "Semua aturan", "Simulasi", "Itemset"]


def reset_rules():
    st.session_state["threshold"] = DEFAULT
    for key in ["ar_a", "ar_s", "ar_c", "ar_l"]:
        st.session_state.pop(key, None)


def filters(rules):
    state = st.session_state
    s, c, l, a = state.setdefault("threshold", DEFAULT)
    options = sorted(rules.antecedents.unique())
    with st.sidebar:
        st.html('<div class="ori eyebrow">Filter aturan</div>')
        with st.form("rule_filter", border=False):
            antecedent = st.selectbox(
                "Produk awal (A)",
                [None, *options],
                index=options.index(a) + 1 if a in options else 0,
                key="ar_a",
                format_func=lambda x: x or "Semua kombinasi",
            )
            support = st.number_input(
                "Support minimum (%)", 0.5, 100.0, s, 0.05, key="ar_s", format="%.2f"
            )
            confidence = st.number_input(
                "Confidence minimum (%)", 30.0, 100.0, c, 1.0, key="ar_c", format="%.1f"
            )
            lift = st.number_input(
                "Lift minimum (×)", 1.0, float(math.ceil(rules.lift.max())), l, 0.5, key="ar_l"
            )
            if st.form_submit_button("Terapkan filter", type="primary", width="stretch"):
                s, c, l, a = support, confidence, lift, antecedent
                state["threshold"] = (s, c, l, a)
        st.button("Atur ulang aturan", icon=":material/refresh:", on_click=reset_rules, width="stretch")
        st.caption("Ambang menyaring aturan hasil tim. Batas awal model tetap berlaku.")
    filtered = d.filter_rules(rules, s / 100, c / 100, l, a)
    st.caption(
        f"{u.num(len(filtered))} dari {u.num(len(rules))} aturan · Support ≥ {u.pct(s, 2)} · "
        f"Confidence ≥ {u.pct(c)} · Lift {'> 1' if l == 1 else '≥ ' + u.num(l, 2)}×"
        + (f" · A = {a}" if a else "")
    )
    return filtered


def rule_card(row, index, basket=False):
    a = row["antecedents"]
    b = row["consequents"]
    add = row["Tambahan"] if basket else b

    def listing(text):
        return "<br>+ ".join(u.esc(item) for item in d.items(text))

    extra = ('<div class="small">Konsekuen lengkap B · ' + listing(b) + "</div>") if add != b else ""
    with u.panel(f"ar_{index}"):
        st.html(
            f'<div class="ori"><div class="rec"><div><div class="eyebrow">Produk awal · A</div>'
            f'<strong>{listing(a)}</strong></div><div class="arr" aria-hidden="true">→</div>'
            f'<div><div class="eyebrow">{"Tambahan usulan" if basket else "Produk pelengkap · B"}</div>'
            f"<strong>{listing(add)}</strong>{extra}</div></div>"
            f'<div class="evidence"><span>Confidence <b>{u.pct(row["confidence"] * 100, 2)}</b></span>'
            f"<span>Support <b>{u.pct(row['support'] * 100, 3)}</b></span>"
            f"<span>Lift <b>{u.num(row['lift'], 2)}×</b></span></div></div>"
        )


def set_basket(values):
    st.session_state["bag"] = list(dict.fromkeys(values))
    st.session_state["bag_input"] = st.session_state["bag"]
    st.session_state["done"] = False


def remember():
    st.session_state["bag"] = st.session_state["bag_input"].copy()
    st.session_state["done"] = False


def simulate(rules, chosen):
    state = st.session_state
    options = sorted(
        {
            piece
            for field in ("antecedents", "consequents")
            for name in rules[field].unique()
            for piece in d.items(name)
        }
    )
    if "bag_input" not in state:
        state["bag_input"] = [v for v in state.get("bag", []) if v in options]
    with u.panel("bag"):
        st.subheader("Simulasi keranjang")
        st.caption(
            "Pilih produk untuk melihat rekomendasi secara langsung. Simulasi tidak membuat pesanan."
        )
        selected = st.multiselect(
            "Produk dalam keranjang",
            options,
            key="bag_input",
            on_change=remember,
            placeholder="Ketik nama atau StockCode",
        )
        with st.container(horizontal=True):
            example = d.items(chosen.iloc[0].antecedents) if not chosen.empty else []
            st.button(
                "Isi contoh",
                on_click=set_basket,
                args=(example,),
                disabled=not example,
                icon=":material/playlist_add:",
            )
            st.button("Kosongkan", on_click=set_basket, args=([],), disabled=not selected)
            if st.button("Selesaikan simulasi", disabled=not selected, type="primary"):
                state["done"] = True
        if state.get("done") and selected:
            st.success("Simulasi selesai. Keranjang ini hanya ada di sesi Anda.")
    if not selected:
        st.info("Coba “Isi contoh” untuk memakai produk awal dari aturan dengan confidence tertinggi.")
        return
    results = d.matches(chosen, selected)
    if results.empty:
        st.info(
            "Tidak ada pelengkap baru yang memenuhi filter. Tambahkan produk awal lain atau longgarkan ambang."
        )
        return
    st.subheader(f"Pelengkap yang cocok · {u.num(len(results))}")
    st.caption(
        "Maksimal lima usulan ditampilkan. Semua produk A harus ada dalam keranjang. Metrik tetap merujuk pada aturan lengkap A → B."
    )
    for i, (_, row) in enumerate(results.head(5).iterrows()):
        rule_card(row, i, True)
        st.button(
            "Tambahkan usulan " + str(i + 1),
            key=f"add_{i}",
            on_click=set_basket,
            args=([*selected, *d.items(row.Tambahan)],),
        )
    u.download(results, "hasil_simulasi", "Unduh semua usulan")


def explore(chosen):
    query = st.text_input("Cari pada kedua sisi aturan", placeholder="Misalnya THYME atau 22916")
    if query:
        chosen = d.search_rows(chosen, ["antecedents", "consequents"], query)
    if chosen.empty:
        st.info("Tidak ada aturan yang cocok dengan pencarian ini.")
        return
    with u.panel("ar_scatter"):
        st.subheader("Sebaran aturan")
        st.caption(
            "Satu titik mewakili satu aturan. Pilih titik atau area grafik untuk memeriksa tabel di bawah."
        )
        fig = go.Figure(
            go.Scattergl(
                x=chosen.support * 100,
                y=chosen.confidence * 100,
                mode="markers",
                marker={
                    "color": chosen.lift,
                    "colorscale": ["#3565A6", "#08756D", "#A25208"],
                    "size": 7,
                    "opacity": 0.72,
                    "colorbar": {"title": "Lift", "thickness": 10},
                },
                customdata=chosen.index.tolist(),
                hovertemplate="Support %{x:.3f}%<br>Confidence %{y:.2f}%<br>Lift %{marker.color:.2f}×<extra></extra>",
            )
        )
        fig.update_layout(dragmode="select")
        fig.update_xaxes(title="Support (%)")
        fig.update_yaxes(title="Confidence (%)")
        event = u.show(fig, 320, key="ar_map_" + str(hash(tuple(chosen.index))), select=True)
        if event and event.selection.points:
            idx = [p.get("customdata") for p in event.selection.points]
            chosen = chosen[chosen.index.isin(idx)]
    st.caption(
        f"{u.num(len(chosen))} aturan · CSV menyimpan support dan confidence sebagai proporsi 0–1."
    )
    view = chosen.rename(
        columns={"antecedents": "Produk awal (A)", "consequents": "Pelengkap (B)"}
    ).copy()
    view[["support", "confidence"]] *= 100
    view.rename(
        columns={"support": "Support (%)", "confidence": "Confidence (%)", "lift": "Lift"}, inplace=True
    )
    u.table(view, 445, {"Support (%)": "%.3f", "Confidence (%)": "%.2f", "Lift": "%.2f"})
    u.download(chosen, "aturan_terfilter", "Unduh aturan yang tampil")


def itemsets():
    sets = d.load("sets").copy()
    sets["Item"] = sets.itemsets.map(lambda x: len(d.items(x)))
    st.caption("Daftar itemset memakai seluruh ekspor Apriori, terpisah dari filter aturan A → B.")
    c1, c2 = st.columns([1, 2])
    size = c1.selectbox("Panjang itemset", [1, 2, 3], index=1)
    query = c2.text_input("Nama atau kode", placeholder="Cari kombinasi produk")
    view = d.search_rows(sets.loc[sets.Item == size], ["itemsets"], query).sort_values(
        "support", ascending=False
    )
    if view.empty:
        st.info("Tidak ada itemset yang cocok.")
        return
    st.caption(f"{u.num(len(view))} kombinasi · Urutan menurut support tertinggi.")
    u.table(
        pd.DataFrame({"Produk": view.itemsets, "Support (%)": view.support * 100}),
        440,
        {"Support (%)": "%.3f"},
    )
    u.download(view, "frequent_itemsets")


def render():
    rules = d.load("rules")
    u.header(
        "Pola belanja bersama",
        "Aturan merangkum produk yang muncul dalam invoice yang sama. Arah panah menyatakan kondisi, tanpa urutan waktu atau sebab-akibat.",
        "Apriori · Seluruh histori",
        "Keranjang",
    )
    sub = u.navtabs(ORDER, "rules")
    if sub == ORDER[3]:
        itemsets()
        return
    chosen = filters(rules)
    if chosen.empty:
        st.warning(
            "Tidak ada aturan yang memenuhi kriteria. Turunkan ambang atau hapus pilihan produk awal."
        )
        st.button("Kembalikan ambang awal", on_click=reset_rules)
        if sub != ORDER[2]:
            return
    if sub == ORDER[0]:
        st.subheader("Tiga rekomendasi teratas")
        st.caption(
            "Diurutkan menurut confidence, lalu lift dan support. Kode produk membedakan nama yang serupa."
        )
        for i, (_, row) in enumerate(chosen.head(3).iterrows()):
            rule_card(row, i)
        first = chosen.iloc[0]
        u.note(
            f"Pada aturan pertama, {u.pct(first.confidence * 100, 2)} invoice yang memuat A juga memuat B. "
            f"Kombinasi lengkap terdapat pada {u.pct(first.support * 100, 3)} dari seluruh invoice produk."
        )
    elif sub == ORDER[1]:
        explore(chosen)
    else:
        simulate(rules, chosen)
    with st.expander("Cara membaca support, confidence, dan lift"):
        st.markdown(
            "**Support** = P(A ∩ B). Penyebutnya 41.356 invoice produk, termasuk 5.016 invoice dengan satu produk unik.\n\n"
            "**Confidence** = P(B | A). Penyebutnya hanya invoice yang memuat semua produk A.\n\n"
            "**Lift** = P(B | A) / P(B). Angka di atas 1 menunjukkan asosiasi positif. "
            "Periksa juga support karena asosiasi kuat dapat terjadi pada produk langka.\n\n"
            "Model tim memakai support ≥ 0,5% (minimal 207 invoice), confidence ≥ 30%, lift > 1 dan panjang itemset maksimal 3. "
            "Baris harga nol dipertahankan. Filter tidak melatih ulang Apriori."
        )
