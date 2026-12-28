"""Research dashboard for Threads of Tradition; reads the original artifacts only."""
from pathlib import Path
from html import escape
import math

import altair as alt
import pandas as pd
import streamlit as st

INK = "#3c2b23"
BRONZE = "#a86c36"
GREEN = "#547568"
PAPER = "#f8f1e5"
MUTED = "#75675a"
MODEL_COLORS = ["#a86c36", "#547568"]
METRICS = {
    "accuracy": "Akurasi",
    "precision_macro": "Precision makro",
    "recall_macro": "Recall makro",
    "f1_macro": "F1 makro",
}

CSS = """
<style>
.r-intro{padding:24px 26px;background:#f8f1e5;border:1px solid #ded0bd;
border-left:5px solid #a86c36;border-radius:6px;margin:6px 0 17px;color:#3c2b23}
.r-intro h3,.r-kpi h3,.r-step h3{margin:0 0 7px;color:#3c2b23;line-height:1.15}
.r-intro p,.r-step p,.r-kpi p{margin:0;color:#67584c;line-height:1.5}
.r-kpi{background:#fcf8f0;border:1px solid #dfd3bf;border-top:4px solid #a86c36;
border-radius:8px;padding:17px 19px;min-height:157px;height:100%;color:#3c2b23}
.r-kpi .r-number{font-family:Newsreader,Georgia,serif;display:block;font-size:clamp(26px,3vw,42px);
font-weight:600;line-height:1.1;margin:6px 0;color:#3c2b23;letter-spacing:-.02em}
.r-kpi small,.r-step small{color:#75675a;font-size:13px}
.r-inset{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0 22px}
.r-step{background:#fcf8f0;border:1px solid #ded0bd;border-radius:8px;padding:18px;position:relative;color:#3c2b23}
.r-step small{display:block;font-weight:bold;color:#936031;letter-spacing:.05em;margin-bottom:8px}
.r-step strong{color:#3c2b23}
.r-step p{font-size:15px}
.r-model{border:1px solid #ded0bd;background:#fcf8f0;border-radius:8px;padding:20px 22px;height:100%;color:#3c2b23}
.r-model h3{margin:0 0 8px;color:#3c2b23}.r-model p{color:#67584c;line-height:1.5}
.r-model dl{margin:14px 0 0}.r-model dl div{display:flex;justify-content:space-between;gap:12px;border-top:1px solid #e6dacc;padding:8px 0}
.r-model dt{color:#67584c}.r-model dd{margin:0;color:#3c2b23;font-weight:bold;text-align:right}
.r-label{display:inline-block;font-size:12px;font-weight:bold;padding:3px 8px;border-radius:4px;background:#e7ddd0;color:#59432c;margin-bottom:8px}
.r-flow{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:12px 0 24px}
@media(max-width:800px){.r-inset,.r-flow{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:500px){.r-inset,.r-flow{grid-template-columns:1fr}.r-kpi{min-height:0}}
</style>
"""


def _render(markup):
    st.markdown(markup, unsafe_allow_html=True)


def _e(value):
    return escape(str(value), quote=True)


def _num(value):
    return f"{int(value):,}".replace(",", ".")


def _pct(value):
    return f"{float(value):.2%}".replace(".", ",")


def _decimal(value):
    return f"{float(value):.2f}".replace(".", ",")


def _csv(artifacts, filename, **kwargs):
    path = Path(artifacts) / filename
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _image(artifacts, name, caption):
    path = Path(artifacts) / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Visualisasi {name} tidak tersedia.")


def _model_color():
    return alt.Scale(domain=["Custom CNN", "ResNet50"], range=MODEL_COLORS)


def _style(chart):
    return (chart.configure_view(stroke=None)
            .configure_axis(labelColor=INK, titleColor=INK, gridColor="#e8dfd1",
                            labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=INK, titleColor=INK, labelFontSize=12)
            .configure_title(color=INK, fontSize=15)
            .configure(background="transparent"))


def _chart(chart):
    st.altair_chart(_style(chart), use_container_width=True, theme=None)


def _card(label, value, desc, accent=BRONZE):
    _render(f'<section class="r-kpi" style="border-top-color:{accent}">'
            f'<h3>{_e(label)}</h3><span class="r-number">{_e(value)}</span>'
            f'<p>{_e(desc)}</p></section>')


def _steps(items, small=False):
    blocks = "".join(
        f'<article class="r-step"><small>{_e(i)}</small><h3>{_e(title)}</h3>'
        f'<p>{_e(desc)}</p></article>'
        for i, title, desc in items
    )
    _render('<div class="' + ("r-inset" if small else "r-flow") + '">' + blocks + '</div>')


def _model_cards(comparison, recommended_key):
    for col, (_, row) in zip(st.columns(2), comparison.iterrows()):
        with col:
            recommended = row["key"] == recommended_key
            color = GREEN if recommended else BRONZE
            badge = '<span class="r-label">Pilihan berdasarkan validasi</span>' if recommended else '<span class="r-label">Model pembanding</span>'
            _render(
                f'<section class="r-model" style="border-top:4px solid {color}">{badge}'
                f'<h3>{_e(row["model"])}</h3>'
                f'<p>Epoch terbaik: {_num(row["best_epoch"])} dari {_num(row["epochs_run"])} epoch yang dijalankan.</p>'
                '<dl>'
                f'<div><dt>F1 makro validasi</dt><dd>{_pct(row["validation_f1_macro"])}</dd></div>'
                f'<div><dt>Akurasi uji</dt><dd>{_pct(row["accuracy"])}</dd></div>'
                f'<div><dt>F1 makro uji</dt><dd>{_pct(row["f1_macro"])}</dd></div>'
                f'<div><dt>Parameter</dt><dd>{_num(row["parameters"])}</dd></div>'
                f'<div><dt>Ukuran model</dt><dd>{_decimal(row["model_size_mb"])} MB</dd></div>'
                f'<div><dt>Waktu pelatihan</dt><dd>{_decimal(row["training_seconds"]/60)} menit</dd></div>'
                '</dl></section>'
            )


def _comparison_chart(comparison):
    long = (comparison[["model", *METRICS]].melt(id_vars="model", var_name="metric", value_name="score"))
    long["metric"] = long["metric"].map(METRICS)
    long["percent"] = long["score"].map(lambda x: f"{x:.2%}")
    order = list(METRICS.values())
    base = alt.Chart(long).encode(
        x=alt.X("metric:N", title=None, sort=order, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        xOffset=alt.XOffset("model:N", sort=["Custom CNN", "ResNet50"]),
        y=alt.Y("score:Q", title="Skor pada data uji", scale=alt.Scale(domain=[0,1.09]),
                axis=alt.Axis(format=".0%", values=[0,.2,.4,.6,.8,1])),
        color=alt.Color("model:N", scale=_model_color(), title="Model"),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("metric:N", title="Metrik"),
                 alt.Tooltip("score:Q", title="Skor", format=".2%")],
    )
    _chart((base.mark_bar(cornerRadiusTopLeft=3,cornerRadiusTopRight=3) +
            base.mark_text(dy=-9, fontWeight="bold", fontSize=11).encode(text="percent:N"))
           .properties(height=320))


def _comparison_table(comparison):
    cols = ["model", *METRICS, "validation_f1_macro", "parameters", "model_size_mb", "training_seconds"]
    table = comparison[cols].copy()
    for c in [*METRICS, "validation_f1_macro"]:
        table[c] *= 100
    table["training_seconds"] /= 60
    config = {"model":st.column_config.TextColumn("Model", width="medium")}
    config.update({c:st.column_config.ProgressColumn(label, min_value=0, max_value=100,
                                                    format="%.2f%%", width="medium")
                   for c,label in {**METRICS,"validation_f1_macro":"F1 validasi"}.items()})
    config.update({
        "parameters":st.column_config.NumberColumn("Parameter", format="localized"),
        "model_size_mb":st.column_config.NumberColumn("Ukuran (MB)", format="%.2f"),
        "training_seconds":st.column_config.NumberColumn("Training (menit)", format="%.2f"),
    })
    st.dataframe(table, column_config=config, hide_index=True, width="stretch")
    st.download_button("Unduh perbandingan (CSV)", data=comparison.to_csv(index=False).encode("utf-8"),
                       file_name="comparison.csv", mime="text/csv", key="research_comparison_download")


def _history(artifacts, key, best_epoch):
    history = _csv(artifacts, f"{key}_history.csv")
    required = {"epoch", "accuracy", "val_accuracy", "loss", "val_loss"}
    if history is None or not required.issubset(history.columns):
        _image(artifacts, f"{key}_learning_curves.png", "Learning curves dari eksperimen")
        return
    columns = st.columns(2)
    for col, fields, title, pct in [(columns[0],("accuracy","val_accuracy"),"Akurasi",True),
                                      (columns[1],("loss","val_loss"),"Loss",False)]:
        with col:
            st.markdown(f"**{title} selama training**")
            long = history[["epoch",*fields]].melt(id_vars="epoch",var_name="series",value_name="value")
            long["series"] = long["series"].map({fields[0]:"Training", fields[1]:"Validasi"})
            y = alt.Y("value:Q",title=title,axis=alt.Axis(format=".0%" if pct else ".2f"),
                      scale=alt.Scale(domain=[0,1]) if pct else alt.Scale(zero=True))
            lines = alt.Chart(long).mark_line(point=True,strokeWidth=2.4).encode(
                x=alt.X("epoch:Q",title="Epoch",axis=alt.Axis(tickMinStep=1,format="d")),
                y=y, color=alt.Color("series:N",title="Subset",
                                     scale=alt.Scale(domain=["Training","Validasi"],range=MODEL_COLORS)),
                tooltip=[alt.Tooltip("epoch:Q",title="Epoch",format="d"),
                         alt.Tooltip("series:N",title="Subset"),
                         alt.Tooltip("value:Q",title=title,format=".2%" if pct else ".4f")])
            rule = alt.Chart(pd.DataFrame({"epoch":[best_epoch]})).mark_rule(
                color=MUTED,strokeDash=[5,4]).encode(x="epoch:Q",
                tooltip=[alt.Tooltip("epoch:Q",title="Epoch terbaik",format="d")])
            _chart((lines+rule).properties(height=245))
    st.caption(f"Garis putus-putus menunjukkan epoch terbaik yang dicatat pada hasil eksperimen: {best_epoch}. "
               "Kurva training dan validasi dipakai untuk memahami proses belajar, bukan menggantikan hasil uji.")


def _label(display_label, raw):
    return str(display_label(raw)).split(" · ")[-1]


def _matrix(artifacts,key,display_label):
    df = _csv(artifacts,f"{key}_confusion.csv",index_col=0)
    if df is None or df.empty or df.shape[0]!=df.shape[1]:
        _image(artifacts,f"{key}_confusion.png","Confusion matrix asli")
        return
    df = df.apply(pd.to_numeric,errors="coerce")
    if df.isna().any().any():
        _image(artifacts,f"{key}_confusion.png","Confusion matrix asli")
        return
    mode = st.radio("Tampilan matriks",["Jumlah citra","Persentase per kelas aktual"],
                    horizontal=True,key=f"research_matrix_{key}")
    is_normalized = mode != "Jumlah citra"
    rowlabels = [_label(display_label,x) for x in df.index]
    collabels = [_label(display_label,x) for x in df.columns]
    rows=[]
    for i,(actual,row) in enumerate(df.iterrows()):
        total = row.sum()
        for j,(pred,count) in enumerate(row.items()):
            ratio = float(count/total) if total else 0.
            rows.append({"aktual":rowlabels[i],"prediksi":collabels[j],
                         "count":int(count),"ratio":ratio,
                         "value":ratio if is_normalized else float(count),
                         "label":f"{ratio:.0%}" if is_normalized else str(int(count)),
                         "match":actual==pred})
    cells=pd.DataFrame(rows)
    vmax=max(float(cells["value"].max()),1e-6)
    cells["text_color"]=cells["value"].map(lambda n:"#fffdf9" if n>vmax*.55 else INK)
    base=alt.Chart(cells).encode(
        x=alt.X("prediksi:N",title="Motif prediksi",sort=collabels,
                axis=alt.Axis(labelAngle=-50,labelLimit=140)),
        y=alt.Y("aktual:N",title="Motif aktual",sort=rowlabels,
                axis=alt.Axis(labelLimit=140)),
        tooltip=[alt.Tooltip("aktual:N",title="Motif aktual"),
                 alt.Tooltip("prediksi:N",title="Motif prediksi"),
                 alt.Tooltip("count:Q",title="Jumlah citra",format="d"),
                 alt.Tooltip("ratio:Q",title="% dari kelas aktual",format=".2%")])
    rect=base.mark_rect(stroke="#fffaf1",strokeWidth=.7).encode(
        color=alt.Color("value:Q",title="Proporsi" if is_normalized else "Jumlah",
                        scale=alt.Scale(domain=[0,1 if is_normalized else vmax],range=["#f7ede0","#c29b68","#64432e"]),
                        legend=alt.Legend(format=".0%" if is_normalized else "d")))
    labels=base.mark_text(fontSize=10).encode(text="label:N",
                                              color=alt.Color("text_color:N",scale=None,legend=None))
    _chart((rect+labels).properties(height=470))
    correct=int(cells.loc[cells["match"],"count"].sum())
    n=int(cells["count"].sum())
    a,b,c=st.columns(3)
    a.metric("Benar",_num(correct))
    b.metric("Salah",_num(n-correct))
    c.metric("Total citra uji",_num(n))
    errors=cells.loc[(~cells["match"]) & (cells["count"]>0)].nlargest(5,"count")
    if not errors.empty:
        st.markdown("**Kesalahan klasifikasi yang paling sering terjadi**")
        st.dataframe(errors[["aktual","prediksi","count","ratio"]].rename(
            columns={"aktual":"Motif aktual","prediksi":"Terprediksi sebagai","count":"Jumlah citra","ratio":"Proporsi"}),
            hide_index=True, width="stretch",
            column_config={"Proporsi":st.column_config.NumberColumn("Proporsi kelas",format="percent")})
    st.caption("Diagonal berisi prediksi benar. Sel di luar diagonal menunjukkan motif yang tertukar.")


def _class_report(artifacts,key,classes,display_label):
    original = _csv(artifacts,f"{key}_report.csv",index_col=0)
    required={"precision","recall","f1-score","support"}
    if original is None or not required.issubset(original.columns):
        st.info("Classification report CSV belum tersedia.")
        return
    report=original.loc[original.index.isin(classes)].copy()
    if report.empty:
        st.dataframe(original,width="stretch")
        return
    report.insert(0,"Motif",[display_label(x) for x in report.index])
    report["support"]=report["support"].astype(int)
    lowest=report["f1-score"].idxmin()
    highest=report["f1-score"].idxmax()
    st.caption(f"F1 terendah: {display_label(lowest)} ({_pct(report.loc[lowest,'f1-score'])}). "
               f"F1 tertinggi: {display_label(highest)} ({_pct(report.loc[highest,'f1-score'])}).")
    metric=st.selectbox("Metrik per motif", ["f1-score","precision","recall"],
                        format_func=lambda v:{"f1-score":"F1-score","precision":"Precision","recall":"Recall"}[v],
                        key=f"research_class_metric_{key}")
    score=report.sort_values(metric,ascending=True).copy()
    score["label"] = score[metric].map(lambda x:f"{x:.1%}")
    bar=alt.Chart(score).encode(
        y=alt.Y("Motif:N",sort=alt.SortField(field=metric,order="descending"),title=None,
                axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{metric}:Q",title="Skor per motif",
                scale=alt.Scale(domain=[0,1.1]),axis=alt.Axis(format=".0%",values=[0,.25,.5,.75,1])),
        tooltip=[alt.Tooltip("Motif:N"),alt.Tooltip(f"{metric}:Q",title="Skor",format=".2%"),
                 alt.Tooltip("support:Q",title="Jumlah citra uji",format="d")])
    _chart((bar.mark_bar(color=GREEN if key=="resnet50" else BRONZE,cornerRadiusEnd=4)+
            bar.mark_text(align="left",dx=5,fontSize=11,color=INK).encode(text="label:N"))
           .properties(height=380))
    query=st.text_input("Cari motif",placeholder="Misalnya Kawung",key=f"research_report_search_{key}")
    table=report.loc[report["Motif"].str.contains(query.strip(),case=False,regex=False)].copy()
    for field in ("precision","recall","f1-score"):
        table[field]*=100
    st.dataframe(table,hide_index=True,width="stretch",column_config={
        "Motif":st.column_config.TextColumn("Motif",width="medium"),
        "precision":st.column_config.ProgressColumn("Precision",min_value=0,max_value=100,format="%.2f%%"),
        "recall":st.column_config.ProgressColumn("Recall",min_value=0,max_value=100,format="%.2f%%"),
        "f1-score":st.column_config.ProgressColumn("F1-score",min_value=0,max_value=100,format="%.2f%%"),
        "support":st.column_config.NumberColumn("Support",format="%d")})
    summaries=original.loc[original.index.isin(["accuracy","macro avg","weighted avg"])]
    if not summaries.empty:
        with st.expander("Ringkasan rata-rata dari report asli"):
            st.dataframe(summaries.style.format(precision=4),width="stretch")
    st.download_button("Unduh report (CSV)",data=original.to_csv().encode("utf-8"),
                       file_name=f"{key}_report.csv",mime="text/csv",key=f"research_report_dl_{key}")


def render_evaluation(art, artifacts, summary, classes, comparison, recommended, display_label):
    _render(CSS)
    comparison = comparison.copy()
    recommendation_key = recommended["key"]
    ordered = pd.concat([comparison[comparison["key"]==recommendation_key],
                         comparison[comparison["key"]!=recommendation_key]],ignore_index=True)
    winner=ordered.iloc[0]
    other=ordered.iloc[1] if len(ordered)>1 else None
    test=summary["split_counts"]["test"]
    _render(art.page_heading("Evaluasi model", "Hasil eksperimen terukur dari dua arsitektur klasifikasi motif batik Indonesia."))
    _render(f'<div class="r-intro"><h3>{_e(winner["model"])} — rekomendasi penelitian</h3>'
            f'<p>Model dipilih menurut F1 makro pada data validasi ({_pct(winner["validation_f1_macro"])}). '
            f'Kinerja di bawah diukur pada {_num(test)} foto uji yang sama, terpisah dari data pelatihan dan validasi.</p></div>')
    cols=st.columns(4)
    with cols[0]: _card("Akurasi uji",_pct(winner["accuracy"]),f"{winner['model']} · total prediksi benar",GREEN)
    with cols[1]: _card("F1 makro uji",_pct(winner["f1_macro"]),"Rata-rata F1 antar motif",GREEN)
    with cols[2]: _card("Data pengujian",_num(test),f"{len(classes)} motif batik")
    with cols[3]:
        if other is not None:
            delta=(winner["accuracy"]-other["accuracy"])*100
            _card("Selisih akurasi",f"{delta:+.2f}".replace(".",",")+" pp",f"vs {other['model']}")
        else: _card("Model diuji",_num(len(ordered)),"Arsitektur")
    tabs=st.tabs(["Perbandingan model","Proses pelatihan","Analisis kesalahan","Explainable AI"])
    with tabs[0]:
        st.subheader("Perbandingan performa pada test set")
        _comparison_chart(comparison)
        _comparison_table(comparison)
        st.subheader("Performa dan efisiensi")
        _model_cards(ordered,recommendation_key)
        if other is not None:
            if winner["f1_macro"] >= other["f1_macro"]:
                d=(winner["f1_macro"]-other["f1_macro"])*100
                st.markdown(f"**Interpretasi:** {winner['model']} juga unggul pada F1 makro data uji "
                            f"sebesar {d:.2f} poin persentase dibanding {other['model']}. "
                            "Perhatikan pula ukuran model, jumlah parameter, dan waktu training sebagai pertimbangan efisiensi.")
            else:
                st.markdown("**Interpretasi:** model rekomendasi dipilih dari validasi; hasil test tidak digunakan untuk memilih ulang model.")
        with st.expander("Apa arti setiap metrik?"):
            st.markdown("- **Akurasi:** proporsi seluruh foto yang diprediksi benar.\n"
                        "- **Precision makro:** rata-rata precision tiap motif, yaitu ketepatan ketika model memprediksi motif tersebut.\n"
                        "- **Recall makro:** rata-rata kemampuan menemukan foto dari setiap motif.\n"
                        "- **F1 makro:** rata-rata harmonic mean precision dan recall setiap motif. Semua motif berbobot sama.\n"
                        "- **F1 validasi:** dasar pemilihan rekomendasi terpisah dari hasil uji.")
    with tabs[1]:
        st.subheader("Learning curves")
        key=st.radio("Pilih model",ordered["key"].tolist(),format_func=lambda x:comparison.set_index("key").loc[x,"model"],
                     horizontal=True,key="research_history_model")
        _history(artifacts,key,int(comparison.set_index("key").loc[key,"best_epoch"]))
    with tabs[2]:
        st.subheader("Confusion matrix dan performa per motif")
        key=st.radio("Pilih model",ordered["key"].tolist(),format_func=lambda x:comparison.set_index("key").loc[x,"model"],
                     horizontal=True,key="research_error_model")
        _matrix(artifacts,key,display_label)
        st.subheader("Classification report")
        _class_report(artifacts,key,classes,display_label)
    with tabs[3]:
        st.subheader("Area gambar yang berkontribusi pada prediksi")
        _image(artifacts,"gradcam_example.png","Contoh Grad-CAM yang tersimpan dari eksperimen data uji")
        st.write("Grad-CAM menyorot bagian citra yang memengaruhi skor prediksi. Area berwarna hangat menunjukkan kontribusi lebih besar. "
                 "Visualisasi ini membantu interpretasi dan bukan bukti bahwa prediksi pasti benar.")
        _render(art.link("identifikasi","Coba Grad-CAM pada foto batik"))
    st.warning("Evaluasi ini hanya mengukur klasifikasi 15 kelas sebelum penyaringan Unknown. "
               "Kemampuan menolak foto nonbatik atau motif di luar katalog belum diukur dengan set uji terpisah.")
    st.caption("Sumber: comparison.csv, history.csv, confusion.csv, report.csv dan visualisasi di folder artifacts. "
               "Grafik membaca hasil eksperimen tanpa melakukan training ulang.")


def _split_chart(summary):
    split=summary["split_counts"]
    names={"train":"Training","validation":"Validasi","test":"Test"}
    data=pd.DataFrame([{"subset":names[k],"count":int(split[k])}
                       for k in names])
    data["percent"]=data["count"]/data["count"].sum()
    data["label"]=data.apply(lambda r:f"{_num(r['count'])} ({r['percent']:.0%})",axis=1)
    bar=alt.Chart(data).encode(
        y=alt.Y("subset:N",title=None,sort=list(names.values())),
        x=alt.X("count:Q",title="Jumlah citra",scale=alt.Scale(domain=[0,float(data["count"].max())*1.22])),
        color=alt.Color("subset:N",legend=None,scale=alt.Scale(domain=list(names.values()),range=[BRONZE,GREEN,"#827365"])),
        tooltip=[alt.Tooltip("subset:N",title="Subset"),alt.Tooltip("count:Q",title="Citra",format=",d"),
                 alt.Tooltip("percent:Q",title="Proporsi",format=".0%")])
    _chart((bar.mark_bar(cornerRadiusEnd=4,size=27)+
            bar.mark_text(align="left",dx=7,color=INK,fontSize=12).encode(text="label:N"))
           .properties(height=145))


def _distribution(summary,artifacts,classes,display_label):
    before=_csv(artifacts,"class_distribution_before_sampling.csv")
    counts=summary.get("class_counts",{})
    if before is not None and {"label","unik_valid"}.issubset(before.columns):
        before=before.set_index("label")
        rows=[{"motif":display_label(c),"sebelum":int(before.loc[c,"unik_valid"]),
               "sesudah":int(counts[c])}
              for c in classes if c in before.index and c in counts]
        if rows:
            df=pd.DataFrame(rows)
            mode=st.radio("Distribusi kelas",["Sesudah sampling","Sebelum sampling (unik dan valid)"],
                          horizontal=True,key="research_distribution")
            field="sesudah" if mode=="Sesudah sampling" else "sebelum"
            base=alt.Chart(df).encode(y=alt.Y("motif:N",title=None,sort="-x",axis=alt.Axis(labelLimit=260)),
                                      x=alt.X(f"{field}:Q",title="Jumlah citra",scale=alt.Scale(zero=True)),
                                      tooltip=[alt.Tooltip("motif:N",title="Motif"),alt.Tooltip(f"{field}:Q",title="Jumlah",format=",d")])
            _chart(base.mark_bar(color=BRONZE if field=="sesudah" else GREEN,cornerRadiusEnd=4).properties(height=365))
            st.caption("Grafik sebelum sampling berasal dari kolom unik_valid pada artefak distribusi 15 kelas terpilih.")
            return
    df=pd.DataFrame([{"motif":display_label(c),"jumlah":int(counts[c])} for c in classes if c in counts])
    if not df.empty:
        _chart(alt.Chart(df).mark_bar(color=BRONZE).encode(y=alt.Y("motif:N",title=None),
               x=alt.X("jumlah:Q",title="Jumlah citra"),tooltip=["motif:N","jumlah:Q"]).properties(height=365))


def render_about(art, artifacts, summary, classes, comparison, recommended, display_label):
    _render(CSS)
    _render(art.page_heading("Tentang penelitian", "Threads of Tradition — klasifikasi 15 motif batik Indonesia menggunakan deep learning."))
    left,right=st.columns([1.16,1],gap="large")
    with left:
        _render('<div class="r-intro"><h3>Studi kasus: identifikasi motif batik</h3>'
                '<p>Motif batik memiliki kemiripan pola, warna dan ornamen sehingga pengenalan dari foto dapat menjadi sulit. '
                'Proyek UAP Machine Learning ini membandingkan Custom CNN dan ResNet50 untuk memprediksi motif dari citra kain '
                'serta menyajikan hasil eksperimennya dalam aplikasi web.</p></div>')
        st.markdown("**Tujuan penelitian**")
        st.write("Mengukur kemampuan dua arsitektur mengenali 15 motif batik, membandingkan performa dan efisiensi model, "
                 "serta menyediakan demonstrasi klasifikasi citra dan interpretasi prediksi melalui Grad-CAM.")
    with right:
        st.image(str(art.ASSETS/"atelier_craft.webp"),width="stretch",caption="Ilustrasi proses membatik")
    split=summary["split_counts"]; total=sum(split.values())
    dims=summary.get("image_size",[224,224])
    for col,label,value,desc in zip(st.columns(4),
        ["Citra eksperimen","Motif batik","Ukuran citra","Arsitektur"],
        [_num(total),_num(len(classes)),f"{dims[0]} × {dims[1]}",_num(len(comparison))],
        ["Hasil sampling akhir","Kelas yang dikenali","Input RGB (piksel)","Custom CNN dan ResNet50"]):
        with col: _card(label,value,desc)

    st.header("Alur penelitian")
    st.caption("Dari pengumpulan dataset hingga penerapan model pada website.")
    files=summary.get("files_found"); candidates=summary.get("usable_candidate_images")
    steps=[
        ("01 · Dataset","Pengumpulan citra",f"Indonesia Motif Batik Dataset dari Kaggle. {_num(files) if files is not None else 'Seluruh'} file ditemukan."),
        ("02 · Kurasi","Pemeriksaan kualitas",f"Pemeriksaan citra, duplikat, dan konflik label. {_num(candidates) if candidates is not None else 'Data valid'} kandidat digunakan sebelum sampling."),
        ("03 · Sampling","Pemilihan kelas",f"{len(classes)} motif digunakan dengan total {_num(total)} citra agar kelas seimbang."),
        ("04 · Split","Pemisahan dataset",f"{_num(split['train'])} train, {_num(split['validation'])} validasi, {_num(split['test'])} test. Subset uji digunakan untuk evaluasi."),
        ("05 · Input","Preprocessing",f"Ubah foto menjadi RGB {dims[0]} × {dims[1]} piksel, input 0–255; preprocessing utama berada dalam model."),
        ("06 · Training","Dua arsitektur","Custom CNN belajar dari awal. ResNet50 memanfaatkan model pralatih ImageNet melalui transfer learning."),
        ("07 · Evaluasi","Seleksi dan pengujian","Rekomendasi dipilih menurut F1 makro validasi. Akurasi, precision, recall, F1, dan confusion matrix diukur pada test."),
        ("08 · Deployment","Aplikasi Streamlit","Pengguna mengunggah foto, kamera, atau contoh; model memprediksi motif dan menampilkan Grad-CAM pada hasil diterima."),
    ]
    _steps(steps)
    st.header("Dataset dan pembagian data")
    with st.container():
        a,b=st.columns(2,gap="large")
        with a:
            st.subheader("Kurasi dataset")
            rows=[
                ("File sumber ditemukan",summary.get("files_found")),
                ("File dipindai",summary.get("files_scanned")),
                ("Citra tidak valid",summary.get("invalid_images")),
                ("Duplikat",summary.get("duplicate_files")),
                ("Citra unik konflik label dihapus",summary.get("conflicting_unique_images_removed")),
                ("Kandidat yang dapat digunakan",summary.get("usable_candidate_images")),
                ("Citra dipilih untuk eksperimen",total)]
            df=pd.DataFrame([{"Tahap":name,"Jumlah":int(n)} for name,n in rows if n is not None])
            st.dataframe(df,hide_index=True,width="stretch",column_config={
                "Jumlah":st.column_config.NumberColumn("Jumlah citra/file",format="localized")})
            st.caption("Jumlah keseluruhan file sumber berbeda dari jumlah citra yang dipilih untuk eksperimen.")
            st.markdown("[Sumber dataset: Indonesia Motif Batik Dataset (Kaggle)](https://www.kaggle.com/datasets/ravyardiankusuma/indonesia-motif-batik-dataset)")
        with b:
            st.subheader("Train / validation / test")
            _split_chart(summary)
            st.markdown("**Training:** belajar pola. **Validasi:** memantau performa dan memilih model. "
                        "**Test:** mengukur performa akhir pada data yang terpisah.")
            st.caption(f"Seed pembagian data yang dicatat: {summary.get('seed','tidak tersedia')}.")
    with st.expander("Lihat komposisi data 15 motif",expanded=True):
        _distribution(summary,artifacts,classes,display_label)

    st.header("Model dan konfigurasi eksperimen")
    a,b=st.columns(2,gap="large")
    with a:
        _render('<div class="r-model"><h3>Custom CNN</h3><p>Model dasar yang mempelajari fitur citra secara langsung dari data batik. '
                'Lapisan konvolusi mengekstraksi pola visual, lalu lapisan klasifikasi menghasilkan skor untuk 15 kelas.</p>'
                '<p><strong>Peran:</strong> pembanding arsitektur yang dilatih dari awal.</p></div>')
    with b:
        _render('<div class="r-model"><h3>ResNet50</h3><p>Arsitektur residual yang menggunakan bobot pralatih ImageNet '
                'untuk memperoleh representasi visual, dengan bagian klasifikasi disesuaikan untuk 15 motif batik.</p>'
                '<p><strong>Peran:</strong> transfer learning untuk membandingkan efektivitas fitur pralatih.</p></div>')
    info=[("Epoch maksimum",summary.get("epochs_max")),("Batch size",summary.get("batch_size")),
          ("Learning rate awal",summary.get("learning_rate")),("Seed",summary.get("seed"))]
    st.dataframe(pd.DataFrame([{"Konfigurasi":label,"Nilai":str(value)} for label,value in info if value is not None]),
                 hide_index=True,width="stretch")
    st.caption("Konfigurasi mengikuti dataset_summary.json; jumlah epoch aktual dan ukuran tiap model dapat dilihat di Evaluasi.")
    _model_cards(comparison,recommended["key"])
    _render(art.link("evaluasi","Lihat evaluasi lengkap"))

    st.header("Alur kerja aplikasi")
    _steps([
        ("01","Input gambar","Foto dari unggahan, kamera, atau katalog. Katalog digunakan sebagai contoh demo, bukan pengujian independen."),
        ("02","Persiapan citra","Foto diproses menjadi RGB berukuran 224 × 224. ResNet50 juga mengekstraksi fitur untuk pemeriksaan kemiripan."),
        ("03","Prediksi & pemeriksaan","Model terpilih menghitung skor 15 motif; hasil disaring berdasarkan kemiripan dengan contoh acuan dan confidence."),
        ("04","Hasil identifikasi","Jika diterima, tampilkan motif, confidence, lima skor teratas dan Grad-CAM opsional. Jika ditolak, tampilkan Unknown."),
    ],small=True)
    with st.expander("Batasan sistem dan cara kerja Unknown",expanded=True):
        st.write("Kedua model hanya memiliki 15 keluaran. Penyaringan menggunakan fitur ResNet50 berdimensi 2.048 "
                 "dan satu contoh per kelas. Unknown ditampilkan jika kemiripan kandidat kurang dari 0,45, "
                 "jika contoh lain lebih mirip dengan selisih lebih dari 0,20, atau jika skor kandidat di bawah 50% untuk CNN "
                 "dan 60% untuk ResNet50.")
        st.write("Ambang tersebut merupakan nilai awal demo, belum dikalibrasi atau diuji untuk pengenalan kelas terbuka. "
                 "Batik yang benar dapat ditolak dan citra di luar kelas dapat diterima. Confidence adalah skor softmax di antara 15 kelas, "
                 "bukan jaminan bahwa hasil benar. Grad-CAM membantu interpretasi, tidak memastikan prediksi benar.")
    _render(art.link("identifikasi","Coba identifikasi motif"))
    st.caption("UAP Machine Learning · Program Studi Informatika · Universitas Muhammadiyah Malang. "
               "Foto katalog berasal dari contoh dataset; ilustrasi dekoratif dibuat dengan bantuan AI.")
