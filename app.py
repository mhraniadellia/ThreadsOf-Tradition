from pathlib import Path
import hashlib
import html
import streamlit as st
import pandas as pd
from PIL import Image
from batik_core import (
    ARTIFACTS, MODEL_NAMES, artifact_status, read_metadata, display_label,
    open_user_image, load_model_file, predict_with_model, build_screen, screen_image, REFERENCE_DIR
)

import art_direction as art

st.set_page_config(page_title="Threads of Tradition • Galeri motif Indonesia",
                   page_icon=Image.open(art.ASSETS / "mark.png"), layout="wide",
                   initial_sidebar_state="collapsed")
page = st.query_params.get("view", "beranda")
if page not in dict(art.NAV):
    page = "beranda"

def render(content):
    st.markdown(content, unsafe_allow_html=True)

missing = artifact_status()
if missing:
    st.error("File hasil training belum lengkap.")
    st.write("Ekstrak Batik15_artifacts.zip dan tempatkan folder artifacts di samping app.py.")
    st.code("\n".join(missing))
    st.stop()

@st.cache_data
def metadata_cache(version):
    return read_metadata()

def artifact_fingerprint():
    return tuple((p.name,p.stat().st_size,p.stat().st_mtime_ns)
                 for p in sorted(ARTIFACTS.iterdir()) if p.is_file())

try:
    fingerprint = artifact_fingerprint()
    summary, classes, comparison, recommended = metadata_cache(fingerprint)
except Exception as e:
    st.error(f"Informasi hasil training belum dapat dibaca: {e}")
    st.stop()

recommend_key = recommended["key"]
recommended_name = MODEL_NAMES[recommend_key]
metrics = comparison.set_index("key")

@st.cache_resource(show_spinner=False)
def get_model(key, mtime):
    return load_model_file(ARTIFACTS / f"{key}.keras")

@st.cache_resource(show_spinner=False)
def get_screen(model_version, reference_version, labels):
    return build_screen(get_model("resnet50", model_version), labels)


def show_file(name, caption=None):
    path = ARTIFACTS / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Visualisasi {name} belum tersedia.")

def show_result(key, result):
    name = MODEL_NAMES[key]
    st.caption(name + (" (rekomendasi)" if key == recommend_key else ""))
    if result["label"] == "Unknown":
        render('<div role="status" class="decision">Unknown<span>Motif belum dikenali</span></div>')
        st.write(result["reason"])
        return
    ranked = result["ranked"]
    label, score = ranked[0]
    region, _, motif = html.escape(display_label(label)).partition(" · ")
    confidence = f"{score:.1%}".replace(".", ",")
    render(f'<div role="status" class="decision">{motif}<span>{region} — skor model {confidence}</span></div>')
    st.write("**5 prediksi teratas**")
    render(art.result_rows(ranked, display_label))
    if result.get("overlay") is not None:
        st.write("**Grad-CAM**")
        st.image(result["overlay"], caption="Area hangat menunjukkan kontribusi pada skor prediksi.",
                 width="stretch")
    elif result.get("explanation_error"):
        st.warning("Prediksi berhasil. Grad-CAM belum tersedia untuk gambar ini.")
        with st.expander("Detail teknis"):
            st.code(result["explanation_error"])

if page == "beranda":
    render(art.theme() + '<div class="home">' + art.navigation(page) +
           art.cover() + art.gallery(classes, display_label) + art.story() +
           art.footer() + '</div>')
    st.stop()

render(art.theme() + art.navigation(page))

if page == "identifikasi":
    render(art.page_heading("Identifikasi motif", "Foto kain dari dekat agar pola batik memenuhi bingkai."))
    ref_version = tuple((f.name, f.stat().st_mtime_ns) for f in sorted(REFERENCE_DIR.glob("*.png")))
    sample = st.query_params.get("contoh", "")
    sample_idx = int(sample) if sample in {str(i) for i in range(len(classes))} else None
    default_input = 2 if sample_idx is not None else (1 if st.query_params.get("kamera") == "1" else 0)
    left,right=st.columns([1.05,1],gap="large")
    with left:
        with st.container(key="studio"):
            mode=st.radio("Sumber gambar",["Unggah foto","Kamera","Katalog"],index=default_input,horizontal=True)
            raw = None
            image = None
            if mode == "Katalog":
                idx = st.selectbox("Pilih contoh motif",range(len(classes)),index=sample_idx or 0,
                                   format_func=lambda i:display_label(classes[i]))
                raw=(art.ASSETS/"contoh"/f"{idx}.png").read_bytes()
                st.caption("Contoh katalog juga dipakai sebagai acuan. Gunakan foto baru untuk pengujian.")
            else:
                uploaded = (st.file_uploader("Pilih foto batik",type=["jpg","jpeg","png","webp"],
                                            accept_multiple_files=False) if mode=="Unggah foto"
                            else st.camera_input("Ambil foto batik"))
                if uploaded is not None:
                    raw=uploaded.getvalue()
            if raw is not None:
                try:
                    image=open_user_image(raw)
                    if mode != "Kamera":
                        preview=image.copy()
                        preview.thumbnail((720,720))
                        st.image(preview,width="stretch")
                except Exception as e:
                    st.warning(f"Gambar tidak dapat dibaca. {e}")
            options=[recommend_key] + [x for x in MODEL_NAMES if x!=recommend_key] + ["both"]
            selected=st.radio("Model prediksi",options=options,horizontal=True,
               format_func=lambda key:"Bandingkan keduanya" if key=="both" else MODEL_NAMES[key]+(" (rekomendasi)" if key==recommend_key else ""))
            with_cam=st.checkbox("Tampilkan Grad-CAM (XAI)",value=True)
            action=st.button("Identifikasi motif",type="primary",width="stretch",disabled=image is None)
    with right:
        with st.container(key="output"):
            
            sig=(hashlib.sha256(raw).hexdigest(),selected,with_cam,fingerprint,ref_version) if raw is not None and image is not None else None
            if action and sig is not None:
                keys=[recommend_key]+[k for k in MODEL_NAMES if k!=recommend_key] if selected=="both" else [selected]
                results={}
                errors={}
                try:
                    with st.spinner("Memeriksa kemiripan dengan 15 motif batik..."):
                        screen = get_screen((ARTIFACTS/"resnet50.keras").stat().st_mtime_ns,
                                            ref_version, tuple(classes))
                        screened = screen_image(screen, image)
                except Exception as e:
                    st.session_state.pop("prediction_bundle", None)
                    st.error("Pemeriksaan motif gagal. Pastikan ResNet50 dan 15 contoh di assets/contoh tersedia.")
                    with st.expander("Detail teknis"):
                        st.code(str(e))
                    st.stop()
                for key in keys:
                    try:
                        with st.spinner(f"Menganalisis gambar dengan {MODEL_NAMES[key]}..."):
                            p=ARTIFACTS/f"{key}.keras"
                            model=get_model(key,p.stat().st_mtime_ns)
                            results[key]=predict_with_model(key,model,screened,classes,with_cam)
                    except Exception as e:
                        errors[key]=str(e)
                st.session_state["prediction_bundle"]=(sig,results,errors)
            cached=st.session_state.get("prediction_bundle")
            if sig is not None and cached and cached[0]==sig:
                _,results,errors=cached
                if results:
                    st.header("Hasil identifikasi")
                    for i,(key,result) in enumerate(results.items()):
                        if i:
                            st.divider()
                        show_result(key,result)
                    if any(r["label"] == "Unknown" for r in results.values()):
                        st.caption("Coba foto ulang dengan cahaya merata atau pilih contoh dari katalog. Aplikasi hanya mengenali 15 motif.")
                    else:
                        st.caption("Skor menunjukkan pilihan model di antara 15 motif. Foto di luar koleksi masih bisa salah dikenali.")
                for key,err in errors.items():
                    st.error(f"{MODEL_NAMES[key]} gagal dijalankan. Periksa versi TensorFlow/Keras dan file model.")
                    with st.expander("Detail teknis"):
                        st.code(err)
            else:
                if image is None:
                    tip = "Pilih foto kain atau coba salah satu contoh di katalog."
                else:
                    tip = "Klik Identifikasi motif untuk melihat hasilnya di sini."
                render(f'<div class="tip"><img alt="Ilustrasi proses membatik" src="{art.data_uri("atelier_craft.webp")}">'
                       f'<h2>Hasil identifikasi</h2><p>{tip}</p></div>')
                st.caption("Jika foto kurang cocok dengan 15 motif, hasilnya Unknown.")

elif page == "evaluasi":
    render(art.page_heading("Perbandingan model", f"{recommended_name} memperoleh F1 makro tertinggi pada data validasi. Berikut hasil kedua model pada 750 foto uji yang sama."))
    for col,key in zip(st.columns(2),[recommend_key]+[k for k in MODEL_NAMES if k!=recommend_key]):
        row=metrics.loc[key]
        accuracy=f"{row['accuracy']:.2%}".replace(".",",")
        f1=f"{row['f1_macro']:.2%}".replace(".",",")
        with col:
            render(f'<section class="summary"><h2>{MODEL_NAMES[key]}</h2>'
                   f'<dl><div><dt>Akurasi</dt><dd>{accuracy}</dd></div>'
                   f'<div><dt>F1 makro</dt><dd>{f1}</dd></div></dl>'
                   f'<small>Epoch terbaik {int(row["best_epoch"])} dari {int(row["epochs_run"])}. '
                   f'Pelatihan berlangsung {round(row["training_seconds"]/60)} menit.</small></section>')
    st.caption("Hasil uji ini mencakup 15 motif sebelum pemeriksaan Unknown. Kemampuan menolak foto di luar kelas belum diukur pada set uji tersendiri.")
    display=comparison[["model","accuracy","precision_macro","recall_macro","f1_macro","validation_f1_macro","parameters","model_size_mb"]].copy()
    display.columns=["Model","Accuracy","Precision macro","Recall macro","F1 macro","F1 validation","Parameter","Model (MB)"]
    for c in ["Accuracy","Precision macro","Recall macro","F1 macro","F1 validation"]:
        display[c]=display[c].map(lambda v:f"{v:.2%}")
    display["Model (MB)"]=display["Model (MB)"].map(lambda v:f"{v:.2f}")
    st.dataframe(display,hide_index=True,width="stretch")
    with st.expander("Grafik perbandingan skor"):
        show_file("model_comparison.png","Skor pada data uji")
    for key in ["cnn","resnet50"]:
        with st.expander(f"Evaluasi {MODEL_NAMES[key]}",expanded=key==recommend_key):
            a,b=st.columns(2)
            with a: show_file(f"{key}_learning_curves.png","Learning curves")
            with b: show_file(f"{key}_confusion.png","Confusion matrix")
            report=ARTIFACTS/f"{key}_report.csv"
            if report.is_file():
                st.dataframe(pd.read_csv(report,index_col=0),width="stretch")
    st.header("Contoh Grad-CAM")
    show_file("gradcam_example.png","Visualisasi tersimpan dari data test")

elif page == "katalog":
    render(art.page_heading("Koleksi motif", "Pilih salah satu dari 15 contoh kain untuk mencoba identifikasi."))
    search,filter_col=st.columns([2,1])
    with search:
        query = st.text_input("Cari motif atau daerah", placeholder="Misalnya Kawung atau Bali").strip().casefold()
    with filter_col:
        regions = sorted({display_label(c).partition(" · ")[0] for c in classes})
        region = st.selectbox("Daerah", ["Semua daerah"]+regions)
    matches = [i for i,c in enumerate(classes)
               if query in display_label(c).casefold()
               and (region=="Semua daerah" or display_label(c).startswith(region+" · "))]
    if matches:
        render(art.gallery(classes,display_label,all_items=True,indices=matches))
    else:
        st.info("Tidak ada motif yang cocok. Coba kata lain atau pilih Semua daerah.")
    st.header("Komposisi dataset")
    class_counts = summary.get("class_counts",{})
    table=pd.DataFrame({"Motif":[display_label(x) for x in classes],
                        "Jumlah citra":[class_counts.get(x,0) for x in classes]})
    with st.expander("Lihat rincian 15 kelas"):
        st.dataframe(table,hide_index=True,width="stretch")
        show_file("class_distribution.png","Sebanyak 500 citra untuk setiap motif")
    splits=summary["split_counts"]
    for col,(key,label) in zip(st.columns(3),[("train","Training"),("validation","Validasi"),("test","Pengujian")]):
        col.metric(label,f"{splits[key]:,}".replace(",","."))
    st.markdown("[Sumber gambar di Indonesia Motif Batik Dataset](https://www.kaggle.com/datasets/ravyardiankusuma/indonesia-motif-batik-dataset)")
else:
    render(art.page_heading("Tentang Threads of Tradition", "Proyek UAP Machine Learning, Program Studi Informatika, Universitas Muhammadiyah Malang."))
    left,right=st.columns([1.15,1],gap="large")
    with left:
        st.image(str(art.ASSETS/"atelier_craft.webp"),width="stretch")
    with right:
        st.header("Dari kain ke prediksi")
        st.write("Kedua model mempelajari 15 motif dari 6.000 gambar latih. Dari total 7.500 gambar, 750 dipakai untuk validasi dan 750 untuk pengujian. Setiap foto diubah menjadi citra RGB berukuran 224 × 224 piksel. Model kemudian menghitung skor untuk tiap motif.")
        st.write("Custom CNN mempelajari ciri motif dari awal. ResNet50 memanfaatkan bobot pralatih ImageNet untuk mengenali pola visual, lalu lapisan klasifikasinya dilatih dengan citra batik.")
        st.header("Kapan hasilnya Unknown?")
        st.write("Untuk kedua model, ResNet50 membandingkan ciri foto dengan satu contoh tiap motif. Jika kemiripan terlalu rendah, contoh lain jauh lebih mirip, atau skor model rendah, aplikasi menampilkan Unknown. Foto nonbatik dan motif di luar katalog masih bisa lolos.")
        st.header("Cara membaca Grad-CAM")
        st.write("Warna hangat menandai bagian gambar yang berkontribusi pada prediksi. Peta ini hanya ditampilkan saat aplikasi menerima prediksi motif.")
        render(art.link("identifikasi","Coba identifikasi"))
    st.caption("Ilustrasi dekoratif dibuat dengan bantuan AI. Foto pada katalog berasal dari contoh dataset batik.")

render(art.footer())
