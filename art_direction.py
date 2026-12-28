"""Threads of Tradition. Streamlit markup and local assets."""
import base64
import html
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
NAV = [("beranda","Beranda"),("katalog","Koleksi motif"),("evaluasi","Evaluasi"),
       ("tentang","Tentang"),("identifikasi","Identifikasi")]
BRAND = "Threads of Tradition"


@lru_cache(maxsize=12)
def data_uri(name):
    file = ASSETS / name
    mime = {".webp":"image/webp",".svg":"image/svg+xml",".woff2":"font/woff2"}[file.suffix]
    return f"data:{mime};base64," + base64.b64encode(file.read_bytes()).decode("ascii")


def theme():
    css = (ASSETS / "gallery.css").read_text(encoding="utf-8")
    for key, name in [("NEWS_FONT","fonts/newsreader.woff2"), ("BODY_FONT","fonts/source-sans-3.woff2"),
                      ("MARK_URL","kawung.svg")]:
        css = css.replace(key, data_uri(name))
    return "<style>" + css + "</style>"


def link(view, label, css="action"):
    return f'<a href="?view={html.escape(view)}" target="_self" class="{css}">{html.escape(label)}</a>'


def brand():
    return link("beranda", BRAND, "brand")


def navigation(view):
    items = "".join(
        f'<a href="?view={key}" target="_self"'+(' aria-current="page"' if key==view else '')+f'>{label}</a>'
        for key,label in NAV[:-1])
    active = ' aria-current="page"' if view=="identifikasi" else ''
    return ('<header class="mast">'+brand()+f'<nav aria-label="Menu utama">{items}</nav>'
            f'<a class="camera" href="?view=identifikasi&amp;kamera=1" target="_self" aria-label="Buka kamera" title="Buka kamera"{active}>Buka kamera</a></header>')


def cover():
    return (f"""<section class="cover" style="background-image:url('{data_uri('atelier_panorama.webp')}')"><div>"""
            '<h1>Kenali motif<br>batik Indonesia</h1>'
            '<p>Unggah foto kain atau gunakan kamera untuk mencocokkan polanya dengan 15 motif batik.</p>'
            +link("identifikasi","Identifikasi motif","action light")+'</div></section>')


def tile(index, label):
    # Positions in the original sample montage, excluding axes and labels.
    x=100*(36,482,927,1373,1818)[index%5]/(2250-396)
    y=100*(49,491,932)[index//5]/(1350-395)
    region, _, motif=html.escape(label).partition(" · ")
    return (f'<a class="swatch" aria-label="Coba motif {motif} dari {region}" href="?view=identifikasi&amp;contoh={index}" target="_self">'
            f'<span class="cloth" style="background-position:{x:.3f}% {y:.3f}%"></span>'
            f'<span class="caption">{motif}</span><small>{region}</small></a>')


def gallery(classes, display_label, all_items=False, indices=None):
    selected=(range(15) if indices is None else indices) if all_items else [1,10,4,7,14,12]
    entries="".join(tile(i,display_label(classes[i])) for i in selected)
    title=("" if all_items else '<div class="shelf"><h2>Koleksi motif</h2>'
           +link("katalog","Lihat semua 15 motif","textlink")+'</div>')
    return ('<section class="collection">'+title+
            f"""<div class="samples" style="--sheet:url('{data_uri("motif_catalog.webp")}')">{entries}</div></section>""")


def story():
    return ('<section class="story">'
            f'<img loading="lazy" src="{data_uri("atelier_craft.webp")}" alt="Ilustrasi pembatik menorehkan malam dengan canting">'
            '<div><h2>Bagian kain mana yang dikenali model?</h2>'
            '<p>Pilih contoh Merak dan aktifkan Grad-CAM. Warna hangat pada peta menunjukkan bagian foto yang paling memengaruhi tebakan model.</p>'
            +link("identifikasi&contoh=1","Coba motif Merak","textlink")+'</div></section>')


def footer():
    return ('<footer class="colophon">'+brand()+'<div>Galeri motif batik Indonesia<br>UAP Machine Learning · Universitas Muhammadiyah Malang</div></footer>')


def page_heading(title,desc):
    return f'<section class="heading"><h1>{html.escape(title)}</h1><p>{html.escape(desc)}</p></section>'


def result_rows(ranked, display):
    rows=[]
    for label, score in ranked:
        motif=html.escape(display(label).partition(" · ")[-1])
        percent=f"{score:.1%}".replace(".",",")
        rows.append(f'<li><span>{motif}</span><i aria-hidden="true"><b style="width:{score:.3%}"></b></i><span>{percent}</span></li>')
    return '<ol class="ranks" aria-label="Lima prediksi teratas">'+"".join(rows)+'</ol>'
