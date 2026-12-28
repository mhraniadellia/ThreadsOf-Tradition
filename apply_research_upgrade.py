"""Apply the two-page upgrade only; preserves other existing application routes."""
from pathlib import Path
import ast
import shutil
import sys
import re

root = Path(__file__).resolve().parent
app = root / "app.py"
part = root / "research_pages.py"
if not app.is_file() or not part.is_file():
    sys.exit("Letakkan research_pages.py dan apply_research_upgrade.py di folder yang berisi app.py.")
src = app.read_text(encoding="utf-8")
if "from research_pages import render_evaluation" in src and "from research_pages import render_about" in src:
    sys.exit("Upgrade sudah dipasang. Jalankan Streamlit saja.")
try:
    tree=ast.parse(src)
    ast.parse(part.read_text(encoding="utf-8"))
except SyntaxError as e:
    sys.exit(f"Syntax error; tidak ada file yang diubah: {e}")
# Match exact top-level route markers in the source read from the provided repository.
evaluation = 'elif page == "evaluasi":'
catalogue = 'elif page == "katalog":'
footer = 'render(art.footer())'
if src.count(evaluation)!=1 or src.count(catalogue)!=1 or src.count(footer)!=1:
    sys.exit("Struktur app.py berbeda. File tidak diubah; gunakan integrasi manual pada PANDUAN.txt.")
i=src.index(evaluation)
j=src.index(catalogue)
k=src.index(footer)
# The last top-level else block corresponds to Tentang only, as in the original app.
m=list(re.finditer(r"(?m)^else:\s*$",src[j:k]))
if len(m)!=1 or not (i<j<k):
    sys.exit("Rute Tentang tidak dapat dipastikan. File tidak diubah.")
about_at=j+m[0].start()
if 'Tentang Threads of Tradition' not in src[about_at:k] or 'if page == "identifikasi":' not in src[:i]:
    sys.exit("Rute tidak cocok dengan versi yang diperiksa. File tidak diubah.")
new_eval='''elif page == "evaluasi":
    from research_pages import render_evaluation
    render_evaluation(art, ARTIFACTS, summary, classes, comparison, recommended, display_label)

'''
new_about='''else:
    from research_pages import render_about
    render_about(art, ARTIFACTS, summary, classes, comparison, recommended, display_label)

'''
new = src[:i]+new_eval+src[j:about_at]+new_about+src[k:]
try:
    ast.parse(new)
except SyntaxError as e:
    sys.exit(f"Patch tidak valid; file tidak diubah: {e}")
backup=root/"app.py.before_research_upgrade"
if backup.exists():
    sys.exit("Cadangan sudah ada. Pindahkan/rename cadangan lebih dulu agar tidak tertimpa.")
shutil.copy2(app,backup)
tmp=root/"app.py.research_upgrade.tmp"
tmp.write_text(new,encoding="utf-8")
tmp.replace(app)
print("Upgrade halaman Evaluasi dan Tentang berhasil dipasang.")
print(f"Cadangan: {backup.name}. Model, artifacts, aset dan rute lain tidak diubah.")
