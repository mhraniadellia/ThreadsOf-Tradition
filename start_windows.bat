@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Membuat environment Python 3.12 ...
  py -3.12 -m venv .venv || goto :python_error
)
echo Memeriksa dependency ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :install_error
echo Menjalankan Threads of Tradition ...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
exit /b
:python_error
echo Python 3.12 belum tersedia. Instal Python 3.12 64-bit dari python.org, lalu coba lagi.
pause
exit /b 1
:install_error
echo Instalasi dependency gagal. Lihat pesan error di atas.
pause
exit /b 1
