@echo off
REM ============================================================
REM  Iniciar_asistente.bat -- Lanzador del Asistente Turistico de Jaen
REM ============================================================
REM
REM  Doble clic y arranca. Si el entorno virtual no existe, lo crea
REM  e instala las dependencias antes de lanzar la interfaz.
REM
REM  Sin acentos a proposito: la consola de Windows usa codepage 850
REM  por defecto y los acentos saldrian como simbolos raros.
REM
REM  POR QUE Python 3.10 y no el del sistema:
REM    chromadb 0.4.14 (version obligada, ver requirements.txt) no se
REM    instala en Python 3.11+. Si no hay un 3.10, es mejor parar aqui
REM    con un mensaje claro que crear un entorno que fallara al instalar.
REM
REM  POR QUE el "cd /d" de la primera linea:
REM    varios modulos usan rutas relativas (JSON/..., y load_dotenv()
REM    busca el .env desde el directorio actual). Con doble clic el
REM    directorio actual no es el del proyecto, asi que hay que fijarlo.
REM ============================================================

setlocal
cd /d "%~dp0"

set "VENV=.venv310"
set "PY=%VENV%\Scripts\python.exe"
set "MARCA=%VENV%\.dependencias_ok"

echo.
echo  ==========================================
echo   Asistente Turistico de Jaen
echo  ==========================================
echo.

REM ---------- 1. Entorno virtual ----------
if not exist "%PY%" (
    echo  [1/3] No hay entorno virtual. Creando %VENV% con Python 3.10...
    py -3.10 -m venv "%VENV%"
    if errorlevel 1 (
        echo.
        echo  ERROR: no se ha podido crear el entorno con Python 3.10.
        echo.
        echo         chromadb 0.4.14 NO se instala en Python 3.11 ni superior,
        echo         asi que hace falta el 3.10 concretamente.
        echo         Instalalo desde python.org y vuelve a ejecutar esto.
        goto :fin
    )
    REM Entorno recien creado: la marca de dependencias ya no vale.
    if exist "%MARCA%" del "%MARCA%"
) else (
    echo  [1/3] Entorno virtual encontrado.
)

REM ---------- 2. Dependencias ----------
REM La marca evita reinstalar en cada arranque (son ~734 MB de paquetes).
REM Para forzar la reinstalacion, borra .venv310\.dependencias_ok
if not exist "%MARCA%" (
    echo  [2/3] Instalando dependencias. Esto tarda varios minutos la primera vez...
    echo.
    "%PY%" -m pip install --upgrade pip
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo  ERROR: fallo la instalacion de dependencias.
        echo         Revisa el mensaje de pip que aparece arriba.
        goto :fin
    )
    echo ok > "%MARCA%"
    echo.
    echo  [2/3] Dependencias instaladas.
) else (
    echo  [2/3] Dependencias ya instaladas.
)

REM ---------- 3. Datos y credenciales ----------
REM Ninguna de las dos cosas se puede regenerar con un pip install, asi que
REM se avisa antes de arrancar en vez de dejar que falle por dentro.
set "FALTA="

if not exist ".env" (
    echo.
    echo  AVISO: falta el fichero .env con TOKEN, TOKEN_UJA, URL_ALEMANIA y URL_UJA.
    echo         La aplicacion arrancara, pero no podra responder nada.
    set "FALTA=1"
)

if not exist "chroma_db2" (
    echo.
    echo  AVISO: falta la carpeta chroma_db2 ^(la base vectorial^).
    echo         Se regenera con:  .venv310\Scripts\python.exe embeddings\embeddings.py
    set "FALTA=1"
)

if defined FALTA (
    echo.
    echo  Arrancando de todos modos en 5 segundos...
    timeout /t 5 >nul
)

REM ---------- 4. Arrancar ----------
echo.
echo  [3/3] Arrancando la interfaz. Se abrira el navegador solo.
echo        Deja esta ventana abierta; Ctrl+C aqui para parar.
echo.
"%PY%" -m streamlit run app.py

:fin
echo.
pause
endlocal
