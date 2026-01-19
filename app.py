import os
import sqlite3
import subprocess
import threading
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from faster_whisper import WhisperModel
import spacy

app = Flask(__name__)

# --- CONFIGURACIÓN Y DIRECTORIOS ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "radio_app.db")
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
os.makedirs(RECORDINGS_DIR, exist_ok=True)

# --- BASE DE DATOS SQLITE ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Tabla de Radios
    cursor.execute('''CREATE TABLE IF NOT EXISTS radios 
                      (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT, url TEXT)''')
    # Tabla de Tareas Programadas
    cursor.execute('''CREATE TABLE IF NOT EXISTS tareas 
                      (id INTEGER PRIMARY KEY AUTOINCREMENT, radio_id INTEGER, 
                       dia_semana TEXT, hora TEXT, duracion INTEGER)''')
    conn.commit()
    conn.close()

init_db()

# --- MOTOR DE IA (Carga una sola vez) ---
# Usamos 'base' por tus 8GB de RAM. 'es_core_news_sm' para rapidez.
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
nlp = spacy.load("es_core_news_sm")

# --- LÓGICA DE GRABACIÓN Y PROCESAMIENTO ---
def procesar_ia(audio_path, radio_nombre):
    """Transcripción, Entidades y Resumen"""
    txt_path = audio_path.replace(".mp3", ".txt")
    segments, _ = whisper_model.transcribe(audio_path, beam_size=5)
    texto_completo = " ".join([s.text for s in segments])
    
    doc = nlp(texto_completo)
    entidades = [f"{ent.text} ({ent.label_})" for ent in doc.ents]
    palabras_clave = [token.text for token in doc if token.is_alpha and not token.is_stop][:20]
    
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"REPORTE DE GRABACIÓN - {radio_nombre}\n")
        f.write(f"FECHA: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"TRANSCRIPCIÓN:\n{texto_completo}\n\n")
        f.write(f"ENTIDADES DETECTADAS:\n{', '.join(entidades)}\n\n")
        f.write(f"PALABRAS CLAVE:\n{', '.join(palabras_clave)}")

def ejecutar_grabacion(url, duracion_min, nombre):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"{nombre.replace(' ', '_')}_{timestamp}.mp3"
    filepath = os.path.join(RECORDINGS_DIR, filename)
    
    # Grabación con FFmpeg (copy no recodifica, ahorra CPU)
    cmd = ["ffmpeg", "-y", "-i", url, "-t", str(duracion_min * 60), "-acodec", "copy", filepath]
    subprocess.run(cmd)
    
    # Lanzar IA en hilo separado
    threading.Thread(target=procesar_ia, args=(filepath, nombre)).start()

# --- SCHEDULER CON PERSISTENCIA ---
job_stores = {'default': SQLAlchemyJobStore(url=f'sqlite:///{DB_PATH}')}
scheduler = BackgroundScheduler(jobstores=job_stores)
scheduler.start()

# --- RUTAS FLASK ---
@app.route('/')
def index():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM radios")
    radios = cursor.fetchall()
    cursor.execute("SELECT t.id, r.nombre, t.dia_semana, t.hora, t.duracion FROM tareas t JOIN radios r ON t.radio_id = r.id")
    tareas = cursor.fetchall()
    conn.close()
    
    archivos = [f for f in os.listdir(RECORDINGS_DIR) if f.endswith(".mp3")]
    return render_template('index.html', radios=radios, tareas=tareas, archivos=archivos)

@app.route('/add_radio', methods=['POST'])
def add_radio():
    nombre = request.form['nombre']
    url = request.form['url']
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO radios (nombre, url) VALUES (?, ?)", (nombre, url))
    conn.commit()
    conn.close()
    return redirect('/')

@app.route('/programar', methods=['POST'])
def programar():
    radio_id = request.form['radio_id']
    dia = request.form['dia'] # 'mon,tue,wed...' o 'date'
    hora = request.form['hora']
    duracion = int(request.form['duracion'])
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT nombre, url FROM radios WHERE id=?", (radio_id,))
    radio = cursor.fetchone()
    
    h, m = hora.split(":")
    # Programación en el Scheduler
    scheduler.add_job(ejecutar_grabacion, 'cron', day_of_week=dia, hour=h, minute=m, 
                      args=[radio[1], duracion, radio[0]])
    
    cursor.execute("INSERT INTO tareas (radio_id, dia_semana, hora, duracion) VALUES (?,?,?,?)",
                   (radio_id, dia, hora, duracion))
    conn.commit()
    conn.close()
    return redirect('/')

@app.route('/descargar/<path:filename>')
def descargar(filename):
    return send_from_directory(RECORDINGS_DIR, filename, as_attachment=True)

@app.route('/borrar/<filename>')
def borrar(filename):
    os.remove(os.path.join(RECORDINGS_DIR, filename))
    # Intentar borrar el txt asociado
    txt = filename.replace(".mp3", ".txt")
    if os.path.exists(os.path.join(RECORDINGS_DIR, txt)):
        os.remove(os.path.join(RECORDINGS_DIR, txt))
    return redirect('/')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
