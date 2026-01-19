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

# Diccionario global para rastrear el progreso { 'nombre_archivo': porcentaje }
transcription_progress = {}

# --- LÓGICA DE GRABACIÓN Y PROCESAMIENTO ---
def procesar_ia(audio_path, radio_nombre):

    filename_raw = os.path.basename(audio_path)
    file_id = filename_raw.replace('.', '_').replace(' ', '_')
    
    transcription_progress[file_id] = 1 # Iniciamos rastreo

    txt_path = audio_path.replace(".mp3", ".txt")

    try:
        segments, info = whisper_model.transcribe(audio_path, beam_size=5)
        list_text = [] # Usar lista es más eficiente y seguro que +=
        duration = info.duration

        for segment in segments:
                # Aseguramos que sea string
                texto_segmento = str(segment.text)
                list_text.append(texto_segmento)
                
                # Cálculo de progreso
                if duration > 0:
                    percent = int((segment.end / duration) * 100)
                    transcription_progress[file_id] = min(percent, 99)
                    print(f"Progreso {file_id}: {percent}%")
            
                full_text = "".join(list_text)


                """Transcripción, Entidades y Resumen"""
                
                doc = nlp(full_text)
                entidades = [f"{ent.text} ({ent.label_})" for ent in doc.ents]
                palabras_clave = [token.text for token in doc if token.is_alpha and not token.is_stop][:20]
                
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(f"REPORTE DE GRABACIÓN - {radio_nombre}\n")
                    f.write(f"FECHA: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
                    f.write(f"TRANSCRIPCIÓN:\n{full_text}\n\n")
                    f.write(f"ENTIDADES DETECTADAS:\n{', '.join(entidades)}\n\n")
                    f.write(f"PALABRAS CLAVE:\n{', '.join(palabras_clave)}")

                transcription_progress[file_id] = 100

    except Exception as e:
        print(f"Error en procesar_ia: {e}")
        transcription_progress[file_id] = 0 # Marcar error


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

def obtener_temperatura():
    try:
        # Comando específico para leer la temperatura de la CPU en Raspberry Pi
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp_raw = int(f.read())
            return round(temp_raw / 1000.0, 1)
    except:
        return "N/A"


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
    
# Creamos una lista de diccionarios con la info de cada archivo
    archivos_info = []
    for f in os.listdir(RECORDINGS_DIR):
        if f.endswith(".mp3"):
            txt_file = f.replace(".mp3", ".txt")
            existe_txt = os.path.exists(os.path.join(RECORDINGS_DIR, txt_file))
            archivos_info.append({
                'nombre': f,
                'tiene_txt': existe_txt
            })

    temp = obtener_temperatura()

    return render_template('index.html', radios=radios, tareas=tareas, archivos=archivos_info, temp=temp)

@app.route('/get_progress')
def get_progress():
        """ Ruta para que el navegador pregunte el estado actual """
        return transcription_progress

@app.route('/get_temp')
def get_temp():
    return {"temp": obtener_temperatura()}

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

    # Creamos un ID único para el scheduler (ej: "tarea_15")
    # Primero insertamos en DB para obtener el ID real
    cursor.execute("INSERT INTO tareas (radio_id, dia_semana, hora, duracion) VALUES (?,?,?,?)",
                   (radio_id, dia, hora, duracion))
    tarea_id = cursor.lastrowid
    conn.commit()
    conn.close()

    # Programamos usando el ID de la base de datos como identificador
    scheduler.add_job(
        ejecutar_grabacion, 
        'cron', 
        day_of_week=dia, 
        hour=h, 
        minute=m, 
        id=f"job_{tarea_id}", # ID único para poder borrarlo luego
        args=[radio[1], duracion, radio[0]]
    )
    
    return redirect('/')
    
@app.route('/eliminar_tarea/<int:id>')
def eliminar_tarea(id):
    # 1. Eliminar del Scheduler
    try:
        scheduler.remove_job(f"job_{id}")
    except:
        pass # Por si el job no existe o ya se ejecutó si era de una única vez

    # 2. Eliminar de la Base de Datos
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM tareas WHERE id=?", (id,))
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
