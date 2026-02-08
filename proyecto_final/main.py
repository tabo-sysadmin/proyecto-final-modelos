from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
import pandas as pd
import sqlite3
import uvicorn
import io
import matplotlib
import matplotlib.pyplot as plt
import pickle
from transformers import pipeline

# Configuración para que Matplotlib funcione en servidor sin pantalla
matplotlib.use('Agg')

app = FastAPI()

# --- 1. CONFIGURACIÓN E INICIALIZACIÓN ---
print("Iniciando Sistema de Cine Inteligente...")

# A. CARGAR BASE DE DATOS (CSV -> SQLite)
try:
    
    df = pd.read_csv('peliculas_para_db.csv')
    df.columns = [c.replace(' ', '_').lower() for c in df.columns]
    df.rename(columns={
        'vote_average': 'rating', 
        'release_date': 'date'
    }, inplace=True)
    
    # Creamos la DB en memoria RAM
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    df.to_sql('movies', conn, index=False, if_exists='replace')
    print(f"✅ Base de Datos SQL: {len(df)} películas cargadas en RAM.")
except Exception as e:
    print(f"⚠️ ERROR CRÍTICO: No se pudo cargar 'peliculas_para_db.csv'. Detalles: {e}")
    df = pd.DataFrame()

# B. CARGAR MODELO ML (Predicción de Éxito)
try:
    with open('modelo_cine_multi.pkl', 'rb') as f:
        modelo_ml = pickle.load(f)
    with open('columnas_entrenamiento.pkl', 'rb') as f:
        cols_ml = pickle.load(f)
    print("✅ Modelo de Predicción (Random Forest) cargado.")
except:
    print("⚠️ ADVERTENCIA: No se encontraron los archivos .pkl (modelo_cine_multi.pkl). '/predecir' fallará.")
    modelo_ml = None
    cols_ml = []

# C. CARGAR MODELO TEXT-TO-SQL (Hugging Face)
print("🧠 Cargando Cerebro IA (Text-to-SQL)... Espere un momento.")
try:
    # Modelo T5 ligero para traducir Inglés -> SQL
    sql_pipe = pipeline("text2text-generation", model="mrm8488/t5-base-finetuned-wikiSQL")
    print("✅ IA Cargada Correctamente.")
except Exception as e:
    print(f"❌ Error cargando IA: {e}. Instala torch y transformers.")
    sql_pipe = None

# --- 2. CLASES DE ENTRADA (Pydantic) ---

class PeliculaInput(BaseModel):
    budget: float
    runtime: int
    popularity: float
    vote_average: float
    mes_estreno: int
    generos: List[str]

class Pregunta(BaseModel):
    texto: str 

# --- 3. FUNCIONES AUXILIARES ---

def generar_sql(texto_usuario):
    """Traduce lenguaje natural a SQL usando IA y trucos de reemplazo"""
    # 1. Pre-procesamiento (Prompt Engineering simple)
    # Ayudamos al modelo traduciendo conceptos clave al inglés
    prompt = texto_usuario.lower()
    mapa_traduccion = {
        "presupuesto": "budget", "ingresos": "revenue",
        "nota": "rating", "puntuacion": "rating",
        "titulo": "title", "nombre": "title",
        "popularidad": "popularity",
        "mayor": "highest", "menor": "lowest",
        "donde": "where", "peliculas": "movies"
    }
    for es, en in mapa_traduccion.items():
        prompt = prompt.replace(es, en)
    
    # 2. Inferencia IA
    input_text = f"translate to SQL: {prompt}"
    resultado = sql_pipe(input_text, max_length=60)
    sql_generado = resultado[0]['generated_text']
    
    # 3. Post-procesamiento (Seguridad)
    # El modelo a veces inventa nombres de tablas, forzamos 'movies'
    sql_clean = sql_generado.replace('table', 'movies')
    
    return sql_clean

# --- 4. ENDPOINTS ---

@app.get("/")
def home():
    return {"estado": "online", "rutas": ["/predecir", "/ask-text", "/ask-visual"]}

# --- ENDPOINT 1: PREDICCIÓN (ML Clásico) ---
@app.post("/predecir")
def predecir_exito(data: PeliculaInput):
    if not modelo_ml: return {"error": "Modelo no disponible"}
    
    # Convertir input JSON a DataFrame compatible con el modelo
    input_dict = {col: 0 for col in cols_ml}
    input_dict['budget'] = data.budget
    input_dict['runtime'] = data.runtime
    input_dict['popularity'] = data.popularity
    input_dict['vote_average'] = data.vote_average
    input_dict['mes_estreno'] = data.mes_estreno
    
    for g in data.generos:
        if g in input_dict: input_dict[g] = 1
            
    pred = modelo_ml.predict(pd.DataFrame([input_dict]))[0]
    return {"resultado": "EXITO" if pred == 1 else "FRACASO"}

# --- ENDPOINT 2: PREGUNTA AL EXPERTO (Text -> SQL -> Text) ---
@app.post("/ask-text")
def preguntar_texto(consulta: Pregunta):
    if not sql_pipe: return {"error": "IA no disponible"}
    
    sql = generar_sql(consulta.texto)
    print(f"DEBUG SQL: {sql}") # Ver en consola qué está haciendo
    
    try:
        # Ejecutar SQL
        res_df = pd.read_sql_query(sql, conn)
        
        # Convertir resultado a texto
        if res_df.empty:
            return {"respuesta": "No encontré datos con esa consulta.", "sql": sql}
        
        # Formatear respuesta
        datos = res_df.head(5).to_dict(orient='records')
        return {
            "pregunta": consulta.texto,
            "sql_generado": sql,
            "respuesta_db": datos
        }
    except Exception as e:
        return {"error": str(e), "sql_intentado": sql}

# --- ENDPOINT 3: VISUALIZACIÓN (Text -> SQL -> Gráfico) ---
@app.post("/ask-visual")
def preguntar_grafico(consulta: Pregunta):
    if not sql_pipe: return {"error": "IA no disponible"}
    
    sql = generar_sql(consulta.texto)
    
    try:
        # Ejecutar SQL
        df_grafico = pd.read_sql_query(sql, conn)
        
        if df_grafico.empty:
            return {"error": "Sin datos para graficar"}
            
        # Generar Gráfico
        plt.figure(figsize=(10, 6))
        
        # Lógica automática: Si hay 2 columnas numéricas -> Scatter
        if df_grafico.shape[1] == 2 and pd.api.types.is_numeric_dtype(df_grafico.iloc[:, 1]):
            col_x = df_grafico.columns[0]
            col_y = df_grafico.columns[1]
            plt.scatter(df_grafico[col_x], df_grafico[col_y], alpha=0.6, c='purple')
            plt.xlabel(col_x)
            plt.ylabel(col_y)
            plt.title(f"Relación: {col_x} vs {col_y}")
            plt.grid(True, linestyle='--', alpha=0.5)
            
        # Si hay 1 columna numérica -> Histograma
        elif df_grafico.shape[1] == 1 and pd.api.types.is_numeric_dtype(df_grafico.iloc[:, 0]):
            col = df_grafico.columns[0]
            plt.hist(df_grafico[col], bins=20, color='skyblue', edgecolor='black')
            plt.title(f"Distribución de {col}")
            
        else:
            # Fallback: Gráfico de barras de los primeros 10 resultados
            df_top = df_grafico.head(10)
            plt.bar(df_top.iloc[:, 0].astype(str), df_top.iloc[:, 1], color='orange')
            plt.xticks(rotation=45)
            plt.title("Top Resultados")

        # Guardar en memoria y enviar
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return StreamingResponse(buf, media_type="image/png")
        
    except Exception as e:
        return {"error": str(e), "sql": sql}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
