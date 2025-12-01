# Importar librerías necesarias
import pyodbc
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

conn_str = (
    "Driver={SQL Server};"
    "Server=localhost\\SQLEXPRESS;"
    "Database=SISTEMA_CLINICA;"
    "Trusted_Connection=yes;"
)

model_name = "finiteautomata/beto-sentiment-analysis"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

def analizar_sentimiento(texto):
    inputs = tokenizer(texto, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    pred = torch.argmax(probs, dim=-1).item()
    etiquetas = ["NEGATIVO", "NEUTRO", "POSITIVO"]
    probabilidades = probs.tolist()[0]
    return etiquetas[pred], probabilidades

try:
    
    conn = pyodbc.connect(conn_str)
    
    
    query = "SELECT TOP 1 id, mensaje FROM Pacientes"
    df = pd.read_sql(query, conn)
    
    
    resultados = []
    for index, row in df.iterrows():
        sentimiento, probs = analizar_sentimiento(row['mensaje'])
        resultados.append({
            'id': row['id'],
            'mensaje': row['mensaje'],
            'sentimiento': sentimiento,
            'prob_negativo': probs[0],
            'prob_neutro': probs[1],
            'prob_positivo': probs[2]
        })
    
    
    df_resultados = pd.DataFrame(resultados)
    
    
    cursor = conn.cursor()
    for index, row in df_resultados.iterrows():
        update_query = """
        UPDATE Pacientes 
        SET sentimiento = ?,
            probabilidad_negativo = ?,
            probabilidad_neutro = ?,
            probabilidad_positivo = ?
        WHERE id = ?
        """
        cursor.execute(update_query, 
                      (row['sentimiento'], 
                       row['prob_negativo'],
                       row['prob_neutro'],
                       row['prob_positivo'],
                       row['id']))
    
    conn.commit()
    print("Análisis completado y resultados guardados en la base de datos")
    
    
    print("\nEjemplos de resultados:")
    print(df_resultados.head())

except Exception as e:
    print(f"Error: {str(e)}")

finally:
    if 'conn' in locals():
        conn.close()
