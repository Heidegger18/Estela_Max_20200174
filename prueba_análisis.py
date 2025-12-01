from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


model_name = "finiteautomata/beto-sentiment-analysis"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

comentarios = [
    "La atención fue excelente, muy amables todos.",
    "Esperé más de una hora para que me atiendan, muy mal servicio.",
    "Todo estuvo bien, pero el doctor parecía apurado.",
]


for texto in comentarios:
    inputs = tokenizer(texto, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    pred = torch.argmax(probs, dim=-1).item()
    etiquetas = ["NEGATIVO", "NEUTRO", "POSITIVO"]
    print(f"Comentario: {texto}")
    print(f"→ Sentimiento: {etiquetas[pred]} | Probabilidades: {probs.tolist()[0]}")
    print("-" * 60)
