import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .data import generate_sample_data, load_model
from .model import train_and_evaluate
from .predict import predict_risk
from .utils import ALL_FEATURES

MODEL_PATH = "credit_score_model.joblib"

app = FastAPI(title="Scoring de Crédito API")

class ClientData(BaseModel):
    edad: int
    ingreso_mensual: float
    deuda_total: float
    antiguedad_laboral_anios: int
    estado_civil: str
    tipo_empleo: str
    educacion: str


@app.on_event("startup")
def startup_event():
    try:
        app.state.model = load_model(MODEL_PATH)
    except FileNotFoundError:
        sample_data = generate_sample_data(100)
        app.state.model, _ = train_and_evaluate(sample_data)


INDEX_HTML = """<!DOCTYPE html>
<html lang=\"es\">
<head>
    <meta charset=\"UTF-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
    <title>Scoring de Crédito</title>
    <style>
        body { font-family: Inter, system-ui, sans-serif; background: linear-gradient(180deg, #f7fafc 0%, #edf2f7 100%); color: #1f2937; margin: 0; min-height: 100vh; }
        main { max-width: 760px; margin: 3rem auto; padding: 2rem; background: #ffffff; border-radius: 24px; box-shadow: 0 24px 80px rgba(15, 23, 42, 0.08); }
        h1 { margin-top: 0; font-size: 2rem; }
        p { line-height: 1.75; }
        .grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); margin-bottom: 1rem; }
        label { display: flex; flex-direction: column; font-weight: 600; gap: 0.5rem; }
        input, select { border: 1px solid #cbd5e1; border-radius: 12px; padding: 0.85rem 1rem; font-size: 0.95rem; background: #f8fafc; }
        button { background: #2563eb; color: white; border: none; border-radius: 12px; padding: 0.95rem 1.5rem; font-size: 1rem; cursor: pointer; transition: background 0.2s ease; }
        button:hover { background: #1d4ed8; }
        .resultado { padding: 1.5rem; border: 1px solid #e2e8f0; border-radius: 16px; margin-top: 1.5rem; background: #f8fafc; }
        .hidden { display: none; }
        .nota { margin-top: 1.5rem; color: #475569; }
        @media (max-width: 640px) { main { margin: 1.5rem; padding: 1.5rem; } }
    </style>
</head>
<body>
    <main>
        <h1>Scoring de Crédito</h1>
        <p>Ingrese los datos del cliente para obtener una probabilidad de aprobación.</p>
        <form id=\"scoring-form\">
            <div class=\"grid\">
                <label>Edad<input name=\"edad\" type=\"number\" min=\"18\" max=\"75\" value=\"30\" required /></label>
                <label>Ingreso mensual<input name=\"ingreso_mensual\" type=\"number\" min=\"0\" step=\"100\" value=\"3200\" required /></label>
                <label>Deuda total<input name=\"deuda_total\" type=\"number\" min=\"0\" step=\"100\" value=\"500\" required /></label>
                <label>Antigüedad laboral (años)<input name=\"antiguedad_laboral_anios\" type=\"number\" min=\"0\" max=\"50\" value=\"3\" required /></label>
                <label>Estado civil<select name=\"estado_civil\" required><option value=\"soltero\">Soltero</option><option value=\"casado\">Casado</option><option value=\"divorciado\">Divorciado</option><option value=\"viudo\">Viudo</option></select></label>
                <label>Tipo de empleo<select name=\"tipo_empleo\" required><option value=\"asalariado\">Asalariado</option><option value=\"independiente\">Independiente</option><option value=\"desempleado\">Desempleado</option></select></label>
                <label>Educación<select name=\"educacion\" required><option value=\"primaria\">Primaria</option><option value=\"secundaria\">Secundaria</option><option value=\"universitario\">Universitario</option><option value=\"posgrado\">Posgrado</option></select></label>
            </div>
            <button type=\"submit\">Calcular scoring</button>
        </form>
        <section id=\"resultado\" class=\"resultado hidden\">
            <h2>Resultado</h2>
            <p><strong>Probabilidad de aprobación:</strong> <span id=\"probabilidad\"></span></p>
            <p><strong>Decisión:</strong> <span id=\"decision\"></span></p>
        </section>
        <section class=\"nota\"><p>Esta es una interfaz de demostración conectada al backend de scoring.</p></section>
    </main>
    <script>
        const form = document.getElementById('scoring-form');
        const resultado = document.getElementById('resultado');
        const probabilidad = document.getElementById('probabilidad');
        const decision = document.getElementById('decision');
        form.addEventListener('submit', async (event) => {
            event.preventDefault();
            resultado.classList.add('hidden');
            const data = Object.fromEntries(new FormData(form).entries());
            const payload = {
                edad: parseInt(data.edad, 10),
                ingreso_mensual: parseFloat(data.ingreso_mensual),
                deuda_total: parseFloat(data.deuda_total),
                antiguedad_laboral_anios: parseInt(data.antiguedad_laboral_anios, 10),
                estado_civil: data.estado_civil,
                tipo_empleo: data.tipo_empleo,
                educacion: data.educacion,
            };
            try {
                const response = await fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
                if (!response.ok) { throw new Error('Error en la respuesta del servidor'); }
                const result = await response.json();
                probabilidad.textContent = `${(result.probabilidad_aprobacion * 100).toFixed(2)} %`;
                decision.textContent = result.decision;
                resultado.classList.remove('hidden');
            } catch (error) {
                alert('No se pudo obtener el resultado. Revisa la consola del navegador.');
                console.error(error);
            }
        });
    </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(content=INDEX_HTML)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(client: ClientData):
    model = app.state.model
    payload = {field: [getattr(client, field)] for field in ALL_FEATURES}
    df = pd.DataFrame(payload)
    result = predict_risk(model, df)
    return result.iloc[0].to_dict()
