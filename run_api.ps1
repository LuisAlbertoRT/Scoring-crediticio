# Ejecuta la API de scoring de crédito desde el proyecto

Set-Location -Path "$PSScriptRoot"
$env:PYTHONPATH = 'src'
python -m uvicorn scoring_crediticio.api:app --reload --port 8000
