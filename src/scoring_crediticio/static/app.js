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
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        if (!response.ok) {
            throw new Error('Error en la respuesta del servidor');
        }

        const result = await response.json();
        probabilidad.textContent = `${(result.probabilidad_aprobacion * 100).toFixed(2)} %`;
        decision.textContent = result.decision;
        resultado.classList.remove('hidden');
    } catch (error) {
        alert('No se pudo obtener el resultado. Revisa la consola del navegador.');
        console.error(error);
    }
});
