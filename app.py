from flask import Flask, request, render_template
import joblib
import numpy as np
import os
import time 

app = Flask(__name__)

# Cargar Modelo
model_path = 'fraud_model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    model = None

@app.route('/')
def home():
    # CORRECCIÓN: Enviamos variables vacías por defecto para evitar el error "Undefined"
    return render_template('index.html', logs=[], risk=0, result=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Simulamos latencia de red para efecto visual
        time.sleep(1.5) 

        amount = float(request.form['amount'])
        sim_type = request.form['type']

        # 1. SIMULACIÓN DE DATOS (V1-V28)
        if sim_type == 'normal':
            v_features = np.random.normal(0, 1, 28)
        else:
            v_features = np.random.normal(4, 5, 28) 
        
        features = np.append(v_features, amount).reshape(1, -1)
        
        # 2. CÁLCULO DE RIESGO
        raw_score = model.decision_function(features)[0]
        prediction = model.predict(features)[0]

        # Convertir score a porcentaje (0-100%)
        risk_percentage = 0
        if raw_score < 0:
            risk_percentage = min(100, 50 + (abs(raw_score) * 200)) 
        else:
            risk_percentage = max(0, 50 - (raw_score * 100))
        risk_percentage = int(risk_percentage)

        # 3. RESULTADO
        if prediction == -1:
            result_text = "THREAT DETECTED"
            msg = f"ANOMALY CONFIDENCE: {risk_percentage}%"
            css = "fraud"
            bar_color = "bg-danger"
        else:
            result_text = "TRANSACTION CLEARED"
            msg = f"VALIDATION SCORE: {risk_percentage}% (SAFE)"
            css = "safe"
            bar_color = "bg-success"

        # Logs técnicos estilo Hacker
        tech_log = [
            f"INITIATING ISOLATION FOREST KERNEL...",
            f"VECTORIZING INPUT AMOUNT: ${amount}",
            f"DECRYPTING V1-V28 FEATURE SET... OK",
            f"COMPUTING ANOMALY SCORE: {raw_score:.4f}",
            f"RISK HEURISTICS: {risk_percentage}%",
            f"FINAL VERDICT: {'BLOCK' if prediction == -1 else 'AUTHORIZE'}"
        ]

        return render_template('index.html', 
                             result=result_text, 
                             message=msg, 
                             css_class=css,
                             logs=tech_log,
                             risk=risk_percentage,
                             bar_color=bar_color)

    except Exception as e:
        # En caso de error, devolvemos una página segura
        return render_template('index.html', 
                             result="SYSTEM FAILURE", 
                             message=str(e), 
                             css_class="fraud", 
                             logs=[f"CRITICAL ERROR: {str(e)}"],
                             risk=0,
                             bar_color="bg-danger")

if __name__ == '__main__':
    app.run(debug=True)