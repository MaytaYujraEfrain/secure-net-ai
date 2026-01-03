import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import os

# Nombre del archivo que ya tienes (verificamos si existe primero)
csv_file = 'creditcard_lite.csv'

if not os.path.exists(csv_file):
    print(f"❌ ERROR: No encuentro '{csv_file}'.")
    print("   Asegúrate de haber descargado el dataset ligero en el paso anterior.")
    exit()

print(f"✅ Cargando {csv_file}...")
df = pd.read_csv(csv_file)

# Preparamos los datos (V1..V28 + Amount)
# Excluimos 'Time' y 'Class'
features = [c for c in df.columns if c not in ['Class', 'Time']]
X = df[features]

print("🧠 Re-entrenando el modelo (para arreglar versiones)...")
# Usamos n_jobs=-1 para que sea más rápido usando todos los núcleos de tu CPU
model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42, n_jobs=-1)
model.fit(X)

# Sobrescribimos el modelo viejo con este nuevo y limpio
joblib.dump(model, 'fraud_model.pkl')
print("✅ ¡Listo! 'fraud_model.pkl' ha sido actualizado correctamente.")