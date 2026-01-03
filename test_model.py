import joblib
import numpy as np
import os

def test_archivos_existen():
    """Verifica que los archivos críticos del sistema existan"""
    assert os.path.exists('fraud_model.pkl'), "❌ FALTA EL MODELO: fraud_model.pkl no encontrado"
    assert os.path.exists('app.py'), "❌ FALTA LA APP: app.py no encontrado"
    print("✅ Archivos críticos verificados.")

def test_carga_modelo():
    """Verifica que el modelo .pkl sea legible por Scikit-Learn"""
    try:
        model = joblib.load('fraud_model.pkl')
        assert model is not None
        print("✅ Modelo cargado correctamente en memoria.")
    except Exception as e:
        assert False, f"❌ El modelo está corrupto o es incompatible: {str(e)}"

def test_prediccion_logica():
    """Verifica que el modelo responda con 1 o -1 a un input matemático"""
    model = joblib.load('fraud_model.pkl')
    
    # Creamos un vector falso de 29 datos (V1..V28 + Amount)
    datos_prueba = np.random.normal(0, 1, 29).reshape(1, -1)
    
    # El modelo debe devolver 1 (Normal) o -1 (Fraude)
    prediccion = model.predict(datos_prueba)[0]
    
    assert prediccion in [1, -1], f"❌ El modelo devolvió un valor extraño: {prediccion}"
    print(f"✅ Prueba de predicción exitosa. Resultado: {prediccion}")

if __name__ == "__main__":
    test_archivos_existen()
    test_carga_modelo()
    test_prediccion_logica()
    print("\n🎉 TODAS LAS PRUEBAS DEL SISTEMA PASARON EXITOSAMENTE.")