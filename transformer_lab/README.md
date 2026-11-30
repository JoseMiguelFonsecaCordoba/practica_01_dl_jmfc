# Transformer Lab

Fase de la práctica de transformadores, aislada del forecasting y la detección
de objetos existentes en el repositorio.

## Componentes

- `attention.py`: atención escalada con proyecciones Q, K y V.
- `mini_transformer.py`: mini-transformer causal para predicción de siguiente
  token.
- `examples/attention_demo.py`: demostración numérica de Q/K/V.
- `examples/train_mini_transformer.py`: entrenamiento didáctico con una frase
  pequeña.
- `api/app.py`: API que comunica la GUI con el servidor OpenAI-compatible de
  vLLM.
- `gui/`: interfaz web que se generará usando OpenCode.

OpenCode se usa como agente de desarrollo de la GUI. No forma parte de la
arquitectura de inferencia. La aplicación final utiliza HTML/CSS/JavaScript
nativos y FastAPI, sin Streamlit.

## Limitación de hardware

La máquina objetivo tiene una NVIDIA GeForce GTX 1650 Ti con 4 GB de VRAM.
vLLM requiere capacidad de cómputo NVIDIA 7.5 o superior; la tarjeta cumple
esa familia, pero la memoria disponible es limitada. Por ello la configuración
inicial restringe el modelo a Qwen2.5-0.5B-Instruct, precisión FP16, longitud
máxima de contexto de 1024 tokens, una secuencia simultánea y uso de memoria
GPU limitado. La viabilidad final debe comprobarse en la propia instalación
de Docker/WSL.

## Servicios

- vLLM: `http://localhost:8000` (API interna OpenAI-compatible).
- FastAPI y GUI: `http://localhost:8080`.
- Documentación del backend: `http://localhost:8080/docs`.

La primera descarga requiere conexión a Internet y almacena el modelo en
`transformer_lab/model-cache/`, que está excluido de Git.
