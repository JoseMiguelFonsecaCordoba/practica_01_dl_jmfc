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
- `informe_ieee.tex`: informe técnico en formato IEEE, listo para Overleaf.

Para preparar la entrega escrita, copia `informe_ieee.tex` en el archivo
`main.tex` de un proyecto vacío de Overleaf y compílalo con pdfLaTeX.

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

## Ejecución completamente contenerizada

Desde la raíz del repositorio, construir el contenedor didáctico:

```bash
docker compose -f docker-compose.transformer.yml build transformer-education
```

Ejecutar la demostración de atención Q/K/V:

```bash
docker compose -f docker-compose.transformer.yml run --rm transformer-education \
  python -m transformer_lab.examples.attention_demo
```

Entrenar el mini-transformer educativo:

```bash
docker compose -f docker-compose.transformer.yml run --rm transformer-education \
  python -m transformer_lab.examples.train_mini_transformer
```

Ejecutar las pruebas del módulo educativo dentro de Docker:

```bash
docker compose -f docker-compose.transformer.yml run --rm transformer-education \
  pytest -q transformer_lab/tests
```

Construir la API y su interfaz:

```bash
docker compose -f docker-compose.transformer.yml build transformer-api
```

Iniciar Qwen mediante vLLM y la GUI/API:

```bash
docker compose -f docker-compose.transformer.yml up -d vllm transformer-api
```

La primera inicialización descargará la imagen de vLLM y los pesos de Qwen.
Comprobar el estado del modelo:

```bash
docker compose -f docker-compose.transformer.yml logs -f vllm
```

Cuando vLLM indique que está listo, abrir `http://localhost:8080`. Verificar
la conexión con:

```bash
curl http://localhost:8080/api/health
```

Finalizar los servicios:

```bash
docker compose -f docker-compose.transformer.yml down
```

No se ejecuta Python, se instalan dependencias ni se inicia un servidor
directamente en el entorno virtual del host. Los ejercicios educativos y la
API/GUI se ejecutan dentro de contenedores. El mini-transformer se ejecuta en
CPU por su tamaño reducido; vLLM reserva la GPU para servir Qwen.
