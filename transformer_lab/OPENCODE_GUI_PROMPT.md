# Encargo para OpenCode: interfaz de Transformer Lab

## Cómo iniciar OpenCode

Desde la raíz del repositorio:

```bash
opencode
```

En OpenCode, selecciona un proveedor/modelo de lenguaje que esté habilitado en
tu cuenta. OpenCode es la herramienta de desarrollo utilizada para generar la
interfaz; no es el servidor de inferencia que se entrega. El modelo de la
aplicación se sirve por separado mediante vLLM.

## Prompt para pegar en OpenCode

```text
Construye una interfaz web sencilla y profesional para el proyecto
Transformer Lab. Trabaja exclusivamente dentro de transformer_lab/gui/ y no
modifiques código Python, Docker, dependencias, carpetas de otras fases ni
ningún archivo fuera de ese directorio.

Requisitos:
- No uses Streamlit ni frameworks similares.
- Usa HTML, CSS y JavaScript nativos, sin proceso de build ni dependencias
  externas.
- La página se servirá desde FastAPI en http://localhost:8080.
- Envía el chat al endpoint POST /api/chat con JSON:
  {
    "messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."}
    ],
    "max_tokens": 256,
    "temperature": 0.2
  }
- La respuesta es JSON con los campos "content" y "model".
- Consulta GET /api/health para mostrar si vLLM está listo; la respuesta
  esperada cuando está disponible incluye status="ok", engine="vLLM" y model.
- Mantén el historial de mensajes en el navegador y envía el historial
  necesario en cada solicitud. No incluyas mensajes vacíos.
- Permite enviar con el botón y con Enter; Shift+Enter debe insertar una
  nueva línea.
- Muestra estados de carga y errores claros; no simules ni inventes respuestas.
- Incluye un botón para limpiar la conversación.
- La interfaz debe estar en español y ser responsive, accesible con teclado,
  con contraste adecuado y sin dependencias de CDN.
- No llames directamente al puerto 8000 desde el navegador. Usa únicamente
  rutas relativas del backend (/api/chat y /api/health).

Entrega index.html, styles.css y app.js dentro de transformer_lab/gui/.
Al finalizar, resume qué archivos creaste y confirma que no cambiaste ningún
archivo fuera de transformer_lab/gui/.
```

## Verificación posterior

Después de que OpenCode termine, revisar los cambios:

```bash
git status --short
```

La interfaz debe estar limitada a:

```text
transformer_lab/gui/index.html
transformer_lab/gui/styles.css
transformer_lab/gui/app.js
```

Luego iniciar los servicios y abrir `http://localhost:8080`. El backend
mantiene la validación y el acceso al modelo; la GUI solo presenta mensajes y
consume sus endpoints.
