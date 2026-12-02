'use strict';

/*
 * Transformer Lab — lógica de la interfaz nativa.
 *
 * - Historial de conversación en el navegador (memoria).
 * - POST /api/chat con { messages, max_tokens, temperature }.
 * - GET /api/health para mostrar si vLLM está listo.
 * - Solo rutas relativas del backend; nunca se llama al puerto 8000.
 * - No se simulan respuestas: lo que se muestra es lo que devuelve el servidor.
 *
 * El panel "Referencia verificada: self-attention" es contenido estático
 * (en el HTML) y NO forma parte de la conversación. Las respuestas del
 * asistente se muestran tal cual las devuelve el modelo: NO se etiquetan
 * ni se filtran como verificadas.
 */

const CHAT_ENDPOINT = '/api/chat';
const HEALTH_ENDPOINT = '/api/health';

const SYSTEM_PROMPT =
  'Eres un tutor de inteligencia artificial y aprendizaje profundo. ' +
  'Responde siempre en español, de forma clara y precisa. ' +
  'En esta aplicación, Transformer se refiere a la arquitectura de redes ' +
  'neuronales para lenguaje, no a transformadores eléctricos.';

const MAX_TOKENS = 256;
const TEMPERATURE = 0.2;
const MAX_MESSAGE_LENGTH = 8000; // límite de contenido del backend
const MAX_MESSAGES = 24; // límite de mensajes del backend (incluido el system)
const HEALTH_INTERVAL_MS = 15000;

const elements = {
  form: document.getElementById('chat-form'),
  input: document.getElementById('mensaje'),
  sendButton: document.getElementById('send-button'),
  clearButton: document.getElementById('clear-button'),
  conversation: document.getElementById('conversation'),
  emptyState: document.getElementById('empty-state'),
  typing: document.getElementById('typing'),
  error: document.getElementById('error'),
  healthStatus: document.getElementById('health-status'),
  status: document.getElementById('status'),
};

/** Historial en el navegador: [{ role: 'user'|'assistant', content }] */
let history = [];
let sending = false;
let healthRequestId = 0;

/* ---------- Utilidades ---------- */

function isNonEmptyString(value) {
  return typeof value === 'string' && value.trim().length > 0;
}

function truncate(text, max) {
  return text.length > max ? text.slice(0, max) : text;
}

/** Anuncia un mensaje a tecnologías de asistencia sin alterar el foco. */
function announce(message) {
  if (!elements.status) return;
  elements.status.textContent = '';
  elements.status.textContent = message;
}

/* ---------- Renderizado (seguro contra XSS: textContent, no innerHTML) ---------- */

function renderMessage(role, content) {
  // Solo dos roles posibles. Las respuestas del modelo nunca se marcan como verificadas.
  const safeRole = role === 'user' ? 'user' : 'assistant';

  const article = document.createElement('article');
  article.className = `message message-${safeRole}`;

  const roleLabel = document.createElement('span');
  roleLabel.className = 'message-role';
  roleLabel.textContent = safeRole === 'user' ? 'Tú' : 'Asistente';

  const body = document.createElement('p');
  body.className = 'message-content';
  body.textContent = content;

  article.append(roleLabel, body);
  elements.conversation.appendChild(article);
  updateEmptyState();
  scrollToBottom();
}

function updateEmptyState() {
  const hasMessages = elements.conversation.querySelector('.message') !== null;
  elements.emptyState.hidden = hasMessages;
}

function scrollToBottom() {
  elements.conversation.scrollTop = elements.conversation.scrollHeight;
}

/* ---------- Estado de la interfaz ---------- */

function showError(message) {
  elements.error.textContent = message;
  elements.error.hidden = false;
}

function clearError() {
  elements.error.textContent = '';
  elements.error.hidden = true;
}

function setLoading(isLoading) {
  sending = isLoading;
  elements.sendButton.disabled = isLoading;
  elements.clearButton.disabled = isLoading;
  elements.typing.hidden = !isLoading;
  elements.conversation.setAttribute('aria-busy', String(isLoading));
}

/* ---------- Salud de vLLM ---------- */

function setHealth(state, text) {
  elements.healthStatus.className = `status status-${state}`;
  elements.healthStatus.dataset.state = state;
  elements.healthStatus.textContent = text;
}

async function checkHealth() {
  const requestId = ++healthRequestId;
  try {
    const response = await fetch(HEALTH_ENDPOINT, {
      cache: 'no-store',
      headers: { Accept: 'application/json' },
    });

    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }

    if (requestId !== healthRequestId) return; // respuesta obsoleta

    if (!response.ok || !data || data.status !== 'ok') {
      const detail = data && typeof data.detail === 'string' ? ` ${data.detail}` : '';
      setHealth('down', `vLLM no está listo.${detail}`);
      return;
    }

    const engine = isNonEmptyString(data.engine) ? data.engine : 'vLLM';
    const model = isNonEmptyString(data.model) ? data.model : null;
    setHealth(
      'ready',
      model ? `${engine} listo · ${model}` : `${engine} listo`,
    );
  } catch {
    if (requestId !== healthRequestId) return;
    setHealth('down', 'vLLM no está listo: no se pudo contactar con el backend.');
  }
}

/* ---------- Construcción de la petición ---------- */

function buildMessages() {
  // Filtra mensajes vacíos y recorta contenido; nunca se envían mensajes vacíos.
  // El filtrado es por vacío, NO por "verificado": las respuestas del modelo no se descartan.
  const clean = history
    .filter(
      (message) =>
        (message.role === 'user' || message.role === 'assistant') &&
        isNonEmptyString(message.content),
    )
    .map((message) => ({
      role: message.role,
      content: truncate(message.content, MAX_MESSAGE_LENGTH),
    }));

  // Deja sitio para el mensaje de sistema y recorta al límite del backend.
  let recent = clean.slice(-(MAX_MESSAGES - 1));
  // La lista recortada no debe empezar por un mensaje del asistente.
  while (recent.length > 0 && recent[0].role !== 'user') {
    recent = recent.slice(1);
  }

  return [{ role: 'system', content: SYSTEM_PROMPT }, ...recent];
}

/* ---------- Extracción de errores del backend ---------- */

async function httpErrorMessage(response) {
  const base = `El servidor respondió con error (HTTP ${response.status}).`;
  let detail = '';
  try {
    const data = await response.json();
    if (data && typeof data.detail === 'string') {
      detail = data.detail;
    } else if (data && Array.isArray(data.detail)) {
      detail = data.detail
        .map((item) => {
          if (typeof item === 'string') return item;
          if (item && typeof item.msg === 'string') return item.msg;
          return JSON.stringify(item);
        })
        .join('; ');
    }
  } catch {
    // respuesta sin JSON
  }
  return detail ? `${base} ${detail}` : base;
}

/* ---------- Envío del mensaje ---------- */

async function sendMessage() {
  if (sending) return;

  clearError();

  const raw = elements.input.value.trim();
  if (raw.length === 0) {
    showError('Escribe un mensaje antes de enviar.');
    elements.input.focus();
    return;
  }

  const text = truncate(raw, MAX_MESSAGE_LENGTH);

  // Mensaje del usuario: se muestra y se guarda en el historial del navegador.
  history.push({ role: 'user', content: text });
  renderMessage('user', text);
  elements.input.value = '';

  setLoading(true);

  try {
    let response;
    try {
      response = await fetch(CHAT_ENDPOINT, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify({
          messages: buildMessages(),
          max_tokens: MAX_TOKENS,
          temperature: TEMPERATURE,
        }),
      });
    } catch {
      throw new Error(
        'No se pudo conectar con el servidor. Comprueba que el backend esté ' +
          'activo e inténtalo de nuevo.',
      );
    }

    if (!response.ok) {
      throw new Error(await httpErrorMessage(response));
    }

    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error('La respuesta del servidor no es JSON válido.');
    }

    if (!data || typeof data.content !== 'string') {
      throw new Error('La respuesta del servidor no tiene el campo "content".');
    }
    if (data.content.trim().length === 0) {
      throw new Error('El asistente devolvió una respuesta vacía.');
    }

    // Respuesta real del modelo (nunca se inventa contenido ni se marca como verificada).
    history.push({ role: 'assistant', content: data.content });
    renderMessage('assistant', data.content);
  } catch (error) {
    const message =
      error instanceof Error && error.message
        ? error.message
        : 'Ocurrió un error inesperado. Inténtalo de nuevo.';
    showError(message);
  } finally {
    setLoading(false);
    elements.input.focus();
  }
}

/* ---------- Limpiar conversación ---------- */

function clearConversation() {
  if (sending) return;
  history = [];
  elements.conversation.querySelectorAll('.message').forEach((node) => node.remove());
  elements.input.value = '';
  clearError();
  updateEmptyState();
  elements.input.focus();
  announce('Conversación limpiada.');
}

/* ---------- Cableado de eventos ---------- */

elements.form.addEventListener('submit', (event) => {
  event.preventDefault();
  sendMessage();
});

// Enter envía; Shift+Enter inserta una nueva línea.
elements.input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    elements.form.requestSubmit();
  }
});

elements.clearButton.addEventListener('click', clearConversation);

/* ---------- Arranque ---------- */

updateEmptyState();
checkHealth();
setInterval(checkHealth, HEALTH_INTERVAL_MS);
