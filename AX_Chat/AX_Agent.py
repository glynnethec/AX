# -*- coding: utf-8 -*-
"""
AX_Agent.py
Agente conversacional de Interfaz de Usuario.
Arquitectura Multi-Agente Zero-Waste: Orquestador Router -> Loader -> Memory -> LLM Respondedor.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from typing import Dict, Generator, List, Optional

import requests
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_groq import ChatGroq

import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from AX_Chat.Router_Agent import route_intent
from AX_Chat.Context_Loader import load_context
from AX_Chat.Memory_Agent import summarize_old_history

load_dotenv(os.path.join(parent_dir, '.env'))

NVIDIA_AX_CHAT_API_KEY = os.getenv("NVIDIA_AX_CHAT_API_KEY")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_CHAT_MODEL = os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
NVIDIA_TIMEOUT_SECONDS = int(os.getenv("NVIDIA_AX_CHAT_TIMEOUT", "25"))

GROQ_API_KEY = os.getenv("GROQ_RESPONDER_API_KEY") or os.getenv("GROQ_API_KEY")
PRIMARY_MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = "openai/gpt-oss-20b"

llm = ChatGroq(
    temperature=0.45,
    model_name=PRIMARY_MODEL,
    groq_api_key=GROQ_API_KEY
)

fallback_llm = ChatGroq(
    temperature=0.45,
    model_name=FALLBACK_MODEL,
    groq_api_key=GROQ_API_KEY
)

DEFAULT_SYSTEM_PROMPT = (
    "Eres Ax, el Asesor Estratégico y Guía de Plataforma de GLYNNE S.A.S. y AX GLYNNE. "
    "Responde de forma clara, profesional y directa sin repetir información ya dada en el historial."
)

FAST_GREETINGS = {
    "hola", "hola!", "buenas", "buenos dias", "buenos días", "buenas tardes", "buenas noches",
    "hi", "hello", "hey", "gracias", "muchas gracias", "thanks", "thank you", "ok", "vale", "listo"
}


def _format_recent_context(history: List[BaseMessage], limit: int = 4) -> str:
    """Formatea los últimos mensajes para dar contexto al Router."""
    if len(history) <= 1:
        return ""
    snippet = history[-(limit + 1):-1]
    lines = []
    for msg in snippet:
        msg_type = getattr(msg, "type", "")
        role = "Usuario" if msg_type in ["human", "user"] else "Ax"
        lines.append(f"{role}: {str(msg.content)[:240]}")
    return "\n".join(lines)


def _messages_to_openai_dicts(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    """Convierte mensajes de LangChain al formato estándar OpenAI/NVIDIA NIM."""
    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
    }
    formatted: List[Dict[str, str]] = []
    for msg in messages:
        msg_type = getattr(msg, "type", "user")
        role = role_map.get(msg_type, "user")
        formatted.append({"role": role, "content": str(msg.content)})
    return formatted


def _should_enable_thinking(user_msg: str) -> bool:
    """Activa thinking solo en consultas complejas de arquitectura o estrategia."""
    text = (user_msg or "").lower()
    if len(text) < 45:
        return False
    deep_signals = (
        "arquitectura", "architecture", "diseña", "design", "compara", "compare",
        "estrategia", "strategy", "pipeline", "harness", "implementa", "implement",
        "migrar", "migrate", "seguridad", "security", "por qué", "why", "cómo funciona",
    )
    return any(sig in text for sig in deep_signals)


def _invoke_nvidia_nemotron(messages: List[BaseMessage], enable_thinking: bool = False) -> str:
    """Invoca Nemotron en NVIDIA NIM con thinking adaptativo."""
    if not NVIDIA_AX_CHAT_API_KEY:
        raise RuntimeError("NVIDIA_AX_CHAT_API_KEY no configurada")

    response = requests.post(
        f"{NVIDIA_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {NVIDIA_AX_CHAT_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": NVIDIA_CHAT_MODEL,
            "messages": _messages_to_openai_dicts(messages),
            "temperature": 0.45,
            "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
        timeout=NVIDIA_TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        raise RuntimeError(f"NVIDIA NIM HTTP {response.status_code}: {response.text[:250]}")

    data = response.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content")
    if not content or not str(content).strip():
        raise RuntimeError("NVIDIA NIM devolvió contenido vacío")
    return str(content).strip()


def _stream_nvidia_nemotron(messages: List[BaseMessage]) -> Generator[str, None, None]:
    """Transmite tokens en tiempo real desde NVIDIA NIM (Nemotron)."""
    if not NVIDIA_AX_CHAT_API_KEY:
        raise RuntimeError("NVIDIA_AX_CHAT_API_KEY no configurada")

    with requests.post(
        f"{NVIDIA_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {NVIDIA_AX_CHAT_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": NVIDIA_CHAT_MODEL,
            "messages": _messages_to_openai_dicts(messages),
            "temperature": 0.45,
            "max_tokens": 2048,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        stream=True,
        timeout=NVIDIA_TIMEOUT_SECONDS,
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f"NVIDIA NIM HTTP {response.status_code}: {response.text[:250]}")

        response.encoding = "utf-8"
        emitted = False
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                emitted = True
                yield str(delta)

        if not emitted:
            raise RuntimeError("NVIDIA NIM stream finalizó sin contenido")


def _prepare_ax_messages(history: List[BaseMessage], user_name: Optional[str] = None) -> List[BaseMessage]:
    """Ejecuta Router y Memory en paralelo -> Context Loader -> System + Historial."""
    last_user_msg = ""
    for msg in reversed(history):
        if (hasattr(msg, 'type') and msg.type in ["human", "user"]) or isinstance(msg, HumanMessage):
            last_user_msg = msg.content
            break

    MAX_HISTORY = 14
    need_router = bool(last_user_msg and last_user_msg.strip().lower().rstrip(".!?¡¿") not in FAST_GREETINGS)
    need_memory = len(history) > MAX_HISTORY

    selected_modules: List[str] = []
    memory_summary = ""

    if need_router and need_memory:
        recent_context = _format_recent_context(history)
        old_history = history[:-MAX_HISTORY]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_router = pool.submit(route_intent, last_user_msg, recent_context)
            f_memory = pool.submit(summarize_old_history, old_history)
            selected_modules = f_router.result()
            memory_summary = f_memory.result()
    else:
        if need_router:
            recent_context = _format_recent_context(history)
            selected_modules = route_intent(last_user_msg, recent_context)
        if need_memory:
            memory_summary = summarize_old_history(history[:-MAX_HISTORY])

    if selected_modules:
        print(f"\n[AX Router] Módulos adicionales inyectados: {selected_modules}\n")

    SYSTEM_PROMPT = load_context(selected_modules) or DEFAULT_SYSTEM_PROMPT

    if user_name and user_name.strip() and user_name.strip().lower() not in {"default_user", "ax_user", "user"}:
        clean_name = user_name.strip().split()[0]
        SYSTEM_PROMPT += (
            f"\n\n[CONTEXTO DEL USUARIO]: Estás conversando con {clean_name}. "
            "Puedes usar su nombre de forma natural en el primer saludo o en un momento clave, "
            "pero NUNCA lo repitas en todos los mensajes."
        )

    if need_memory:
        recent_history = history[-MAX_HISTORY:]
        if memory_summary:
            print(f"\n[AX Memory Agent] Resumen generado:\n{memory_summary}\n")
            SYSTEM_PROMPT += f"\n\n[MEMORIA DE TURNOS ANTERIORES - NO REPETIR LO YA EXPLICADO]:\n{memory_summary}"
    else:
        recent_history = history

    return [SystemMessage(content=SYSTEM_PROMPT)] + recent_history


def run_ax_agent(history: List[BaseMessage], user_name: Optional[str] = None) -> str:
    """
    Punto de entrada: Orquesta Router (con contexto) -> Loader -> Memory -> LLM Respondedor.
    """
    if not NVIDIA_AX_CHAT_API_KEY and not GROQ_API_KEY:
        return "Error: Ni NVIDIA_AX_CHAT_API_KEY ni GROQ_API_KEY están configuradas en el entorno."

    last_user_msg = ""
    for msg in reversed(history):
        if (hasattr(msg, 'type') and msg.type in ["human", "user"]) or isinstance(msg, HumanMessage):
            last_user_msg = str(msg.content)
            break

    messages = _prepare_ax_messages(history, user_name=user_name)
    enable_thinking = _should_enable_thinking(last_user_msg)

    try:
        return _invoke_nvidia_nemotron(messages, enable_thinking=enable_thinking)
    except Exception as nvidia_err:
        print(f"[AX Agent] Fallback a Groq ({PRIMARY_MODEL}) por error en {NVIDIA_CHAT_MODEL}: {nvidia_err}")
        if not GROQ_API_KEY:
            return f"AX Core Error: {str(nvidia_err)}"
        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as primary_err:
            print(f"[AX Agent] Fallback secundario a {FALLBACK_MODEL} por error en {PRIMARY_MODEL}: {primary_err}")
            try:
                response = fallback_llm.invoke(messages)
                return response.content
            except Exception as fallback_err:
                return f"AX Core Error: {str(fallback_err)}"


def stream_ax_agent(history: List[BaseMessage], user_name: Optional[str] = None) -> Generator[str, None, None]:
    """
    Versión streaming de run_ax_agent: transmite tokens en tiempo real con Nemotron y fallback a Groq.
    """
    if not NVIDIA_AX_CHAT_API_KEY and not GROQ_API_KEY:
        yield "Error: Ni NVIDIA_AX_CHAT_API_KEY ni GROQ_API_KEY están configuradas en el entorno."
        return

    messages = _prepare_ax_messages(history, user_name=user_name)

    try:
        yield from _stream_nvidia_nemotron(messages)
        return
    except Exception as nvidia_err:
        print(f"[AX Agent Stream] Fallback a Groq ({PRIMARY_MODEL}) por error en {NVIDIA_CHAT_MODEL}: {nvidia_err}")
        if not GROQ_API_KEY:
            yield f"AX Core Error: {str(nvidia_err)}"
            return

    try:
        for chunk in llm.stream(messages):
            if getattr(chunk, "content", None):
                yield str(chunk.content)
        return
    except Exception as primary_err:
        print(f"[AX Agent Stream] Fallback secundario a {FALLBACK_MODEL} por error en {PRIMARY_MODEL}: {primary_err}")
        try:
            for chunk in fallback_llm.stream(messages):
                if getattr(chunk, "content", None):
                    yield str(chunk.content)
        except Exception as fallback_err:
            yield f"AX Core Error: {str(fallback_err)}"


if __name__ == "__main__":
    print("Iniciando prueba local Multi-Agente...")
    test_message = [HumanMessage(content="¿Qué herramientas tiene el Panel de GLYNNE y cómo uso la API gratis?")]
    respuesta = run_ax_agent(test_message, user_name="Alexander")
    print("\n--- RESPUESTA FINAL DEL AGENTE ---")
    print(respuesta)
    print("----------------------------------\n")
