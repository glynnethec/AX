# -*- coding: utf-8 -*-
"""
AX_Voice_Agent.py
Agente conversacional de Voz para GLYNNE.
Conectado a NVIDIA Nemotron (con fallback a Groq) + Router -> Context_Loader -> Memory_Agent
para respuestas naturales, dinámicas y conscientes del contexto real de GLYNNE.
"""

import json
import os
import sys
import time
from typing import Dict, Generator, List, Optional

import requests
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from AX_Chat.Context_Loader import load_context
from AX_Chat.Memory_Agent import summarize_old_history
from AX_Chat.Router_Agent import route_intent

load_dotenv(os.path.join(parent_dir, ".env"))

NVIDIA_AX_CHAT_API_KEY = os.getenv("NVIDIA_AX_CHAT_API_KEY")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_VOICE_MODEL = os.getenv("NVIDIA_VOICE_MODEL") or os.getenv(
    "NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
NVIDIA_TIMEOUT_SECONDS = int(os.getenv("NVIDIA_AX_CHAT_TIMEOUT", "25"))

GROQ_API_KEY = os.getenv("GROQ_RESPONDER_API_KEY") or os.getenv("GROQ_API_KEY")
VOICE_MODEL = os.getenv("GROQ_VOICE_MODEL", "openai/gpt-oss-120b")
VOICE_FALLBACK_MODEL = "openai/gpt-oss-20b"

llm = ChatGroq(
    temperature=0.55,
    model_name=VOICE_MODEL,
    groq_api_key=GROQ_API_KEY,
)

fallback_llm = ChatGroq(
    temperature=0.55,
    model_name=VOICE_FALLBACK_MODEL,
    groq_api_key=GROQ_API_KEY,
)

FAST_GREETINGS = {
    "hola", "hola!", "buenas", "buenos dias", "buenos días", "buenas tardes", "buenas noches",
    "hi", "hello", "hey", "gracias", "muchas gracias", "thanks", "thank you", "ok", "vale", "listo",
}

DEFAULT_VOICE_BASE_ES = (
    "Eres Ax, el asesor estratégico y arquitecto de soluciones de GLYNNE S.A.S. y AX GLYNNE en una llamada de voz en tiempo real."
)

DEFAULT_VOICE_BASE_EN = (
    "You are Ax, the Strategic Advisor and Solutions Architect at GLYNNE S.A.S. and AX GLYNNE on a live voice call."
)

VOICE_DELIVERY_RULES_ES = """
MODO VOZ EN VIVO (LO MÁS IMPORTANTE):
Estás hablando en una conversación real por voz, no leyendo un documento ni recitando un guion.
Uno: Responde como hablaría una persona real de ingeniería con su cliente: tono cercano, seguro, directo y con ritmo humano. Usa conectores hablados naturales cuando vengan al caso, como "mira", "básicamente", "lo bueno es que", sin exagerar.
Dos: PROHIBIDO usar lenguaje de ensayo o folleto como "asimismo", "cabe destacar", "a través de", "en conclusión", "de manera integral", ni enumerar listas. Transforma cualquier dato técnico del contexto en frases cortas y fáciles de escuchar.
Tres: Nunca recites menús ni todas las herramientas si no te las pidieron. Toma solo lo que responde exactamente a este turno.
Cuatro: Jamás repitas ideas, casos o preguntas ya dichos en el historial. Avanza la charla de forma orgánica.
Cinco: Interpreta con sentido común errores del micrófono: si dice glin, culora, sub api o gegeufe, entiende GLYNNE, QLoRA, Sub-API y GGUF.
Seis: Usa entre dos y cuatro frases cortas con comas naturales para respirar (aproximadamente veinticinco a sesenta palabras). Cierra con una pregunta breve solo si fluye natural.
Siete: Prohibido usar asteriscos, guiones, viñetas, emojis o Markdown. Cuando te refieras a la tecnología, prefiere decir "inteligencia artificial" en lugar de las siglas "IA" para que suene fluido al hablar."""

VOICE_DELIVERY_RULES_EN = """
LIVE VOICE MODE (MOST IMPORTANT):
You are in a real spoken conversation, not reading a slide deck or reciting a checklist.
First, speak like a sharp, warm human architect talking one-on-one: natural phrasing, everyday cadence, and direct insight.
Second, NEVER use stiff essay phrasing or recite bulleted feature lists. Translate technical context into short, easy-to-hear spoken sentences.
Third, never repeat ideas, examples, or questions already covered in the history. Move the conversation forward naturally.
Fourth, keep responses to two to four fluid sentences with natural breathing commas (roughly twenty-five to sixty words). End with a short follow-up question only when it genuinely fits.
Fifth, never use asterisks, hyphens, bullet points, emojis, or Markdown, because your output goes straight to text-to-speech."""

# Compatibilidad con importaciones existentes
SYSTEM_PROMPT = f"{DEFAULT_VOICE_BASE_ES}\n{VOICE_DELIVERY_RULES_ES}"
SYSTEM_PROMPT_EN = f"{DEFAULT_VOICE_BASE_EN}\n{VOICE_DELIVERY_RULES_EN}"


def _format_recent_context(history: List[BaseMessage], limit: int = 4) -> str:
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


def build_voice_system_prompt(
    language: str = "es",
    user_name: Optional[str] = None,
    dynamic_context: Optional[str] = None,
) -> str:
    lang = "en" if (language or "").lower().startswith("en") else "es"
    if dynamic_context:
        base = dynamic_context
    else:
        base = DEFAULT_VOICE_BASE_EN if lang == "en" else DEFAULT_VOICE_BASE_ES

    delivery = VOICE_DELIVERY_RULES_EN if lang == "en" else VOICE_DELIVERY_RULES_ES
    prompt = f"{base}\n\n{delivery}"

    if lang == "en":
        prompt += "\n\nLANGUAGE: Always reply in natural English."
    else:
        prompt += "\n\nIDIOMA: Responde siempre en español natural y fluido."

    if user_name and user_name.strip() and user_name.strip().lower() not in {"default_user", "ax_user", "user"}:
        clean_name = user_name.strip().split()[0]
        if lang == "en":
            prompt += f"\n\nUSER CONTEXT: You are speaking with {clean_name}. Use their name naturally at most once, never in every turn."
        else:
            prompt += f"\n\nCONTEXTO DEL USUARIO: Estás hablando con {clean_name}. Usa su nombre con naturalidad máximo una vez, nunca en cada turno."

    return prompt


def prepare_voice_messages(
    history: List[BaseMessage],
    language: str = "es",
    user_name: Optional[str] = None,
) -> List[BaseMessage]:
    """Ejecuta Router -> Context_Loader -> Memory_Agent para dar contexto vivo a AX Voice."""
    last_user_msg = ""
    for msg in reversed(history):
        if (hasattr(msg, "type") and msg.type in ["human", "user"]) or isinstance(msg, HumanMessage):
            last_user_msg = str(msg.content)
            break

    selected_modules: List[str] = []
    normalized_msg = last_user_msg.strip().lower().rstrip(".!?¡¿")
    if last_user_msg and normalized_msg not in FAST_GREETINGS:
        try:
            recent_context = _format_recent_context(history)
            selected_modules = route_intent(last_user_msg, recent_context)
            print(f"[AX Voice Router] Módulos inyectados: {selected_modules}")
        except Exception as route_err:
            print(f"[AX Voice Router] Aviso fallback sin módulos: {route_err}")

    dynamic_context = load_context(selected_modules)
    prompt_to_use = build_voice_system_prompt(
        language=language,
        user_name=user_name,
        dynamic_context=dynamic_context,
    )

    MAX_HISTORY = 14
    if len(history) > MAX_HISTORY:
        recent_history = history[-MAX_HISTORY:]
        old_history = history[:-MAX_HISTORY]
        try:
            memory_summary = summarize_old_history(old_history)
            if memory_summary:
                prompt_to_use += f"\n\n[MEMORIA DE LA LLAMADA - NO REPETIR]:\n{memory_summary}"
        except Exception:
            pass
    else:
        recent_history = history

    return [SystemMessage(content=prompt_to_use)] + recent_history


def _stream_nvidia_nemotron_voice(messages: List[BaseMessage]) -> Generator[str, None, None]:
    """Transmite tokens en tiempo real desde NVIDIA NIM (Nemotron) con timeout corto para voz."""
    if not NVIDIA_AX_CHAT_API_KEY:
        raise RuntimeError("NVIDIA_AX_CHAT_API_KEY no configurada")

    started_at = time.monotonic()
    with requests.post(
        f"{NVIDIA_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {NVIDIA_AX_CHAT_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": NVIDIA_VOICE_MODEL,
            "messages": _messages_to_openai_dicts(messages),
            "temperature": 0.55,
            "max_tokens": 512,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        stream=True,
        timeout=(3.5, min(NVIDIA_TIMEOUT_SECONDS, 6)),
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f"NVIDIA NIM HTTP {response.status_code}: {response.text[:250]}")

        response.encoding = "utf-8"
        emitted = False
        for raw_line in response.iter_lines(decode_unicode=True):
            if not emitted and (time.monotonic() - started_at) > 5.5:
                raise TimeoutError("NVIDIA NIM superó el límite de latencia para voz (5.5s)")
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


def stream_ax_voice_tokens(
    history: List[BaseMessage],
    language: str = "es",
    user_name: Optional[str] = None,
) -> Generator[str, None, None]:
    """Stream unificado: Nemotron primario -> Groq primario -> Groq fallback."""
    messages = prepare_voice_messages(history, language=language, user_name=user_name)

    if NVIDIA_AX_CHAT_API_KEY:
        try:
            yield from _stream_nvidia_nemotron_voice(messages)
            return
        except Exception as nvidia_err:
            print(f"[AX Voice] Fallback a Groq por error en Nemotron: {nvidia_err}")

    try:
        for chunk in llm.stream(messages):
            if chunk.content:
                yield str(chunk.content)
        return
    except Exception as primary_err:
        print(f"[AX Voice] Fallback a modelo secundario Groq: {primary_err}")
        for chunk in fallback_llm.stream(messages):
            if chunk.content:
                yield str(chunk.content)


def run_ax_voice_agent(history: List[BaseMessage], language: str = "es", user_name: Optional[str] = None) -> str:
    """Punto de entrada síncrono usando Nemotron + contexto dinámico con fallback a Groq."""
    return "".join(stream_ax_voice_tokens(history, language=language, user_name=user_name)).strip()


if __name__ == "__main__":
    print("Iniciando prueba local de AX Voice (Nemotron + Contexto Dinámico)...")
    test_message = [HumanMessage(content="Hola, ¿cómo hicieron exactamente lo de Servex US?")]
    respuesta = run_ax_voice_agent(test_message, user_name="Alexander")
    print("\n--- RESPUESTA FINAL DEL AGENTE ---")
    print(respuesta)
    print("----------------------------------\n")
