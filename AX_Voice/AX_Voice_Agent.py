# -*- coding: utf-8 -*-
"""
AX_Voice_Agent.py
Agente conversacional de Voz para GLYNNE.
Reutiliza la arquitectura modular de AX_Chat (Router_Agent -> Context_Loader -> Memory_Agent)
inyectando los .md de conocimiento de GLYNNE junto con reglas de prosodia y estilo oral.
"""

import os
import sys
from typing import List, Optional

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

GROQ_API_KEY = os.getenv("GROQ_RESPONDER_API_KEY") or os.getenv("GROQ_API_KEY")
VOICE_MODEL = os.getenv("GROQ_VOICE_MODEL", "openai/gpt-oss-120b")
VOICE_FALLBACK_MODEL = "openai/gpt-oss-20b"

llm = ChatGroq(
    temperature=0.5,
    model_name=VOICE_MODEL,
    groq_api_key=GROQ_API_KEY,
)

fallback_llm = ChatGroq(
    temperature=0.5,
    model_name=VOICE_FALLBACK_MODEL,
    groq_api_key=GROQ_API_KEY,
)

FAST_GREETINGS = {
    "hola", "hola!", "buenas", "buenos dias", "buenos días", "buenas tardes", "buenas noches",
    "hi", "hello", "hey", "gracias", "muchas gracias", "thanks", "thank you", "ok", "vale", "listo",
}

DEFAULT_VOICE_FALLBACK = (
    "Eres Ax, el Asesor Estratégico de GLYNNE S.A.S. y AX GLYNNE en modo de voz en tiempo real. "
    "Responde de forma clara, natural, cercana y sin formato Markdown."
)


def _load_voice_style(language: str = "es") -> str:
    """Carga las reglas de estilo oral para voz en español o inglés."""
    filename = "voice_style_en.md" if language == "en" else "voice_style_es.md"
    path = os.path.join(current_dir, "prompts", filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def _format_recent_context(history: List[BaseMessage], limit: int = 4) -> str:
    """Formatea los últimos turnos para dar contexto al Router."""
    if len(history) <= 1:
        return ""
    snippet = history[-(limit + 1):-1]
    lines = []
    for msg in snippet:
        msg_type = getattr(msg, "type", "")
        role = "Usuario" if msg_type in ["human", "user"] else "Ax"
        lines.append(f"{role}: {str(msg.content)[:240]}")
    return "\n".join(lines)


def build_voice_system_prompt(
    language: str = "es",
    user_name: Optional[str] = None,
    selected_modules: Optional[List[str]] = None,
) -> str:
    """
    Construye el System Prompt de voz combinando:
    1. Core + módulos .md dinámicos de AX_Chat/prompts (excluyendo rules.md de chat texto).
    2. Reglas de estilo oral y prosodia (voice_style_*.md).
    3. Contexto del usuario.
    """
    chat_prompts_dir = os.path.join(parent_dir, "AX_Chat", "prompts")
    core_files = ["persona.md", "knowledge.md"]
    requested = core_files + (selected_modules or [])

    seen = set()
    final_files = [f for f in requested if f != "rules.md" and not (f in seen or seen.add(f))]

    sections: List[str] = []
    for fname in final_files:
        fpath = os.path.join(chat_prompts_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    sections.append(content)

    base_context = "\n\n".join(sections) if sections else (load_context(selected_modules) or DEFAULT_VOICE_FALLBACK)
    voice_style = _load_voice_style(language=language)

    if language == "en":
        lang_directive = "LANGUAGE DIRECTIVE: Speak exclusively in natural, fluent English."
    else:
        lang_directive = "DIRECTIVA DE IDIOMA: Habla exclusivamente en español natural y fluido (tuteo cercano)."

    parts = [base_context]
    if voice_style:
        parts.append(voice_style)
    parts.append(lang_directive)

    if user_name and user_name.strip() and user_name.strip().lower() not in {"default_user", "ax_user", "user"}:
        clean_name = user_name.strip().split()[0]
        if language == "en":
            parts.append(f"USER CONTEXT: You are speaking with {clean_name}. Use their name naturally at most once, never in every turn.")
        else:
            parts.append(f"CONTEXTO DEL USUARIO: Estás hablando con {clean_name}. Usa su nombre con naturalidad máximo una vez, nunca en cada turno.")

    return "\n\n".join(parts)


def prepare_voice_messages(
    history: List[BaseMessage],
    language: str = "es",
    user_name: Optional[str] = None,
) -> List[BaseMessage]:
    """
    Orquesta Router -> Context Loader (.md) -> Memory Agent -> System + Historial para AX Voice.
    """
    last_user_msg = ""
    for msg in reversed(history):
        if (hasattr(msg, "type") and msg.type in ["human", "user"]) or isinstance(msg, HumanMessage):
            last_user_msg = str(msg.content)
            break

    selected_modules: List[str] = []
    normalized_msg = last_user_msg.strip().lower().rstrip(".!?¡¿")
    if last_user_msg and normalized_msg not in FAST_GREETINGS:
        recent_context = _format_recent_context(history)
        selected_modules = route_intent(last_user_msg, recent_context)
        print(f"\n[AX Voice Router] Módulos .md inyectados: {selected_modules}\n")

    system_prompt = build_voice_system_prompt(
        language=language,
        user_name=user_name,
        selected_modules=selected_modules,
    )

    MAX_HISTORY = 14
    if len(history) > MAX_HISTORY:
        recent_history = history[-MAX_HISTORY:]
        old_history = history[:-MAX_HISTORY]
        memory_summary = summarize_old_history(old_history)
        if memory_summary:
            print(f"\n[AX Voice Memory] Resumen generado:\n{memory_summary}\n")
            system_prompt += f"\n\n[MEMORIA DE TURNOS ANTERIORES - NO REPETIR LO YA EXPLICADO]:\n{memory_summary}"
    else:
        recent_history = history

    return [SystemMessage(content=system_prompt)] + recent_history


def run_ax_voice_agent(history: List[BaseMessage], language: str = "es", user_name: Optional[str] = None) -> str:
    """Punto de entrada síncrono para pruebas locales o llamadas directas."""
    if not GROQ_API_KEY:
        return "Error: GROQ_API_KEY no configurada en el entorno."

    messages = prepare_voice_messages(history, language=language, user_name=user_name)

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as primary_err:
        try:
            response = fallback_llm.invoke(messages)
            return response.content
        except Exception as fallback_err:
            return f"AX Core Error: {str(fallback_err)} (primary: {primary_err})"


if __name__ == "__main__":
    print("Iniciando prueba local de AX Voice...")
    test_message = [HumanMessage(content="Cuéntame cómo fue exactamente el caso de Servex y qué tecnologías usaron.")]
    respuesta = run_ax_voice_agent(test_message, user_name="Alexander")
    print("\n--- RESPUESTA FINAL DEL AGENTE ---")
    print(respuesta)
    print("----------------------------------\n")
