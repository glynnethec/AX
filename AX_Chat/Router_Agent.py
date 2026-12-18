# -*- coding: utf-8 -*-
"""
Router_Agent.py
Agente Supervisor. Lee la intención del usuario (con contexto reciente) y decide qué módulos .md inyectar.
"""

import os
import json
from typing import List

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
load_dotenv(os.path.join(parent_dir, '.env'))

GROQ_API_KEY = os.getenv("GROQ_ROUTER_API_KEY") or os.getenv("GROQ_API_KEY")

router_llm = ChatGroq(
    temperature=0.0,
    model_name=os.getenv("GROQ_ROUTER_MODEL", "openai/gpt-oss-20b"),
    groq_api_key=GROQ_API_KEY
)

VALID_MODULES = {
    "platform_tools",
    "knowledge",
    "navigation",
    "about",
    "methodology",
    "solutions",
    "servex",
    "industries",
    "onboarding",
    "team",
    "legal",
    "policies",
}

def _keyword_fallback_modules(user_input: str) -> List[str]:
    """Fallback determinista por palabras clave si el LLM del Router falla o devuelve JSON inválido."""
    text = (user_input or "").lower()
    mapping = [
        ("servex", ["servex", "alysa", "cet", "xml", "db3", "catálogo", "catalogo"]),
        ("platform_tools", ["api", "sub-api", "qlora", "entrenar", "gguf", "library", "biblioteca", "panel", "voz", "voice", "offline", "sin internet", "glynne-ai", "glynne-ax-fit", "ax-fit", "vram", "paquete", "pypi"]),
        ("methodology", ["metodolog", "auditar", "harness", "hitl", "determinis", "cómo trabajan"]),
        ("solutions", ["solucion", "qa ", "rag", "extracción", "extraccion", "automatiz"]),
        ("industries", ["industria", "sector", "salud", "finanza", "legal", "logística", "logistica", "retail"]),
        ("onboarding", ["contratar", "precio", "agendar", "sesión", "sesion", "contacto", "empezar"]),
        ("about", ["quiénes", "quienes", "filosof", "modelo dual", "glynne"]),
        ("team", ["ceo", "alexander", "quiroga", "equipo", "fundador"]),
        ("legal", ["nit", "dirección", "direccion", "teléfono", "telefono", "correo", "email", "legal"]),
        ("navigation", ["ruta", "link", "enlace", "página", "pagina", "url"]),
    ]
    selected: List[str] = []
    for mod, keywords in mapping:
        if any(k in text for k in keywords) and mod in VALID_MODULES:
            selected.append(f"{mod}.md")
        if len(selected) >= 4:
            break
    return selected or ["about.md", "platform_tools.md"]


def route_intent(user_input: str, recent_context: str = "") -> List[str]:
    """
    Analiza el mensaje actual junto con el contexto reciente y devuelve los módulos requeridos.
    """
    context_block = f"\nContexto reciente de la conversación:\n{recent_context}\n" if recent_context else ""

    router_prompt = f"""Eres el motor de enrutamiento de contexto para el Asesor de GLYNNE.
Analiza el último mensaje del usuario (y el contexto reciente si existe) y selecciona ÚNICAMENTE los módulos estrictamente necesarios para responder con precisión.

Módulos disponibles:
- platform_tools (Herramientas del Panel: Free AI Models API / Sub-API keys, Create Your Own Model / QLoRA, Model Library / GGUF-FP16-EXL2, AX Chat, AX Voice)
- knowledge (Qué hace GLYNNE, servicios B2B principales, diferenciador frente a chatbots genéricos)
- navigation (Rutas del Panel y enlaces web oficiales de axglynne.com)
- about (Filosofía, tesis, modelo dual: GLYNNE S.A.S. B2B vs. AX GLYNNE I+D)
- methodology (Cómo trabajamos: Auditar antes de IA, gobernanza determinista, multi-agente, HITL)
- solutions (Soluciones técnicas: QA Autónomo, Extracción/Orquestación de Datos, Infraestructura RAG/LLMs)
- servex (Caso de estudio Servex US, catálogos CET, reducción del 99% en tiempo)
- industries (Sectores cubiertos: finanzas, legal, logística, retail, salud, etc.)
- onboarding (Cómo contratar, proceso comercial, Sesión de Arquitectura, contacto)
- team (CEO Alexander Quiroga, liderazgo, perfil)
- legal (NIT, dirección, teléfono, email, registro legal de GLYNNE S.A.S.)
- policies (Privacidad, términos de servicio, política de cookies)

Reglas:
1. Si es un saludo simple o despedida ("Hola", "Gracias", "Ok") que no pide información, retorna [].
2. Si pregunta en qué puedes ayudar, qué hace GLYNNE, casos reales o cómo conectar un proyecto, incluye los módulos relevantes como `platform_tools`, `solutions` o `servex`.
3. Si el usuario hace una pregunta de seguimiento sobre un tema de GLYNNE ("¿y cómo funciona eso?", "cuéntame más"), usa el contexto reciente para mantener los módulos relevantes.
4. Selecciona máximo 4 módulos por turno para mantener el contexto limpio y completo.
5. Responde ÚNICAMENTE con un array JSON válido de strings (sin Markdown ni texto adicional). Ej: ["platform_tools", "solutions", "servex"] o []
{context_block}
Último mensaje del usuario: "{user_input}"
"""
    try:
        response = router_llm.invoke([SystemMessage(content=router_prompt)])
        content = response.content.strip()

        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        selected = json.loads(content)
        if isinstance(selected, list):
            modules = [f"{s}.md" for s in selected if isinstance(s, str) and s in VALID_MODULES]
            return modules[:4]
        return _keyword_fallback_modules(user_input)
    except Exception as e:
        print(f"[AX Router] Fallo en parseo JSON, usando fallback determinista: {e}")
        return _keyword_fallback_modules(user_input)
