import os
import json
import re
from typing import List, Dict, Any
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

MAX_CHUNK_CHARS = 4500


def extract_text_from_file_bytes(filename: str, content_bytes: bytes) -> str:
    """
    Extrae texto plano de archivos .pdf, .md, .txt, .csv o .json.
    """
    ext = os.path.splitext(filename.lower())[1]

    if ext == ".pdf":
        try:
            import io
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(content_bytes))
            text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            return text.strip()
        except Exception as e:
            print(f"Error leyendo PDF {filename}: {e}")
            return ""
    else:
        try:
            return content_bytes.decode("utf-8", errors="ignore").strip()
        except Exception as e:
            print(f"Error leyendo archivo de texto {filename}: {e}")
            return ""


def parse_json_robustly(raw_json: str) -> list:
    try:
        return json.loads(raw_json)
    except json.JSONDecodeError:
        last_brace = raw_json.rfind('}')
        if last_brace != -1:
            repaired = raw_json[:last_brace + 1] + '\n]'
            try:
                return json.loads(repaired)
            except Exception:
                pass
        matches = re.findall(r'\{\s*"instruction".*?"output":\s*".*?"\s*\}', raw_json, re.DOTALL)
        items = []
        for m in matches:
            try:
                items.append(json.loads(m))
            except Exception:
                pass
        if items:
            return items
        raise


def _chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS, max_chunks: int = 4) -> List[str]:
    """Divide documentación extensa por párrafos para no perder detalles en una sola llamada."""
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return [clean] if clean else [""]

    paragraphs = [p.strip() for p in re.split(r'\n{2,}', clean) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
            if len(para) > max_chars:
                # Cortar párrafos gigantes en bloques seguros
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i:i + max_chars])
                current = ""
            else:
                current = para
        if len(chunks) >= max_chunks:
            break

    if current and len(chunks) < max_chunks:
        chunks.append(current)

    return chunks or [clean[:max_chars]]


def _call_groq_json(client: Groq, system_prompt: str, user_prompt: str) -> list:
    models_to_try = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]
    completion = None
    last_err = None
    for model_name in models_to_try:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.8,
                max_tokens=8192,
            )
            if completion:
                break
        except Exception as e:
            last_err = e
            continue

    if not completion:
        raise RuntimeError(f"Fallo en la generación sintética con Groq: {str(last_err)}")

    raw_content = completion.choices[0].message.content.strip()
    json_match = re.search(r'\[\s*\{.*\}\s*\]', raw_content, re.DOTALL)
    raw_json = json_match.group(0) if json_match else raw_content
    return parse_json_robustly(raw_json)


def _clean_and_dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    seen_inputs = set()

    for item in items:
        if not isinstance(item, dict):
            continue
        user_in = str(item.get("input", "")).strip()
        ai_out = str(item.get("output", "")).strip()
        if not user_in or not ai_out:
            continue

        norm_key = re.sub(r'\s+', ' ', user_in.lower())
        if norm_key in seen_inputs:
            continue
        seen_inputs.add(norm_key)

        entry: Dict[str, Any] = {
            "instruction": str(item.get("instruction") or "Eres un asistente virtual amable, preciso y profesional.").strip(),
            "input": user_in,
            "output": ai_out,
        }

        raw_history = item.get("history")
        if isinstance(raw_history, list) and raw_history:
            valid_history = []
            for turn in raw_history:
                if (
                    isinstance(turn, dict)
                    and turn.get("role") in ("user", "assistant")
                    and str(turn.get("content", "")).strip()
                ):
                    valid_history.append({
                        "role": turn["role"],
                        "content": str(turn["content"]).strip(),
                    })
            if valid_history:
                entry["history"] = valid_history

        cleaned.append(entry)

    return cleaned


def generate_dataset_with_groq(
    personality_info: str,
    business_info: str,
    num_examples: int = 25
) -> list:
    """
    Genera un dataset sintético estructurado para Fine-Tuning QLoRA utilizando agentes de Groq.
    Soporta chunking de documentos largos, ejemplos multi-turno, casos de contención y deduplicación.
    """
    api_key = (
        os.getenv("GROQ_TRAIN_MODELS")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("GROQ_RESPONDER_API_KEY")
        or os.getenv("GROQ_ROUTER_API_KEY")
    )
    if not api_key:
        raise ValueError("No se encontró GROQ_TRAIN_MODELS o GROQ_API_KEY en el archivo .env.")

    client = Groq(api_key=api_key)

    system_prompt = """Eres un Ingeniero de Datos experto en Fine-Tuning de LLMs (SFT / QLoRA) de nivel mundial.
Tu tarea es generar un dataset sintético realista y de alta diversidad para entrenar un asistente empresarial que NO alucine y responda con naturalidad humana.

DEBES RETORNAR ÚNICAMENTE UN ARRAY JSON VÁLIDO CON OBJETOS DE ESTE FORMATO:
[
  {
    "instruction": "Instrucción de sistema que define el rol y reglas del agente.",
    "input": "Pregunta o mensaje actual del cliente en lenguaje natural realista.",
    "output": "Respuesta ideal del agente basada fielmente en la información del negocio."
  },
  {
    "instruction": "Instrucción de sistema del agente.",
    "history": [
      {"role": "user", "content": "Primer mensaje del cliente"},
      {"role": "assistant", "content": "Primera respuesta del agente"}
    ],
    "input": "Pregunta de seguimiento o aclaración del cliente",
    "output": "Respuesta coherente con el turno anterior sin repetir lo ya dicho"
  }
]

REGLAS CRÍTICAS DE CALIDAD Y ANTI-OVERFITTING:
1. FIDELIDAD ESTRICTA Y CONTENCIÓN (15-20% de ejemplos): Incluye al menos un par de preguntas sobre datos que NO aparecen en la base de conocimiento (ej. precios no especificados, horarios no dados, servicios ajenos), donde el agente responda con honestidad que no cuenta con ese dato exacto y oriente sin inventar cifras ni promesas.
2. CONVERSACIONES MULTI-TURNO (25-30% de ejemplos): Usa el campo opcional "history" en varios ejemplos para simular seguimientos reales ("¿y eso cómo funciona?", "¿me das más detalle?", objeciones).
3. VARIABILIDAD REALISTA:
   - PROHIBIDO empezar todas las respuestas con la misma frase o saludo repetitivo.
   - Alterna respuestas directas al grano, explicaciones estructuradas y cierres naturales (sin forzar siempre la misma pregunta final).
   - Varía sutilmente "instruction" según el enfoque de la consulta.
4. RETORNA ÚNICAMENTE EL ARRAY JSON PURO SIN MARKDOWN NI TEXTO ADICIONAL."""

    chunks = _chunk_text(business_info)
    total_chunks = len(chunks)
    base_per_chunk = max(4, num_examples // total_chunks)
    remainder = max(0, num_examples - (base_per_chunk * total_chunks))

    all_raw_items: List[Dict[str, Any]] = []

    try:
        for idx, chunk in enumerate(chunks):
            target_count = base_per_chunk + (1 if idx < remainder else 0)
            chunk_label = f" (Bloque {idx + 1}/{total_chunks})" if total_chunks > 1 else ""
            user_prompt = f"""
=== SECCIÓN 1: PERSONALIDAD Y ROL DEL AGENTE ===
{(personality_info or '').strip() or 'Agente de atención al cliente amable, conciso y profesional.'}

=== SECCIÓN 2: INFORMACIÓN Y BASE DE CONOCIMIENTO DEL NEGOCIO{chunk_label} ===
{chunk or 'Información general de atención al cliente.'}

Genera exactamente {target_count} ejemplos de entrenamiento en JSON puro combinando casos directos, multi-turno ("history") y contención anti-alucinación.
"""
            parsed = _call_groq_json(client, system_prompt, user_prompt)
            if isinstance(parsed, list):
                all_raw_items.extend(parsed)

        return _clean_and_dedupe(all_raw_items)
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "invalid_api_key" in error_msg.lower():
            raise RuntimeError("La API Key de Groq configurada en .env no es válida (401 Invalid API Key). Por favor actualiza GROQ_TRAIN_MODELS en tu archivo .env.")
        print(f"Error generando dataset sintético con Groq: {e}")
        raise RuntimeError(f"Fallo en la generación sintética con Groq: {error_msg}")
