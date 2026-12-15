import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
from contextlib import asynccontextmanager
import base64
import os
import json
import time
import asyncio
import re
import subprocess
import tempfile
import threading
from elevenlabs.client import ElevenLabs


from AX_Chat.AX_Agent import run_ax_agent, stream_ax_agent
from AX_Voice.AX_Voice_Agent import (
    run_ax_voice_agent,
    llm,
    fallback_llm as voice_fallback_llm,
    build_voice_system_prompt,
    prepare_voice_messages,
)
from AX_Voice.AX_Action_Agent import run_ax_action_agent_async
from AX_Trainer.AX_Dataset_Generator import generate_dataset_with_groq, extract_text_from_file_bytes
from AX_LibraryModel.AX_HuggingFace_Bridge import get_curated_open_weights_catalog, search_huggingface_models, get_huggingface_model_files, HF_RESOLVE_BASE
from models_provider.router import router as models_provider_router
from AX_Fit.router import router as ax_fit_router
from core.auth import AuthUser, get_current_user, get_optional_user, resolve_user_id, sync_user_tts_metadata_bg
from core.rate_limit import check_rate_limit
from core.jobs import training_jobs, get_modal_cmd, safe_user_id, user_model_dir, user_downloads_dir, MODAL_VOLUME, MODAL_APP_NAME, BASE_DIR
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    # Al apagar el servidor: cancelar entrenamientos en curso para no dejar GPUs huérfanas en Modal
    training_jobs.shutdown()


IS_PRODUCTION = os.getenv("ENVIRONMENT", "").lower() == "production" or bool(os.getenv("RENDER"))

app = FastAPI(
    title="AX Glynne Core",
    version="1.0.0",
    lifespan=lifespan,
    # La documentación interactiva no se expone públicamente en producción
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://axglynne.com",
        "https://www.axglynne.com",
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
    ],
    # Regex anclada: solo subdominios reales de estos dominios (antes aceptaba p.ej. axglynne.com.evil.com)
    allow_origin_regex=os.getenv(
        "CORS_ORIGIN_REGEX",
        r"^https://([a-z0-9-]+\.)*(axglynne\.com|vercel\.app|onrender\.com)$",
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Compresión de respuestas grandes (logs de entrenamiento, catálogos, audio base64)
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response


@app.get("/")
@app.get("/health")
async def root_health():
    return {"status": "ok", "service": "AX Glynne Core", "version": "1.0.0"}

# Integración del nuevo módulo Models Provider (build.nvidia.com Gateway)
app.include_router(models_provider_router)
app.include_router(ax_fit_router)


class MessageModel(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[MessageModel]
    use_mock_tts: bool = False
    user_id: Optional[str] = "default_user"
    user_name: Optional[str] = None
    language: Optional[str] = "es"

MessageModel.model_rebuild()
ChatRequest.model_rebuild()

USAGE_FILE = os.path.join(BASE_DIR, "tts_usage.json")
MAX_CHARS = 10000
RESET_SECONDS = 48 * 3600
_usage_lock = threading.Lock()

def load_all_tts_usage() -> dict:
    if os.path.exists(USAGE_FILE):
        try:
            with open(USAGE_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}

def save_all_tts_usage(all_data: dict):
    # Escritura atómica: nunca deja el archivo a medias si dos peticiones coinciden
    try:
        directory = os.path.dirname(os.path.abspath(USAGE_FILE))
        fd, tmp_path = tempfile.mkstemp(prefix=".tts_usage_", dir=directory)
        with os.fdopen(fd, "w") as f:
            json.dump(all_data, f)
        os.replace(tmp_path, USAGE_FILE)
    except Exception as e:
        print(f"Error saving TTS usage: {e}")

def _is_entry_active(entry: dict, current_time: float) -> bool:
    if not isinstance(entry, dict) or not entry:
        return False
    reset_at = entry.get("reset_at")
    if isinstance(reset_at, (int, float)):
        return current_time < reset_at
    start_time = entry.get("start_time")
    if isinstance(start_time, (int, float)):
        return (current_time - start_time) < RESET_SECONDS
    return False

def get_user_tts_usage(user_id: str, user: Optional[AuthUser] = None) -> dict:
    with _usage_lock:
        all_data = load_all_tts_usage()
        current_time = time.time()
        email_key = f"email:{user.email.strip().lower()}" if (user and user.email) else None

        candidates = []
        local_by_id = all_data.get(user_id)
        if _is_entry_active(local_by_id, current_time):
            candidates.append(local_by_id)
        if email_key:
            local_by_email = all_data.get(email_key)
            if _is_entry_active(local_by_email, current_time):
                candidates.append(local_by_email)
        if user and isinstance(user.user_metadata, dict):
            meta_usage = user.user_metadata.get("ax_tts_usage")
            if _is_entry_active(meta_usage, current_time):
                candidates.append(meta_usage)

        if candidates:
            # Elegir el registro activo más restrictivo (mayor consumo o ya agotado)
            best = max(
                candidates,
                key=lambda c: (
                    1 if (c.get("exhausted") or int(c.get("chars_used", 0)) >= MAX_CHARS) else 0,
                    int(c.get("chars_used", 0)),
                    float(c.get("reset_at") or (float(c.get("start_time", current_time)) + RESET_SECONDS)),
                ),
            )
            start_time = float(best.get("start_time", current_time))
            chars_used = min(MAX_CHARS, max(0, int(best.get("chars_used", 0))))
            exhausted = bool(best.get("exhausted")) or chars_used >= MAX_CHARS
            if exhausted:
                chars_used = MAX_CHARS
            reset_at = float(best.get("reset_at") or (start_time + RESET_SECONDS))
        else:
            start_time = current_time
            chars_used = 0
            exhausted = False
            reset_at = current_time + RESET_SECONDS

        record = {
            "start_time": start_time,
            "reset_at": reset_at,
            "chars_used": chars_used,
            "exhausted": exhausted,
        }
        # Persistir si cambió o si se restauró desde Supabase metadata
        if all_data.get(user_id) != record or (email_key and all_data.get(email_key) != record):
            all_data[user_id] = record
            if email_key:
                all_data[email_key] = record
            save_all_tts_usage(all_data)

        return record

def update_user_tts_usage(
    user_id: str,
    new_chars_used: int,
    start_time: float,
    exhausted: bool = False,
    reset_at: Optional[float] = None,
    user: Optional[AuthUser] = None,
) -> dict:
    with _usage_lock:
        current_time = time.time()
        all_data = load_all_tts_usage()
        clamped_chars = min(MAX_CHARS, max(0, int(new_chars_used)))
        # Si quedan menos de 40 caracteres, ninguna respuesta cabe: cerramos el ciclo al 100% usado
        is_exhausted = bool(exhausted) or clamped_chars >= MAX_CHARS or (MAX_CHARS - clamped_chars < 40)
        if is_exhausted:
            clamped_chars = MAX_CHARS
        effective_reset_at = float(reset_at) if reset_at is not None else (
            current_time + RESET_SECONDS if is_exhausted else start_time + RESET_SECONDS
        )
        record = {
            "start_time": start_time,
            "reset_at": effective_reset_at,
            "chars_used": clamped_chars,
            "exhausted": is_exhausted,
        }
        all_data[user_id] = record
        if user and user.email:
            all_data[f"email:{user.email.strip().lower()}"] = record
        save_all_tts_usage(all_data)

    sync_user_tts_metadata_bg(user, record)
    return record

def clean_text_for_tts(text: str) -> str:
    """Limpia cualquier resto de Markdown o símbolos que suenen robóticos al leerse en voz alta."""
    cleaned = re.sub(r"[*_`#>~]+", "", text or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()

# Mapa fonético determinista para que TTS en español pronuncie correctamente marcas y siglas técnicas
_PHONETIC_ES_RULES = [
    (r"\bAX[\s_-]*GLYNNE\b", "Ax Glain"),
    (r"\bGLYNNE\b", "Glain"),
    (r"\baxglynne\.com\b", "axglain punto com"),
    (r"\bSERVEXcopilot\b", "Servex Copilot"),
    (r"\bServex\s+US\b", "Servex Iu-Es"),
    (r"\bALYSA\b", "Alisa"),
    (r"\bQLoRA\b", "Cu-Lora"),
    (r"\bGGUF\b", "Ge-Ge-U-Efe"),
    (r"\bFP16\b", "Efe-Pe dieciséis"),
    (r"\bEXL2\b", "E-Equis-Ele dos"),
    (r"\bMCP\b", "Eme-Ce-Pe"),
    (r"\bLLMs\b", "Ele-Ele-Emes"),
    (r"\bLLM\b", "Ele-Ele-Eme"),
    (r"\bHITL\b", "humano en el bucle"),
    (r"\bQA\b", "Cu-A"),
    (r"\bCET\s+Designer\b", "Cet Disáiner"),
    (r"\bCET\b", "Cet"),
    (r"\bOFDA\s+XML\b", "Ofda Equis-Eme-Ele"),
    (r"\bXML\b", "Equis-Eme-Ele"),
    (r"\bXLSX\b", "Excel"),
    (r"\bCSV\b", "Ce-Ese-Ve"),
    (r"\bPDF\b", "Pe-De-Efe"),
    (r"\bSSO\b", "Ese-Ese-O"),
    (r"\bRLS\b", "Erre-Ele-Ese"),
    (r"\bNVIDIA\s+NIM\b", "Envidia Nim"),
    (r"\bNVIDIA\b", "Envidia"),
    (r"\bNemotron\b", "Nemotrón"),
    (r"\bFine[- ]Tuning\b", "Fain Tiuning"),
    (r"\bHarness\b", "Járnes"),
    (r"\bAI\b", "A-I"),
]

def phonetic_for_tts(text: str, language: str = "es") -> str:
    """Adapta nombres propios y siglas técnicas a fonética natural solo para el motor TTS."""
    if not text:
        return ""
    if (language or "es").lower().startswith("en"):
        return text
    out = text
    for pattern, repl in _PHONETIC_ES_RULES:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out

def split_into_sentences(text: str) -> List[str]:
    """Divide el texto en oraciones naturales para TTS."""
    parts = re.split(r'(?<=[.!?…])\s+|(?<=\.\.\.)\s*', text)
    return [p.strip() for p in parts if p.strip()]

async def tts_edge_sentence(sentence: str, language: str = "es") -> bytes:
    """Genera audio natural con edge_tts sin aceleración artificial."""
    import edge_tts
    spoken_text = phonetic_for_tts(sentence, language)
    voice_name = "en-US-ChristopherNeural" if language == "en" else "es-CO-SalomeNeural"
    communicate = edge_tts.Communicate(spoken_text, voice_name, rate="+6%", volume="+0%")
    audio_data = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_data += chunk["data"]
    return audio_data

async def tts_elevenlabs_sentence(sentence: str, api_key: str, language: str = "es") -> bytes:
    """Genera audio con ElevenLabs preservando prosodia continua (en executor para no bloquear)."""
    spoken_text = phonetic_for_tts(sentence, language)
    def _sync():
        client = ElevenLabs(api_key=api_key)
        voice_id = "ut2XM2wJyIZLTtW6lFzZ" if language == "en" else "DY9A332o69lIyb5Cox4v"
        gen = client.text_to_speech.convert(
            text=spoken_text,
            voice_id=voice_id,
            model_id="eleven_turbo_v2_5",
        )
        return b"".join(gen)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _sync)


class ClientDisconnected(Exception):
    """El usuario abandonó la página: se detiene el procesamiento para no gastar recursos."""


async def ensure_connected(http_request: Request):
    if await http_request.is_disconnected():
        raise ClientDisconnected()


@app.post("/api/chat")
async def process_chat(request: ChatRequest, http_request: Request, user: AuthUser = Depends(get_optional_user)):
    user_id = resolve_user_id(user, request.user_id)
    check_rate_limit(f"chat:{user_id}", limit=30, window_seconds=60)
    try:
        langchain_msgs = []
        for msg in request.messages:
            role = msg.role.lower()
            if role == "user":
                langchain_msgs.append(HumanMessage(content=msg.content))
            elif role in ["ai", "assistant"]:
                langchain_msgs.append(AIMessage(content=msg.content))

        if not langchain_msgs:
            raise HTTPException(status_code=400, detail="El historial está vacío.")

        resolved_name = request.user_name or (user.email.split("@")[0] if user and user.email else None)
        # El agente es síncrono: se ejecuta fuera del event loop para no bloquear a otros usuarios
        ai_response = await run_in_threadpool(run_ax_agent, langchain_msgs, resolved_name)
        return {"status": "success", "reply": ai_response}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en el servidor: {str(e)}")


@app.post("/api/chat/stream")
async def process_chat_stream(request: ChatRequest, user: AuthUser = Depends(get_optional_user)):
    user_id = resolve_user_id(user, request.user_id)
    check_rate_limit(f"chat:{user_id}", limit=30, window_seconds=60)

    langchain_msgs = []
    for msg in request.messages:
        role = msg.role.lower()
        if role == "user":
            langchain_msgs.append(HumanMessage(content=msg.content))
        elif role in ["ai", "assistant"]:
            langchain_msgs.append(AIMessage(content=msg.content))

    if not langchain_msgs:
        raise HTTPException(status_code=400, detail="El historial está vacío.")

    resolved_name = request.user_name or (user.email.split("@")[0] if user and user.email else None)

    def event_stream():
        try:
            for token in stream_ax_agent(langchain_msgs, resolved_name):
                yield f"data: {json.dumps({'type': 'delta', 'text': token}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.post("/api/voice_transcribe")
async def transcribe_voice_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form("es"),
    user: AuthUser = Depends(get_optional_user),
):
    """
    Endpoint STT universal (especialmente para navegadores móviles iOS/Android donde Web Speech API
    colisiona con getUserMedia o no está disponible). Usa Groq whisper-large-v3-turbo (~250ms).
    """
    user_id = resolve_user_id(user, "default_user")
    check_rate_limit(f"stt:{user_id}", limit=45, window_seconds=60)

    groq_key = os.getenv("GROQ_RESPONDER_API_KEY") or os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise HTTPException(status_code=500, detail="Falta GROQ_API_KEY para transcripción de voz.")

    audio_bytes = await file.read()
    if not audio_bytes or len(audio_bytes) < 400:
        return {"status": "success", "text": ""}

    raw_name = (file.filename or "voice.webm").lower()
    if any(raw_name.endswith(ext) for ext in (".webm", ".mp4", ".m4a", ".ogg", ".wav", ".mp3", ".mpeg")):
        safe_filename = raw_name
    else:
        ctype = (file.content_type or "").lower()
        if "mp4" in ctype or "m4a" in ctype or "aac" in ctype:
            safe_filename = "voice.m4a"
        elif "ogg" in ctype:
            safe_filename = "voice.ogg"
        elif "wav" in ctype:
            safe_filename = "voice.wav"
        else:
            safe_filename = "voice.webm"

    lang_code = "en" if (language or "").lower().startswith("en") else "es"

    def _run_whisper() -> str:
        from groq import Groq
        client = Groq(api_key=groq_key)
        try:
            resp = client.audio.transcriptions.create(
                file=(safe_filename, audio_bytes),
                model="whisper-large-v3-turbo",
                language=lang_code,
                temperature=0.0,
                response_format="json",
            )
            return getattr(resp, "text", "") or ""
        except Exception as e:
            print(f"[Voice STT] Fallback a whisper-large-v3 por error en turbo: {e}")
            resp = client.audio.transcriptions.create(
                file=(safe_filename, audio_bytes),
                model="whisper-large-v3",
                language=lang_code,
                temperature=0.0,
                response_format="json",
            )
            return getattr(resp, "text", "") or ""

    try:
        raw_text = await run_in_threadpool(_run_whisper)
    except Exception as e:
        print(f"[Voice STT] Error transcribiendo audio móvil: {e}")
        return {"status": "error", "text": ""}

    cleaned = (raw_text or "").strip()
    lower = cleaned.lower().strip(" .,!¡?¿…")
    # Filtrar alucinaciones típicas de Whisper cuando solo hay ruido de fondo
    hallucinations = {
        "",
        "gracias",
        "muchas gracias",
        "gracias por ver",
        "gracias por ver el video",
        "subtítulos realizados por la comunidad de amara.org",
        "subtitulos realizados por la comunidad de amara.org",
        "subtítulos por la comunidad de amara.org",
        "amara.org",
        "thank you",
        "thanks for watching",
        "you",
        "bye",
    }
    if lower in hallucinations or "amara.org" in lower or len(lower) < 2:
        cleaned = ""

    return {"status": "success", "text": cleaned}

@app.post("/api/voice_chat")
async def process_voice_chat(request: ChatRequest, http_request: Request, user: AuthUser = Depends(get_optional_user)):
    user_id = resolve_user_id(user, request.user_id)
    check_rate_limit(f"voice:{user_id}", limit=30, window_seconds=60)
    action_task = None
    try:
        langchain_msgs = []
        user_message_text = ""
        for msg in request.messages:
            role = msg.role.lower()
            if role == "user":
                langchain_msgs.append(HumanMessage(content=msg.content))
                user_message_text = msg.content
            elif role in ["ai", "assistant"]:
                langchain_msgs.append(AIMessage(content=msg.content))

        if not langchain_msgs:
            raise HTTPException(status_code=400, detail="El historial está vacío.")

        # ── 1. CONTEXTO MODULAR (.md) + STREAMING DEL LLM ──────────────────
        resolved_name = request.user_name or (user.email.split("@")[0] if user and user.email else None)
        messages = await run_in_threadpool(
            prepare_voice_messages,
            langchain_msgs,
            request.language or "es",
            resolved_name,
        )

        # Acumular respuesta completa con fallback automático
        full_text = ""

        async def _stream_with_model(target_llm):
            nonlocal full_text
            full_text = ""
            async for chunk in target_llm.astream(messages):
                if chunk.content:
                    full_text += chunk.content

        try:
            await _stream_with_model(llm)
        except Exception as stream_err:
            print(f"[Voice Chat] Fallback a voice_fallback_llm por error en modelo primario: {stream_err}")
            await _stream_with_model(voice_fallback_llm)

        ai_response = clean_text_for_tts(full_text) or ("Understood." if request.language == "en" else "Entendido.")

        # Si el usuario ya salió de AX_voice, no se genera audio (ahorra cuota de ElevenLabs)
        await ensure_connected(http_request)

        # ── 2. TTS CON PROSODIA CONTINUA (SIN CORTES POR ORACIÓN) ───────────
        user_usage = get_user_tts_usage(user_id, user=user)
        is_quota_locked = bool(user_usage.get("exhausted")) or user_usage["chars_used"] >= MAX_CHARS
        if is_quota_locked:
            raise HTTPException(
                status_code=429,
                detail="Cuota de 10,000 caracteres de voz agotada.",
            )

        use_mock_tts = bool(request.use_mock_tts)
        audio_data = b""

        if not use_mock_tts:
            response_len = len(ai_response)
            eleven_api_key = os.getenv("ELEVENLABS_API_KEY")

            if eleven_api_key:
                try:
                    # Una sola síntesis continua para preservar entonación, pausas y naturalidad
                    audio_data = await tts_elevenlabs_sentence(ai_response, eleven_api_key, request.language)

                    new_total = min(MAX_CHARS, user_usage["chars_used"] + response_len)
                    reached_limit = new_total >= MAX_CHARS or (MAX_CHARS - new_total < 40)
                    user_usage = update_user_tts_usage(
                        user_id,
                        MAX_CHARS if reached_limit else new_total,
                        user_usage["start_time"],
                        exhausted=reached_limit,
                        reset_at=(time.time() + RESET_SECONDS) if reached_limit else user_usage.get("reset_at"),
                        user=user,
                    )
                except Exception as e:
                    print(f"Error técnico con ElevenLabs, usando edge_tts: {e}")
                    use_mock_tts = True
            else:
                print("Falta ELEVENLABS_API_KEY. Usando edge_tts.")
                use_mock_tts = True

        if use_mock_tts:
            await ensure_connected(http_request)
            audio_data = await tts_edge_sentence(ai_response, request.language)

        # AX Voice es exclusivamente conversacional (sin apertura automática de URLs)
        url_to_open = None

        # ── 3. RESPUESTA ─────────────────────────────────────────────────────
        audio_base64 = base64.b64encode(audio_data).decode("utf-8")
        used_engine = "edge" if use_mock_tts else "elevenlabs"

        user_usage = get_user_tts_usage(user_id, user=user)
        current_time = time.time()
        reset_at = float(user_usage.get("reset_at") or (user_usage["start_time"] + RESET_SECONDS))
        time_until_reset = max(0.0, reset_at - current_time)
        hours_until_reset = round(time_until_reset / 3600.0, 1)
        available_chars = 0 if user_usage.get("exhausted") else max(0, MAX_CHARS - user_usage["chars_used"])

        return {
            "status": "success",
            "reply": ai_response,
            "audio_base64": audio_base64,
            "used_engine": used_engine,
            "chars_used": user_usage["chars_used"],
            "max_chars": MAX_CHARS,
            "available_chars": available_chars,
            "hours_until_reset": hours_until_reset,
            "reset_at": reset_at,
            "exhausted": bool(user_usage.get("exhausted")),
            "url_to_open": url_to_open
        }
    except ClientDisconnected:
        if action_task and not action_task.done():
            action_task.cancel()
        # 499: el cliente cerró la conexión (nadie recibirá esta respuesta)
        raise HTTPException(status_code=499, detail="Cliente desconectado.")
    except HTTPException:
        raise
    except Exception as e:
        if action_task and not action_task.done():
            action_task.cancel()
        raise HTTPException(status_code=500, detail=f"Error en el servidor: {str(e)}")

@app.post("/api/voice_chat/stream")
async def process_voice_chat_stream(request: ChatRequest, http_request: Request, user: AuthUser = Depends(get_optional_user)):
    """
    Streaming SSE para AX Voice:
    - Orquesta Router (.md) + Memory Agent.
    - Agrupa tokens en bloques conversacionales naturales (>= 90 chars en fin de oración)
      para sintetizar audio sin cortar la prosodia y enviarlo por chunks en tiempo real.
    """
    user_id = resolve_user_id(user, request.user_id)
    check_rate_limit(f"voice:{user_id}", limit=30, window_seconds=60)

    langchain_msgs = []
    for msg in request.messages:
        role = msg.role.lower()
        if role == "user":
            langchain_msgs.append(HumanMessage(content=msg.content))
        elif role in ["ai", "assistant"]:
            langchain_msgs.append(AIMessage(content=msg.content))

    if not langchain_msgs:
        raise HTTPException(status_code=400, detail="El historial está vacío.")

    user_usage = get_user_tts_usage(user_id, user=user)
    is_quota_locked = bool(user_usage.get("exhausted")) or user_usage["chars_used"] >= MAX_CHARS
    if is_quota_locked:
        current_time = time.time()
        reset_at = float(user_usage.get("reset_at") or (user_usage["start_time"] + RESET_SECONDS))
        hours_until_reset = round(max(0.0, reset_at - current_time) / 3600.0, 1)
        async def _quota_err_stream():
            payload = {
                "type": "quota_exhausted",
                "exhausted": True,
                "chars_used": MAX_CHARS,
                "max_chars": MAX_CHARS,
                "available_chars": 0,
                "hours_until_reset": hours_until_reset,
                "reset_at": reset_at,
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        return StreamingResponse(
            _quota_err_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    resolved_name = request.user_name or (user.email.split("@")[0] if user and user.email else None)
    language = request.language or "es"
    messages = await run_in_threadpool(prepare_voice_messages, langchain_msgs, language, resolved_name)

    async def event_stream():
        try:
            user_usage = get_user_tts_usage(user_id, user=user)
            is_quota_locked_inner = bool(user_usage.get("exhausted")) or user_usage["chars_used"] >= MAX_CHARS
            use_mock_tts = bool(request.use_mock_tts)
            eleven_api_key = os.getenv("ELEVENLABS_API_KEY")

            if not use_mock_tts and not eleven_api_key:
                use_mock_tts = True

            full_text = ""
            clause_buffer = ""
            chunk_index = 0
            chars_consumed_now = 0

            async def _synth_and_emit(text_block: str):
                nonlocal use_mock_tts, user_usage, chunk_index, chars_consumed_now
                clean_block = clean_text_for_tts(text_block)
                if not clean_block:
                    return None

                if await http_request.is_disconnected():
                    raise ClientDisconnected()

                audio_bytes = b""
                if not use_mock_tts and eleven_api_key:
                    try:
                        audio_bytes = await tts_elevenlabs_sentence(clean_block, eleven_api_key, language)
                        chars_consumed_now += len(clean_block)
                    except Exception as tts_err:
                        print(f"[Voice Stream] ElevenLabs fallback técnico a Edge TTS: {tts_err}")
                        use_mock_tts = True

                if use_mock_tts or not audio_bytes:
                    audio_bytes = await tts_edge_sentence(clean_block, language)

                b64 = base64.b64encode(audio_bytes).decode("utf-8")
                payload = {
                    "type": "audio_chunk",
                    "index": chunk_index,
                    "text": clean_block,
                    "audio_base64": b64,
                }
                chunk_index += 1
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            async def _run_stream(target_llm):
                nonlocal full_text, clause_buffer
                async for token_chunk in target_llm.astream(messages):
                    if await http_request.is_disconnected():
                        raise ClientDisconnected()
                    token = token_chunk.content or ""
                    if not token:
                        continue
                    full_text += token
                    clause_buffer += token
                    # Emitir solo cuando hay un bloque natural suficiente (>= 90 chars y fin de oración)
                    if len(clause_buffer) >= 90 and re.search(r'[.!?…]\s*$', clause_buffer):
                        to_emit = clause_buffer
                        clause_buffer = ""
                        sse_line = await _synth_and_emit(to_emit)
                        if sse_line:
                            yield sse_line

            try:
                async for line in _run_stream(llm):
                    yield line
            except ClientDisconnected:
                return
            except Exception as primary_err:
                print(f"[Voice Stream] Fallback a voice_fallback_llm: {primary_err}")
                full_text = ""
                clause_buffer = ""
                async for line in _run_stream(voice_fallback_llm):
                    yield line

            if clause_buffer.strip():
                sse_line = await _synth_and_emit(clause_buffer)
                if sse_line:
                    yield sse_line

            # Persistir consumo de ElevenLabs si hubo caracteres consumidos
            if chars_consumed_now > 0:
                new_total = user_usage["chars_used"] + chars_consumed_now
                reached_limit = new_total >= MAX_CHARS or (MAX_CHARS - new_total < 40)
                user_usage = update_user_tts_usage(
                    user_id,
                    MAX_CHARS if reached_limit else new_total,
                    user_usage["start_time"],
                    exhausted=reached_limit,
                    reset_at=(time.time() + RESET_SECONDS) if reached_limit else user_usage.get("reset_at"),
                    user=user,
                )
            elif not is_quota_locked_inner and not use_mock_tts and eleven_api_key and user_usage["chars_used"] >= MAX_CHARS:
                user_usage = update_user_tts_usage(
                    user_id,
                    MAX_CHARS,
                    user_usage["start_time"],
                    exhausted=True,
                    reset_at=time.time() + RESET_SECONDS,
                    user=user,
                )

            user_usage = get_user_tts_usage(user_id, user=user)
            current_time = time.time()
            reset_at = float(user_usage.get("reset_at") or (user_usage["start_time"] + RESET_SECONDS))
            hours_until_reset = round(max(0.0, reset_at - current_time) / 3600.0, 1)
            available_chars = 0 if user_usage.get("exhausted") else max(0, MAX_CHARS - user_usage["chars_used"])

            done_payload = {
                "type": "done",
                "reply": clean_text_for_tts(full_text),
                "used_engine": "edge" if use_mock_tts else "elevenlabs",
                "chars_used": user_usage["chars_used"],
                "max_chars": MAX_CHARS,
                "available_chars": available_chars,
                "hours_until_reset": hours_until_reset,
                "reset_at": reset_at,
                "exhausted": bool(user_usage.get("exhausted")),
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
        except ClientDisconnected:
            return
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@app.get("/api/tts_status")
async def get_tts_status(user_id: Optional[str] = "default_user", user: AuthUser = Depends(get_optional_user)):
    user_id = resolve_user_id(user, user_id)
    user_usage = get_user_tts_usage(user_id, user=user)
    current_time = time.time()

    eleven_api_key = os.getenv("ELEVENLABS_API_KEY")
    chars_used = user_usage.get("chars_used", 0)
    exhausted = bool(user_usage.get("exhausted")) or chars_used >= MAX_CHARS
    available_chars = 0 if exhausted else max(0, MAX_CHARS - chars_used)
    active_engine = "elevenlabs" if (eleven_api_key and not exhausted and available_chars > 0) else "edge"

    reset_at = float(user_usage.get("reset_at") or (user_usage.get("start_time", current_time) + RESET_SECONDS))
    time_until_reset = max(0.0, reset_at - current_time)
    hours_until_reset = round(time_until_reset / 3600.0, 1)

    return {
        "status": "success",
        "used_engine": active_engine,
        "chars_used": chars_used,
        "max_chars": MAX_CHARS,
        "available_chars": available_chars,
        "hours_until_reset": hours_until_reset,
        "reset_at": reset_at,
        "exhausted": exhausted,
    }

# ── ENDPOINTS DE GENERACIÓN Y ENTRENAMIENTO QLORA ──────────────────────────────

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB por archivo de conocimiento
MAX_DATASET_EXAMPLES = 200

class GenerateDatasetRequest(BaseModel):
    personality_info: Optional[str] = ""
    business_info: Optional[str] = ""
    num_examples: Optional[int] = 25

def _clamp_examples(n: Optional[int]) -> int:
    return max(1, min(int(n or 25), MAX_DATASET_EXAMPLES))

async def _read_upload_limited(upload: UploadFile) -> bytes:
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"El archivo {upload.filename} supera el límite de 10 MB.")
    return content

@app.post("/api/train/generate_dataset")
async def generate_dataset_endpoint(
    personality_text: Optional[str] = Form(""),
    business_text: Optional[str] = Form(""),
    num_examples: Optional[int] = Form(25),
    personality_file: Optional[UploadFile] = File(None),
    business_file: Optional[UploadFile] = File(None),
    user: AuthUser = Depends(get_current_user),
):
    check_rate_limit(f"dataset:{resolve_user_id(user)}", limit=6, window_seconds=60)
    try:
        final_personality = personality_text or ""
        final_business = business_text or ""

        if personality_file:
            bytes_content = await _read_upload_limited(personality_file)
            extracted = await run_in_threadpool(extract_text_from_file_bytes, personality_file.filename, bytes_content)
            if extracted:
                final_personality += f"\n\n[Archivo Personalidad: {personality_file.filename}]\n" + extracted

        if business_file:
            bytes_content = await _read_upload_limited(business_file)
            extracted = await run_in_threadpool(extract_text_from_file_bytes, business_file.filename, bytes_content)
            if extracted:
                final_business += f"\n\n[Archivo Negocio: {business_file.filename}]\n" + extracted

        if not final_personality.strip() and not final_business.strip():
            raise HTTPException(status_code=400, detail="Debes proporcionar al menos información del negocio o de personalidad.")

        dataset = await run_in_threadpool(
            generate_dataset_with_groq,
            personality_info=final_personality,
            business_info=final_business,
            num_examples=_clamp_examples(num_examples),
        )

        return {
            "status": "success",
            "count": len(dataset),
            "dataset": dataset
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generando dataset sintético: {str(e)}")


@app.post("/api/train/generate_dataset_json")
async def generate_dataset_json_endpoint(req: GenerateDatasetRequest, user: AuthUser = Depends(get_current_user)):
    check_rate_limit(f"dataset:{resolve_user_id(user)}", limit=6, window_seconds=60)
    try:
        if not (req.personality_info or "").strip() and not (req.business_info or "").strip():
            raise HTTPException(status_code=400, detail="Debes proporcionar información de personalidad o del negocio.")

        dataset = await run_in_threadpool(
            generate_dataset_with_groq,
            personality_info=req.personality_info,
            business_info=req.business_info,
            num_examples=_clamp_examples(req.num_examples),
        )

        return {
            "status": "success",
            "count": len(dataset),
            "dataset": dataset
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generando dataset sintético: {str(e)}")


class DatasetItem(BaseModel):
    instruction: Optional[str] = "Eres un asistente virtual de IA."
    input: Optional[str] = ""
    output: Optional[str] = ""

class TrainRequest(BaseModel):
    model_name: Optional[str] = "unsloth/Qwen2.5-0.5B-Instruct"
    dataset: List[DatasetItem] = []

# Solo se permiten modelos base del catálogo (evita descargar repos arbitrarios en la GPU)
ALLOWED_BASE_MODEL_PATTERN = re.compile(r"^unsloth/[A-Za-z0-9._-]+$")
MAX_TRAIN_ROWS = 2000


@app.post("/api/train")
async def start_training(req: TrainRequest, user: AuthUser = Depends(get_current_user)):
    user_id = resolve_user_id(user)
    target_model = req.model_name or "unsloth/Qwen2.5-0.5B-Instruct"
    if not ALLOWED_BASE_MODEL_PATTERN.match(target_model):
        raise HTTPException(status_code=400, detail="Modelo base no permitido.")
    if len(req.dataset) > MAX_TRAIN_ROWS:
        raise HTTPException(status_code=413, detail=f"El dataset supera el máximo de {MAX_TRAIN_ROWS} ejemplos.")
    if not training_jobs.is_running(user_id):
        check_rate_limit(f"train:{user_id}", limit=5, window_seconds=600, message="Has iniciado demasiados entrenamientos. Espera unos minutos.")

    dataset_list = [item.model_dump() for item in req.dataset] if req.dataset else []
    return training_jobs.start(user_id, target_model, dataset_list)

@app.get("/api/train/status")
async def get_train_status(user: AuthUser = Depends(get_current_user)):
    # Cada consulta actúa como heartbeat: si la página deja de consultar, el job se cancela solo
    return training_jobs.get_status(resolve_user_id(user))


@app.post("/api/train/reset")
@app.get("/api/train/reset")
async def reset_train_status(user: AuthUser = Depends(get_current_user)):
    # Cancela ÚNICAMENTE el entrenamiento de este usuario (su subproceso `modal run` y su app efímera).
    # Ya no se ejecuta `modal app stop` global, que apagaba la inferencia de todos los usuarios.
    return training_jobs.reset(resolve_user_id(user))


def _find_gguf_files(directory: str) -> List[str]:
    found = []
    for root, dirs, files in os.walk(directory):
        for f in files:
            if f.endswith(".gguf"):
                found.append(os.path.join(root, f))
    return found


def _fetch_user_gguf(user_id: str) -> List[str]:
    """Busca el .gguf del usuario en disco y, si no existe, lo descarga de SU ruta en el volumen."""
    downloads_dir = user_downloads_dir(user_id)
    os.makedirs(downloads_dir, exist_ok=True)

    gguf_files = _find_gguf_files(downloads_dir)
    if gguf_files:
        return gguf_files

    modal_path = get_modal_cmd()
    model_dir = user_model_dir(user_id)
    for remote_path in (f"{model_dir}_gguf", model_dir):
        try:
            cmd = [modal_path, "volume", "get", MODAL_VOLUME, remote_path, downloads_dir + os.sep]
            subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True, timeout=600)
            gguf_files = _find_gguf_files(downloads_dir)
            if gguf_files:
                return gguf_files
        except Exception as e:
            print(f"Error descargando desde Modal volume {remote_path}: {e}")
    return []


@app.get("/api/train/download")
async def download_trained_model(user: AuthUser = Depends(get_current_user)):
    """
    Descarga o sirve el archivo .gguf del modelo entrenado POR ESTE USUARIO.
    Si el archivo no existe localmente en ./downloads/<uid>, intenta bajarlo desde su ruta en el volumen de Modal.
    """
    user_id = resolve_user_id(user)
    check_rate_limit(f"download:{user_id}", limit=10, window_seconds=600)
    gguf_files = await run_in_threadpool(_fetch_user_gguf, user_id)

    if not gguf_files:
        raise HTTPException(status_code=404, detail="No se encontró ningún modelo .gguf entrenado disponible para descargar.")

    target_file = gguf_files[0]
    filename = os.path.basename(target_file)
    return FileResponse(path=target_file, filename=filename, media_type="application/octet-stream")


class TestChatRequest(BaseModel):
    prompt: str
    instruction: Optional[str] = "Responder la duda del cliente."
    history: Optional[List[Dict[str, str]]] = None

@app.post("/api/train/test_chat")
async def test_chat_trained_model(req: TestChatRequest, user: AuthUser = Depends(get_current_user)):
    """
    Realiza inferencia en tiempo real sobre el modelo entrenado por ESTE usuario en Modal.
    """
    user_id = resolve_user_id(user)
    check_rate_limit(f"test_chat:{user_id}", limit=30, window_seconds=60)
    try:
        import modal
        f = modal.Function.from_name(MODAL_APP_NAME, "inferir_modelo_remote")
        try:
            response_text = await f.remote.aio(
                req.prompt,
                req.instruction or "Responder la duda del cliente de forma amable y concisa.",
                safe_user_id(user_id),
                req.history,
            )
        except Exception as call_err:
            err_msg = str(call_err)
            if "takes from 1 to 2 positional arguments" in err_msg or "positional arguments" in err_msg:
                # Fallback retrocompatible con la app actualmente desplegada en la nube de Modal
                response_text = await f.remote.aio(
                    req.prompt,
                    req.instruction or "Responder la duda del cliente de forma amable y concisa.",
                )
            else:
                raise call_err
        return {"status": "success", "response": response_text}
    except Exception as e:
        print(f"Error en inferencia de prueba con Modal: {e}")
        return {"status": "error", "response": f"Error al consultar el modelo en Modal: {str(e)}"}
# ═══════════════════════════════════════════════════════════════════════════
# AX_LIBRARYMODEL — OPEN-WEIGHTS & HUGGING FACE DOWNLOAD BRIDGE ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════

# IDs de Hugging Face: "owner/repo" con caracteres seguros (evita path traversal / SSRF)
HF_MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
HF_FILENAME_PATTERN = re.compile(r"^(?!.*\.\.)[A-Za-z0-9._/-]+$")

def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"

@app.get("/api/library/catalog")
async def get_library_catalog():
    """Retorna el catálogo curado de modelos open-weights."""
    return {"status": "success", "models": get_curated_open_weights_catalog()}

@app.get("/api/library/search")
async def search_library_models(request: Request, q: Optional[str] = "", filter_tag: Optional[str] = "gguf", limit: Optional[int] = 24):
    """Busca modelos en tiempo real en la API de Hugging Face."""
    check_rate_limit(f"lib_search:{_client_key(request)}", limit=60, window_seconds=60)
    safe_limit = max(1, min(int(limit or 24), 100))
    results = await run_in_threadpool(search_huggingface_models, query=q or "", filter_tag=filter_tag or "gguf", limit=safe_limit)
    return {"status": "success", "models": results}

@app.get("/api/library/files")
async def get_library_model_files(model_id: str, request: Request):
    """Obtiene los archivos descargables de pesos (.gguf, .safetensors) para un modelo específico."""
    if not HF_MODEL_ID_PATTERN.match(model_id or ""):
        raise HTTPException(status_code=400, detail="model_id inválido.")
    check_rate_limit(f"lib_files:{_client_key(request)}", limit=60, window_seconds=60)
    files = await run_in_threadpool(get_huggingface_model_files, model_id=model_id)
    return {"status": "success", "model_id": model_id, "files": files}

@app.get("/api/library/download_proxy")
async def download_model_weight_proxy(model_id: str, filename: str, request: Request):
    """
    Actúa como puente de descarga (proxy streaming) directamente desde Hugging Face hacia el usuario final.
    """
    if not HF_MODEL_ID_PATTERN.match(model_id or "") or not HF_FILENAME_PATTERN.match(filename or ""):
        raise HTTPException(status_code=400, detail="Parámetros de descarga inválidos.")
    check_rate_limit(f"lib_dl:{_client_key(request)}", limit=20, window_seconds=600)
    try:
        import requests
        target_url = f"{HF_RESOLVE_BASE}/{model_id}/resolve/main/{filename}"
        headers = {"User-Agent": "AXGLYNNE-Core/1.0"}

        req = await run_in_threadpool(requests.get, target_url, stream=True, headers=headers, timeout=15)
        if req.status_code != 200:
            req.close()
            raise HTTPException(status_code=req.status_code, detail=f"No se pudo acceder al archivo en Hugging Face ({req.status_code})")

        content_type = req.headers.get("content-type", "application/octet-stream")
        content_length = req.headers.get("content-length")

        def iter_file():
            # Generador síncrono: Starlette lo itera en un threadpool. Si el usuario cancela la
            # descarga, el generador se cierra y se libera la conexión con Hugging Face.
            try:
                for chunk in req.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        yield chunk
            finally:
                req.close()

        safe_name = os.path.basename(filename).replace('"', "")
        response_headers = {
            "Content-Disposition": f'attachment; filename="{safe_name}"'
        }
        if content_length:
            response_headers["Content-Length"] = content_length

        return StreamingResponse(
            iter_file(),
            media_type=content_type,
            headers=response_headers
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error en proxy de descarga de modelo: {e}")
        raise HTTPException(status_code=500, detail=f"Error en puente de descarga GLYNNE: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    # Render asigna dinámicamente un puerto a través de la variable de entorno PORT
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False, proxy_headers=True, forwarded_allow_ips="*")
