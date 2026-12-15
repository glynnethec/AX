from fastapi import APIRouter, HTTPException, Header, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
import os
import json
import threading
import requests
from .nvidia_provider import NVIDIAProviderEngine, get_available_models
from core.auth import SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_SERVICE_ROLE_KEY, verify_token
from core.rate_limit import check_rate_limit

router = APIRouter(prefix="/api/v1", tags=["GLYNNE Models Provider (build.nvidia.com Gateway)"])

engine = NVIDIAProviderEngine()

class Message(BaseModel):
    role: str
    # Admite texto plano o contenido multimodal (lista de partes texto/imagen, formato OpenAI)
    content: Union[str, List[Dict[str, Any]]]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048
    stream: Optional[bool] = False
    top_p: Optional[float] = None

SUPABASE_KEY = SUPABASE_ANON_KEY

# Claves demo del playground. Solo se aceptan si la petición trae además una sesión válida
# de la plataforma (header X-Glynne-User-Token), o si ALLOW_PUBLIC_DEMO_KEYS=true.
DEMO_KEYS = {"gly_sub_live_demo_key_99", "gly_sub_live_a8f9c2d1e4b56789"}
ALLOW_PUBLIC_DEMO_KEYS = os.getenv("ALLOW_PUBLIC_DEMO_KEYS", "false").strip().lower() in ("1", "true", "yes")
DEMO_RPM = 20


def _lookup_sub_api_key(token: str, user_jwt: Optional[str]) -> requests.Response:
    """
    Consulta la tabla `sub_api_keys`. Usa la service-role key si está configurada (atraviesa RLS);
    si no, usa el JWT del usuario logueado (RLS de propietario) o la anon key como último recurso.
    """
    if SUPABASE_SERVICE_ROLE_KEY:
        bearer = SUPABASE_SERVICE_ROLE_KEY
        apikey = SUPABASE_SERVICE_ROLE_KEY
    else:
        bearer = user_jwt or SUPABASE_KEY
        apikey = SUPABASE_KEY
    return requests.get(
        f"{SUPABASE_URL}/rest/v1/sub_api_keys",
        params={"api_key": f"eq.{token}", "select": "*"},
        headers={"apikey": apikey, "Authorization": f"Bearer {bearer}"},
        timeout=5,
    )


async def verify_sub_api_key(
    authorization: Optional[str] = Header(None),
    x_glynne_user_token: Optional[str] = Header(None),
) -> Dict[str, Any]:
    """
    Verifica que la petición contenga una Sub-API Key válida.
    Valida en tiempo real contra la tabla `sub_api_keys` de Supabase:
    1. Existencia del token y usuario asociado.
    2. Estado de la clave (activa vs revocada).
    3. Cuota de tokens disponible.
    4. Límite de peticiones por minuto (rate_limit_rpm) configurado en la clave.
    La verificación es fail-closed: si no se puede comprobar la clave, la petición se rechaza.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Header Authorization faltante o inválido. Formato esperado: Bearer gly_sub_live_..."
        )
    token = authorization.replace("Bearer ", "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Sub-API Key vacía.")

    # Claves predeterminadas de prueba o demo (solo para usuarios logueados en el playground)
    if token in DEMO_KEYS or token.startswith("gly_test_"):
        platform_user = await verify_token(x_glynne_user_token) if x_glynne_user_token else None
        if not platform_user and not ALLOW_PUBLIC_DEMO_KEYS:
            raise HTTPException(status_code=401, detail="Las claves demo solo funcionan dentro del playground de GLYNNE. Crea tu propia Sub-API Key.")
        check_rate_limit(f"demo:{platform_user.id if platform_user else token}", limit=DEMO_RPM, window_seconds=60)
        return {
            "id": None,
            "api_key": token,
            "name": "Demo Test Key",
            "tokens_used": 0,
            "monthly_quota": 5000000,
            "status": "active"
        }

    # Consulta a Supabase REST API
    try:
        res = await run_in_threadpool(_lookup_sub_api_key, token, x_glynne_user_token)
    except requests.RequestException:
        raise HTTPException(status_code=503, detail="No se pudo verificar la Sub-API Key en este momento. Intenta de nuevo.")

    if res.status_code != 200:
        raise HTTPException(status_code=503, detail="Error de verificación de Sub-API Key.")

    records = res.json()
    if not records:
        raise HTTPException(status_code=401, detail="Sub-API Key no registrada o inválida en la base de datos de GLYNNE.")

    record = records[0]
    status = record.get("status", "active")
    if status == "revoked":
        raise HTTPException(status_code=403, detail="Esta Sub-API Key ha sido revocada o desactivada por el usuario.")

    tokens_used = record.get("tokens_used") or 0
    monthly_quota = record.get("monthly_quota") or 5000000
    if tokens_used >= monthly_quota:
        raise HTTPException(
            status_code=429,
            detail=f"Cuota mensual de tokens agotada para esta Sub-API Key ({tokens_used:,} / {monthly_quota:,} tokens consumidos)."
        )

    rpm = record.get("rate_limit_rpm") or 120
    check_rate_limit(f"subkey:{record.get('id') or token}", limit=int(rpm), window_seconds=60,
                     message=f"Límite de {rpm} solicitudes por minuto alcanzado para esta Sub-API Key.")
    return record

@router.options("/chat/completions")
async def chat_completions_options():
    return JSONResponse(
        content={"status": "ok"},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization, X-NVIDIA-API-KEY, X-Glynne-User-Token",
        },
    )

@router.get("/models")
async def list_models():
    """
    Retorna el catálogo de modelos disponibles en formato OpenAI /v1/models.
    """
    raw_models = get_available_models()
    formatted_data = []
    for item in raw_models:
        formatted_data.append({
            "id": item["id"],
            "object": "model",
            "created": 1735689600,
            "owned_by": "axglynne-ai",
            "permission": [],
            "root": item["id"],
            "parent": None,
            "description": item["description"],
            "context_length": item["context_length"],
        })
    return {
        "object": "list",
        "data": formatted_data
    }

_usage_lock = threading.Lock()


def _record_token_usage(sub_key: Optional[Dict[str, Any]], tokens_used: int):
    """Actualiza de forma segura el conteo de tokens consumidos en Supabase."""
    if not isinstance(sub_key, dict) or not sub_key.get("id"):
        return
    key_id = sub_key["id"]
    delta = max(1, int(tokens_used))
    auth_key = SUPABASE_SERVICE_ROLE_KEY or SUPABASE_KEY
    headers = {
        "apikey": auth_key,
        "Authorization": f"Bearer {auth_key}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }
    try:
        with _usage_lock:
            current_used = sub_key.get("tokens_used") or 0
            try:
                read_res = requests.get(
                    f"{SUPABASE_URL}/rest/v1/sub_api_keys",
                    params={"id": f"eq.{key_id}", "select": "tokens_used"},
                    headers={"apikey": auth_key, "Authorization": f"Bearer {auth_key}"},
                    timeout=3,
                )
                if read_res.status_code == 200 and read_res.json():
                    current_used = read_res.json()[0].get("tokens_used") or 0
            except Exception:
                pass

            new_tokens = current_used + delta
            requests.patch(
                f"{SUPABASE_URL}/rest/v1/sub_api_keys?id=eq.{key_id}",
                headers=headers,
                json={"tokens_used": new_tokens},
                timeout=3,
            )
            sub_key["tokens_used"] = new_tokens
    except Exception as patch_err:
        print(f"[GLYNNE Gateway] Aviso: No se pudo actualizar conteo de tokens en Supabase: {patch_err}")


@router.post("/chat/completions")
async def create_chat_completion(
    req: ChatCompletionRequest,
    sub_key: Dict[str, Any] = Depends(verify_sub_api_key),
    x_nvidia_api_key: Optional[str] = Header(None)
):
    """
    Gateway Proxy de inferencia de modelos NVIDIA.
    Recibe la petición del cliente y la redirige de forma transparente a build.nvidia.com.
    Audita el consumo de tokens en tiempo real en la base de datos de Supabase tanto en sync como en streaming.
    """
    messages_payload = [{"role": msg.role, "content": msg.content} for msg in req.messages]

    if req.stream:
        # Respuesta en Streaming SSE
        def event_generator():
            accumulated_tokens = 0
            prompt_estimate = sum(len(str(m.get("content", ""))) for m in messages_payload) // 4
            try:
                for chunk in engine.stream_chat_completion(
                    model=req.model,
                    messages=messages_payload,
                    temperature=req.temperature or 0.7,
                    max_tokens=req.max_tokens or 2048,
                    top_p=req.top_p,
                    override_key=x_nvidia_api_key,
                ):
                    # Extraer usage reportado si NVIDIA lo envía en el chunk final
                    if "usage" in chunk:
                        try:
                            clean = chunk.strip()
                            if clean.startswith("data:"):
                                clean = clean[5:].strip()
                            data_obj = json.loads(clean)
                            if isinstance(data_obj, dict) and "usage" in data_obj and data_obj["usage"]:
                                reported = data_obj["usage"].get("total_tokens")
                                if reported:
                                    accumulated_tokens = int(reported)
                        except Exception:
                            pass
                    else:
                        accumulated_tokens += 1
                    yield chunk
            except Exception as e:
                err_payload = json.dumps({"error": str(e)})
                yield f"data: {err_payload}\n\n"
            finally:
                final_usage = accumulated_tokens if accumulated_tokens > 5 else max(15, prompt_estimate + accumulated_tokens)
                _record_token_usage(sub_key, final_usage)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Powered-By": "AXGLYNNE Model Provider Engine",
                "Server": "GLYNNE-AI-Gateway/1.0",
                "Access-Control-Allow-Origin": "*",
            }
        )

    # Respuesta Síncrona JSON
    try:
        response_data = await run_in_threadpool(
            engine.create_chat_completion,
            model=req.model,
            messages=messages_payload,
            temperature=req.temperature or 0.7,
            max_tokens=req.max_tokens or 2048,
            stream=False,
            top_p=req.top_p,
            override_key=x_nvidia_api_key,
        )

        # Actualizar consumo de tokens en Supabase de forma asíncrona fuera del loop
        used_tokens = response_data.get("usage", {}).get("total_tokens", 150)
        await run_in_threadpool(_record_token_usage, sub_key, used_tokens)

        return JSONResponse(
            content=response_data,
            headers={
                "X-Powered-By": "AXGLYNNE Model Provider Engine",
                "Server": "GLYNNE-AI-Gateway/1.0",
                "Access-Control-Allow-Origin": "*",
            }
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        raise HTTPException(status_code=502, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno en GLYNNE AI Gateway: {str(e)}")

@router.get("/provider/health")
async def provider_health():
    """
    Verifica el estado del módulo Models Provider y las credenciales del .env.
    """
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    has_key = bool(nvidia_key and len(nvidia_key) > 5)
    return {
        "status": "active" if has_key else "configured_without_api_key",
        "nvidia_key_present": has_key,
        "supported_models_count": len(get_available_models()),
        "base_url": os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    }
