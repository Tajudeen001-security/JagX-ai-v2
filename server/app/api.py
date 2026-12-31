"""JagX v13 — FastAPI surface.

REST + SSE. The chat and council endpoints stream typed events that the UI
renders as the activity timeline.
"""

from __future__ import annotations

import json
import os
import logging
import secrets
import threading
import time
import uuid

import httpx
from typing import Any, Optional

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from . import (
    agent, council, db, evals, goals, guard, llm, memory, sandbox, security,
    selfimprove, tools,
)
from .config import APP_NAME, VERSION, settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("jagx.api")

router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
# auth dependency
# ---------------------------------------------------------------------------
def _supabase_user_from_token(token: str) -> Optional[dict]:
    """Verify the browser's Supabase session, then map its verified email to a JagX AI account."""
    if not settings.supabase_url or not settings.supabase_anon_key:
        return None
    try:
        response = httpx.get(
            settings.supabase_url.rstrip("/") + "/auth/v1/user",
            headers={"apikey": settings.supabase_anon_key, "Authorization": f"Bearer {token}"},
            timeout=8.0,
        )
        if response.status_code != 200:
            return None
        identity = response.json()
        email = str(identity.get("email") or "").strip().lower()
        if not email:
            return None
        user = db.get_user_by_email(email)
        if user:
            return user
        # Supabase has already verified this identity. Create a JagX-side account
        # with an unguessable password so existing per-user tools can use its ID.
        try:
            return db.create_user(email, security.hash_password(secrets.token_urlsafe(48)))
        except Exception:
            # Handle two simultaneous first requests for the same account.
            return db.get_user_by_email(email)
    except (httpx.HTTPError, ValueError, TypeError):
        logger.exception("Supabase session verification failed")
        return None


def current_user(authorization: str = Header(default="")) -> dict:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    payload = security.decode_token(token)
    if payload:
        user = db.get_user(payload.get("sub", ""))
        if user:
            return user
    # JagX AI's web app authenticates with Supabase. Verify the access token
    # with Supabase Auth; never trust a client-supplied user ID or email.
    user = _supabase_user_from_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid, expired, or unverified session.")
    return user


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
class SignupBody(BaseModel):
    email: str
    password: str


class LoginBody(BaseModel):
    email: str
    password: str


class ChatBody(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    mode: str = "loop"  # loop | council
    model: str = ""
    history: list[dict] = Field(default_factory=list)


class ConversationPatch(BaseModel):
    title: str


class MemoryBody(BaseModel):
    content: str
    layer: str = "semantic"
    tags: str = ""


class GoalBody(BaseModel):
    title: str
    success_criterion: str = ""
    priority: int = 3
    budget: int = 20


class GoalPatch(BaseModel):
    title: Optional[str] = None
    success_criterion: Optional[str] = None
    status: Optional[str] = None
    priority: Optional[int] = None
    budget: Optional[int] = None


class VariantBody(BaseModel):
    task_class: str
    name: str
    body: str


class EvalBody(BaseModel):
    name: str
    cases: list[dict] = Field(default_factory=list)


class ToolRunBody(BaseModel):
    name: str
    arguments: dict = Field(default_factory=dict)


class ApprovalBody(BaseModel):
    status: str  # approved | rejected


# ---------------------------------------------------------------------------
# health & meta
# ---------------------------------------------------------------------------
@router.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "app": APP_NAME,
        "version": VERSION,
        "llm": llm.health(),
        "sandbox": sandbox.status(),
        "embeddings": memory.stats("__probe__")["embedding_backend"],
        "storage": db.storage_status(),
        "integrations": {
            "jagx_mail": {
                "configured": bool(settings.jagx_mail_api_url and settings.jagx_mail_api_key),
                "allowed_user_scope_configured": bool(settings.jagx_mail_allowed_user_ids),
                "access": "authenticated_user_mailbox_only",
            },
            "jagx_connect": {
                "configured": bool(settings.jagx_connect_supabase_url and settings.jagx_connect_anon_key),
                "access": "public_read_only",
            },
            "x": {
                "configured": bool(settings.x_api_bearer_token),
                "access": "official_api_v2_public_search",
            },
        },
        "jwt_secret_is_default": getattr(settings, "jwt_is_default", False),
    }


@router.get("/config")
def config() -> dict:
    return {
        "app": APP_NAME,
        "version": VERSION,
        "providers": settings.provider_status(),
        "local_first": True,
        "modes": ["loop", "council"],
        "tools": tools.describe(),
        "council": council.describe(),
        "guard": guard.describe(),
        "forge": selfimprove.describe(),
        "evals": evals.describe(),
        "goals": goals.describe(),
        "limits": {
            "max_steps": settings.max_steps,
            "max_tokens": settings.max_tokens,
            "critique_passes": settings.critique_passes,
        },
    }


# ---------------------------------------------------------------------------
# auth
# ---------------------------------------------------------------------------
@router.post("/auth/signup")
def signup(body: SignupBody) -> dict:
    if not settings.allow_signup:
        raise HTTPException(status_code=403, detail="Signups are disabled.")
    email = (body.email or "").strip().lower()
    if "@" not in email or len(email) < 5:
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    if db.get_user_by_email(email):
        raise HTTPException(status_code=409, detail="That email is already registered.")
    try:
        pw_hash = security.hash_password(body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    user = db.create_user(email, pw_hash)
    selfimprove.seed_variants(user["id"])
    evals.seed_suites(user["id"])
    return {"token": security.create_token(user["id"], user["email"]), "user": user}


@router.post("/auth/login")
def login(body: LoginBody) -> dict:
    user = db.get_user_by_email(body.email or "")
    if not user or not security.verify_password(body.password or "", user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    return {
        "token": security.create_token(user["id"], user["email"]),
        "user": {"id": user["id"], "email": user["email"]},
    }


@router.get("/auth/me")
def me(user: dict = Depends(current_user)) -> dict:
    return {"id": user["id"], "email": user["email"], "created_at": user["created_at"]}


# ---------------------------------------------------------------------------
# conversations
# ---------------------------------------------------------------------------
@router.get("/conversations")
def list_conversations(user: dict = Depends(current_user)) -> dict:
    return {"conversations": db.list_conversations(user["id"])}


@router.post("/conversations")
def create_conversation(user: dict = Depends(current_user)) -> dict:
    return db.create_conversation(user["id"])


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, user: dict = Depends(current_user)) -> dict:
    conv = db.get_conversation(user["id"], conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conv, "messages": db.list_messages(conversation_id)}


@router.patch("/conversations/{conversation_id}")
def patch_conversation(conversation_id: str, body: ConversationPatch, user: dict = Depends(current_user)) -> dict:
    if not db.get_conversation(user["id"], conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.rename_conversation(user["id"], conversation_id, body.title)
    return {"ok": True}


@router.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str, user: dict = Depends(current_user)) -> dict:
    if not db.get_conversation(user["id"], conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.delete_conversation(user["id"], conversation_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# chat (SSE)
# ---------------------------------------------------------------------------
def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _title_from(message: str) -> str:
    text = " ".join((message or "").split())
    return (text[:60] + "…") if len(text) > 60 else (text or "New task")


@router.post("/chat")
def chat(body: ChatBody, user: dict = Depends(current_user)) -> StreamingResponse:
    message = (body.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is empty.")

    user_settings = db.get_settings(user["id"])
    if body.model:
        user_settings["model"] = body.model

    conversation_id = body.conversation_id
    if conversation_id:
        if not db.get_conversation(user["id"], conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        conversation_id = db.create_conversation(user["id"], _title_from(message))["id"]

    # The browser may supply its locally retained conversation turns. Accept
    # only ordinary user/assistant text and bound it before passing to the model.
    history = []
    for item in (body.history or [])[-12:]:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            history.append({"role": role, "content": content.strip()[:8000]})
    if not history:
        history = db.list_messages(conversation_id)
    db.add_message(conversation_id, "user", message)

    mode = body.mode if body.mode in ("loop", "council") else "loop"
    run_id = db.create_run(conversation_id, user["id"], mode=mode)

    # --- Forge loop 3: pick a prompt variant for this task class ---------
    task_class, fragment = selfimprove.variant_prompt(user["id"], message)
    variant = selfimprove.pick_variant(user["id"], task_class)
    variant_id = variant["id"] if variant else ""
    if fragment:
        base = user_settings.get("system_prompt") or ""
        user_settings["system_prompt"] = (base + "\n\nStyle guidance: " + fragment).strip()

    # --- Forge loop 2: experience replay --------------------------------
    try:
        exemplars = selfimprove.replay_examples(user["id"], message, limit=2)
        if exemplars:
            user_settings["system_prompt"] = (
                (user_settings.get("system_prompt") or "")
                + "\n\nApproaches that worked for similar tasks before:\n"
                + exemplars
            ).strip()
    except Exception:  # noqa: BLE001
        logger.exception("replay failed")

    def generate():
        yield _sse({"type": "conversation", "conversation_id": conversation_id, "title": _title_from(message)})
        yield _sse({"type": "meta", "run_id": run_id, "mode": mode, "task_class": task_class,
                    "variant": variant["name"] if variant else ""})

        answer = ""
        steps_used = 0
        tool_calls = 0
        tool_failures = 0
        critique: Optional[dict] = None
        provider = ""
        model_used = ""

        runner = council.run if mode == "council" else agent.run
        try:
            for event in runner(
                user_id=user["id"],
                conversation_id=conversation_id,
                user_message=message,
                history=history,
                user_settings=user_settings,
                run_id=run_id,
            ):
                if event.get("type") == "answer":
                    answer = event.get("text", "")
                elif event.get("type") == "tool_call":
                    tool_calls += 1
                elif event.get("type") == "tool_result":
                    if not event.get("ok"):
                        tool_failures += 1
                elif event.get("type") == "critique":
                    critique = event
                elif event.get("type") == "done":
                    steps_used = event.get("steps_used", 0)
                    provider = event.get("provider", "")
                    model_used = event.get("model", "")
                yield _sse(event)
        except Exception as exc:  # noqa: BLE001
            logger.exception("stream failed")
            yield _sse({"type": "error", "message": f"Stream failed: {type(exc).__name__}"})

        # --- persist -----------------------------------------------------
        try:
            if answer:
                db.add_message(conversation_id, "assistant", answer)
                db.add_step(run_id, steps_used + 1, "answer", name="answer", output=answer)
            db.finish_run(
                run_id,
                status="done" if answer else "error",
                steps_used=steps_used,
                provider=provider,
                model=model_used,
            )
        except Exception:  # noqa: BLE001
            logger.exception("persist failed")

        # --- Forge loop 1 + 3 feedback -----------------------------------
        try:
            reflection = selfimprove.reflect(
                user["id"],
                run_id=run_id,
                question=message,
                answer=answer,
                steps_used=steps_used,
                tool_calls=tool_calls,
                tool_failures=tool_failures,
                critique=critique,
            )
            selfimprove.record_outcome(
                user["id"], task_class, variant_id, score=reflection["score"]
            )
            yield _sse({"type": "reflection", "score": reflection["score"], "parts": reflection["parts"]})
        except Exception:  # noqa: BLE001
            logger.exception("reflection failed")

        yield _sse({"type": "end"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.post("/council")
def council_endpoint(body: ChatBody, user: dict = Depends(current_user)) -> StreamingResponse:
    body.mode = "council"
    return chat(body, user)


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
@router.get("/runs")
def list_runs(user: dict = Depends(current_user)) -> dict:
    return {"runs": db.list_runs(user["id"])}


@router.get("/runs/{run_id}")
def get_run(run_id: str, user: dict = Depends(current_user)) -> dict:
    run = db.get_run(user["id"], run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"run": run, "steps": db.list_steps(run_id)}


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
@router.get("/memories")
def list_memories(layer: str = "", user: dict = Depends(current_user)) -> dict:
    return {"memories": db.list_memories(user["id"], layer=layer), "stats": memory.stats(user["id"])}


@router.post("/memories")
def add_memory(body: MemoryBody, user: dict = Depends(current_user)) -> dict:
    if len((body.content or "").strip()) < 3:
        raise HTTPException(status_code=400, detail="Memory is too short.")
    return memory.remember(user["id"], body.content, layer=body.layer, tags=body.tags)


@router.delete("/memories/{memory_id}")
def delete_memory(memory_id: str, user: dict = Depends(current_user)) -> dict:
    db.delete_memory(user["id"], memory_id)
    return {"ok": True}


@router.post("/memories/consolidate")
def consolidate(user: dict = Depends(current_user)) -> dict:
    return memory.consolidate(user["id"])


# ---------------------------------------------------------------------------
# goals
# ---------------------------------------------------------------------------
@router.get("/goals")
def list_goals(status: str = "", user: dict = Depends(current_user)) -> dict:
    rows = db.list_goals(user["id"], status=status)
    for g in rows:
        g["checkpoints"] = db.list_checkpoints(g["id"])
    return {"goals": rows}


@router.post("/goals")
def create_goal(body: GoalBody, user: dict = Depends(current_user)) -> dict:
    if len((body.title or "").strip()) < 3:
        raise HTTPException(status_code=400, detail="Give the goal a title.")
    return goals.create(
        user["id"],
        body.title,
        success_criterion=body.success_criterion,
        priority=body.priority,
        budget=body.budget,
    )


@router.patch("/goals/{goal_id}")
def patch_goal(goal_id: str, body: GoalPatch, user: dict = Depends(current_user)) -> dict:
    if not db.get_goal(user["id"], goal_id):
        raise HTTPException(status_code=404, detail="Goal not found.")
    db.update_goal(user["id"], goal_id, **body.model_dump(exclude_none=True))
    return db.get_goal(user["id"], goal_id) or {}


@router.delete("/goals/{goal_id}")
def delete_goal(goal_id: str, user: dict = Depends(current_user)) -> dict:
    if not db.get_goal(user["id"], goal_id):
        raise HTTPException(status_code=404, detail="Goal not found.")
    db.delete_goal(user["id"], goal_id)
    return {"ok": True}


@router.post("/goals/{goal_id}/advance")
def advance_goal(goal_id: str, user: dict = Depends(current_user)) -> StreamingResponse:
    if not db.get_goal(user["id"], goal_id):
        raise HTTPException(status_code=404, detail="Goal not found.")

    def generate():
        for event in goals.advance(user["id"], goal_id):
            yield _sse(event)
        yield _sse({"type": "end"})

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/goals/tick")
def tick_goals(user: dict = Depends(current_user)) -> dict:
    return {"advanced": goals.tick(user["id"])}


# ---------------------------------------------------------------------------
# approvals
# ---------------------------------------------------------------------------
@router.get("/approvals")
def list_approvals(status: str = "", user: dict = Depends(current_user)) -> dict:
    return {"approvals": db.list_approvals(user["id"], status=status)}


@router.post("/approvals/{approval_id}")
def decide_approval(approval_id: str, body: ApprovalBody, user: dict = Depends(current_user)) -> dict:
    if body.status not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="status must be approved or rejected.")

    # Load and validate the user's own pending approval before changing state.
    approval = next(
        (item for item in db.list_approvals(user["id"]) if item.get("id") == approval_id),
        None,
    )
    if not approval:
        raise HTTPException(status_code=404, detail="Approval not found.")
    if approval.get("status") != "pending":
        raise HTTPException(status_code=409, detail="This approval has already been decided.")

    # Commit the decision first so a retried HTTP request cannot send twice.
    db.decide_approval(user["id"], approval_id, body.status)
    if body.status == "rejected":
        return {"ok": True, "status": "rejected", "executed": False}

    action = str(approval.get("action") or "")
    if action.startswith("send_email_via_jagx_mail"):
        try:
            arguments = json.loads(approval.get("detail") or "{}")
        except (TypeError, json.JSONDecodeError):
            raise HTTPException(status_code=400, detail="The saved email request is invalid.")
        if not isinstance(arguments, dict):
            raise HTTPException(status_code=400, detail="The saved email request is invalid.")
        result, tool_ok = tools.execute("send_email_via_jagx_mail", arguments, user_id=user["id"])
        delivery_ok = bool(tool_ok) and result.startswith("JagX Mail accepted the email for ")
        return {
            "ok": delivery_ok,
            "status": "approved",
            "executed": delivery_ok,
            "result": result,
        }
    return {"ok": True, "status": "approved", "executed": False}


# ---------------------------------------------------------------------------
# forge (self-improvement)
# ---------------------------------------------------------------------------
@router.get("/forge/stats")
def forge_stats(user: dict = Depends(current_user)) -> dict:
    return selfimprove.stats(user["id"])


@router.get("/forge/lessons")
def forge_lessons(user: dict = Depends(current_user)) -> dict:
    return {"lessons": db.list_lessons(user["id"])}


@router.get("/forge/variants")
def forge_variants(task_class: str = "", user: dict = Depends(current_user)) -> dict:
    selfimprove.seed_variants(user["id"])
    return {"variants": db.list_variants(user["id"], task_class=task_class)}


@router.post("/forge/variants")
def create_variant(body: VariantBody, user: dict = Depends(current_user)) -> dict:
    if not (body.name and body.body):
        raise HTTPException(status_code=400, detail="name and body are required.")
    return db.add_variant(user["id"], body.task_class or "general", body.name, body.body)


@router.post("/forge/optimize")
def forge_optimize(eval_id: str = "", user: dict = Depends(current_user)) -> dict:
    return selfimprove.optimize(user["id"], eval_id=eval_id)


@router.get("/forge/dataset")
def forge_dataset(fmt: str = "messages", limit: int = 200, user: dict = Depends(current_user)) -> dict:
    rows = selfimprove.export_dataset(user["id"], fmt=fmt, limit=limit)
    return {"format": fmt, "count": len(rows), "rows": rows}


@router.get("/forge/preferences")
def forge_preferences(limit: int = 200, user: dict = Depends(current_user)) -> dict:
    rows = selfimprove.export_preferences(user["id"], limit=limit)
    return {"count": len(rows), "rows": rows}


# ---------------------------------------------------------------------------
# evals
# ---------------------------------------------------------------------------
@router.get("/evals")
def list_evals(user: dict = Depends(current_user)) -> dict:
    evals.seed_suites(user["id"])
    return {"evals": db.list_evals(user["id"])}


@router.post("/evals")
def create_eval(body: EvalBody, user: dict = Depends(current_user)) -> dict:
    if not body.name:
        raise HTTPException(status_code=400, detail="name is required.")
    return db.create_eval(user["id"], body.name, body.cases)


@router.post("/evals/{eval_id}/run")
def run_eval(eval_id: str, variant_id: str = "", user: dict = Depends(current_user)) -> dict:
    return evals.run_eval(user["id"], eval_id, variant_id=variant_id)


@router.post("/evals/{eval_id}/compare")
def compare_eval(eval_id: str, user: dict = Depends(current_user)) -> dict:
    return evals.compare_variants(user["id"], eval_id)


@router.get("/evals/{eval_id}/results")
def eval_results(eval_id: str, user: dict = Depends(current_user)) -> dict:
    return {"results": db.list_eval_results(eval_id)}


# ---------------------------------------------------------------------------
# tools & settings
# ---------------------------------------------------------------------------
@router.get("/tools")
def list_tools(user: dict = Depends(current_user)) -> dict:
    return {"tools": tools.describe(), "sandbox": sandbox.status()}


@router.post("/tools/run")
def run_tool(body: ToolRunBody, user: dict = Depends(current_user)) -> dict:
    verdict = guard.check(body.name, json.dumps(body.arguments)[:800], tool=body.name)
    if verdict.verdict != guard.ALLOW:
        return {"ok": False, "guard": verdict.to_dict(), "output": f"Held: {verdict.reason}"}
    output, ok = tools.execute(body.name, body.arguments, user_id=user["id"])
    return {"ok": ok, "output": output, "guard": verdict.to_dict()}


@router.get("/settings")
def get_settings(user: dict = Depends(current_user)) -> dict:
    return db.get_settings(user["id"])


@router.put("/settings")
def put_settings(values: dict, user: dict = Depends(current_user)) -> dict:
    return db.put_settings(user["id"], values)


# ---------------------------------------------------------------------------
# app factory
# ---------------------------------------------------------------------------
_PUBLIC_CHAT_LOCK = threading.Lock()
_PUBLIC_CHAT_HITS: dict[str, list[float]] = {}


def _public_chat_endpoint(request: Request, body: ChatBody):
    """Unauthenticated, tool-free chat endpoint used by the public web workspace."""
    if not settings.allow_public_chat:
        raise HTTPException(status_code=403, detail="Public chat is currently disabled.")
    message = (body.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is empty.")
    if len(message) > 8000:
        raise HTTPException(status_code=413, detail="Message is too long (maximum 8,000 characters).")

    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = 3600.0
    limit = max(1, min(settings.public_chat_hourly_limit, 120))
    with _PUBLIC_CHAT_LOCK:
        hits = [stamp for stamp in _PUBLIC_CHAT_HITS.get(client_ip, []) if now - stamp < window]
        if len(hits) >= limit:
            raise HTTPException(status_code=429, detail="Public chat hourly limit reached. Please try again later.")
        hits.append(now)
        _PUBLIC_CHAT_HITS[client_ip] = hits
        # Bound memory usage when many anonymous addresses visit the service.
        if len(_PUBLIC_CHAT_HITS) > 5000:
            for ip in list(_PUBLIC_CHAT_HITS)[:1000]:
                _PUBLIC_CHAT_HITS.pop(ip, None)

    conversation_id = (body.conversation_id or str(uuid.uuid4()))[:80]
    messages = [
        {
            "role": "system",
            "content": (
                "You are JagX AI, the assistant in the JagX public chat workspace. "
                "Be helpful, accurate, warm and concise. Answer the user's actual question first. "
                "Do not roleplay as the user or mirror identity claims; introduce yourself as JagX AI by JagX and JRILICENSE when relevant. "
                "For a request to check, search, browse or see what is happening on JagX Connect, use jagx_connect_search. "
                "If no topic is specified, search query='latest' for the newest public posts. "
                "Show progress while the search runs and include the returned post links. "
                "JagX Connect search is public and read-only; never imply access to private messages or groups. "
                "Do not claim to have performed actions "
                "you have not performed. This public session has no connected user account "
                "or private mailbox. Never request or expose passwords, API keys, or private credentials. "
                "For mathematics, solve carefully rather than guessing: identify the givens, choose the correct "
                "method, show clear step-by-step working when useful, preserve units, simplify the result, and "
                "check the answer by substitution or an independent calculation when possible. Use the built-in "
                "calculator tool for non-trivial numeric arithmetic instead of relying on mental estimates. If the problem "
                "is ambiguous, state the assumption. For tables and structured lists, use clean GitHub-flavoured "
                "Markdown tables with a header row and separator row when a table improves readability; keep "
                "columns aligned conceptually, avoid huge tables, and use numbered or bulleted lists for sequences. "
                "Use readable Markdown headings, lists, fenced code blocks, and LaTeX math delimiters for equations "
                "when they make the answer clearer. Never invent a calculation or claim a tool was used when it was not."
            ),
        },
    ]
    # Preserve only ordinary user/assistant turns. Never accept client-supplied
    # system/developer roles, and bound both history length and message size.
    for item in (body.history or [])[-12:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()
        if content:
            messages.append({"role": role, "content": content[:8000]})
    messages.append({"role": "user", "content": message})

    def generate():
        yield _sse({"type": "conversation", "conversation_id": conversation_id, "title": _title_from(message)})
        yield _sse({"type": "meta", "mode": "public", "task_class": "chat"})
        answer_parts: list[str] = []
        provider = ""
        model_used = ""
        lower_message = message.lower()
        math_request = (
            any(term in lower_message for term in (
                "math", "calculate", "compute", "solve", "evaluate", "simplify",
                "differentiate", "derivative", "integrate", "integral", "factor",
                "equation", "percentage", "percent", "ratio", "average", "probability",
                "quadratic", "algebra", "geometry", "trigonometry", "velocity",
                "acceleration", "force", "area", "volume", "perimeter", "how many",
                "how much", "what is", "find x",
            ))
            or any(symbol in message for symbol in ("+", "−", "*", "/", "=", "%", "^", "×", "÷"))
        )
        try:
            # Only math requests receive the narrowly scoped arithmetic tool.
            # It cannot access web, accounts, mail, memory, or execute arbitrary code.
            public_allowed_tools = {"calculator", "jagx_connect_search"}
            calculator_schema = [
                schema for schema in tools.schemas()
                if schema.get("function", {}).get("name") in public_allowed_tools
                and (
                    schema.get("function", {}).get("name") == "jagx_connect_search"
                    or math_request
                )
            ]
            for tool_round in range(3):
                tool_calls = []
                final_event = {}
                for event in llm.stream_turn(
                    messages,
                    tools=calculator_schema if tool_round < 2 else [],
                    temperature=settings.temperature,
                    max_tokens=min(settings.max_tokens, 1600),
                    model=(body.model or "").strip(),
                ):
                    if event.get("type") == "token":
                        answer_parts.append(event.get("text", ""))
                        yield _sse(event)
                    elif event.get("type") == "end":
                        final_event = event
                        tool_calls = event.get("tool_calls") or []
                        provider = event.get("provider", provider)
                        model_used = event.get("model", model_used)
                # Some compatible providers return the completed assistant text
                # only in the terminal event rather than emitting token events.
                # Preserve that content so the public UI never receives an empty answer.
                if not tool_calls:
                    if not answer_parts and final_event.get("content"):
                        answer_parts.append(str(final_event["content"]))
                    break
                messages.append({
                    "role": "assistant",
                    "content": final_event.get("content") or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments, ensure_ascii=False),
                            },
                        }
                        for call in tool_calls
                    ],
                })
                for call in tool_calls:
                    # Emit the activity event before the network/database lookup so
                    # the chat UI can show real progress while the search is running.
                    yield _sse({"type": "tool_use", "tool": call.name})
                    if call.name not in public_allowed_tools:
                        observation = "This public session only permits the built-in calculator and public JagX Connect search."
                        tool_ok = False
                    else:
                        observation, tool_ok = tools.execute(
                            call.name, call.arguments, user_id="public"
                        )
                    yield _sse({
                        "type": "tool_result",
                        "name": call.name,
                        "ok": bool(tool_ok),
                        "output": observation[:1200],
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": observation[:1000],
                    })
            answer = "".join(answer_parts).strip()
            if answer:
                yield _sse({"type": "answer", "text": answer})
                yield _sse({"type": "done", "steps_used": 0, "provider": provider, "model": model_used})
            else:
                yield _sse({"type": "error", "message": "JagX AI returned an empty response. Please try again."})
        except llm.LLMError as exc:
            logger.warning("public chat provider error: %s", str(exc)[:300])
            yield _sse({"type": "error", "message": "JagX AI could not reach its language model. Please try again shortly."})
        except Exception:
            logger.exception("public chat failed")
            yield _sse({"type": "error", "message": "JagX AI encountered an unexpected error. Please try again."})
        yield _sse({"type": "end"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


def create_app() -> FastAPI:
    # Vercel Functions have ephemeral local filesystems. Refuse to start with
    # SQLite there; all instances and the Actions worker must share Postgres.
    if os.environ.get("VERCEL") == "1" and not settings.database_url:
        raise RuntimeError("JAGX_DATABASE_URL must point to shared PostgreSQL on Vercel.")
    db.init_db()
    app = FastAPI(title=APP_NAME, version=VERSION, docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=r"https?://.*",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    from . import jobs as background_jobs
    app.include_router(background_jobs.router)

    @app.on_event("startup")
    def _start_background_jobs() -> None:
        if settings.enable_background_jobs:
            background_jobs.start_worker()

    @app.on_event("shutdown")
    def _stop_background_jobs() -> None:
        background_jobs.stop_worker()

    # The deployed public workspace calls /public-chat (without the /api prefix).
    # Keep /api/public-chat as a compatibility alias for API clients.
    app.add_api_route("/public-chat", _public_chat_endpoint, methods=["POST"])
    app.add_api_route("/api/public-chat", _public_chat_endpoint, methods=["POST"])

    # The multimodal surface lives in its own router (media_api.py) to keep this
    # module readable; it is mounted here so create_app() always returns the
    # complete API.
    from .media_api import router as media_router

    app.include_router(media_router)

    @app.get("/")
    def root() -> dict:
        return {"app": APP_NAME, "version": VERSION, "docs": "/api/docs", "health": "/api/health"}

    # Compatibility health endpoint for hosting platforms and older clients.
    @app.get("/health")
    def root_health() -> dict:
        return {"ok": True, "app": APP_NAME, "version": VERSION}

    return app
