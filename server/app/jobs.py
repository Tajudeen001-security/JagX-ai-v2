"""Durable background job runner for authenticated JagX AI tasks.

Jobs are persisted in the configured JagX database. The worker is deliberately
single-process/single-worker; use a dedicated queue (e.g. Redis) before scaling
the API horizontally.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import agent, db, council
from .api import current_user

logger = logging.getLogger("jagx.jobs")
router = APIRouter(prefix="/api/jobs", tags=["background-jobs"])
_STOP = threading.Event()
_THREAD: Optional[threading.Thread] = None


class CreateJobBody(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: Optional[str] = None
    mode: str = "loop"
    history: list[dict] = Field(default_factory=list)


class JobControlBody(BaseModel):
    action: str


def _public(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("payload", "user_id")}


@router.post("")
def create_job(body: CreateJobBody, user: dict = Depends(current_user)) -> dict:
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is empty.")
    conversation_id = body.conversation_id or ""
    if conversation_id and not db.get_conversation(user["id"], conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    if not conversation_id:
        conversation_id = db.create_conversation(user["id"], message[:60] or "Background task")["id"]
    mode = body.mode if body.mode in ("loop", "council") else "loop"
    history = []
    for item in body.history[-12:]:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
            text = item["content"].strip()
            if text:
                history.append({"role": item["role"], "content": text[:8000]})
    row = db.create_background_job(user["id"], {"message": message, "history": history},
                                   mode=mode, conversation_id=conversation_id)
    return {"job": _public(row)}


@router.get("")
def list_jobs(user: dict = Depends(current_user)) -> dict:
    return {"jobs": [_public(row) for row in db.list_background_jobs(user["id"])]}


@router.get("/{job_id}")
def get_job(job_id: str, user: dict = Depends(current_user)) -> dict:
    row = db.get_background_job(user["id"], job_id)
    if not row:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job": _public(row)}


@router.post("/{job_id}/control")
def control_job(job_id: str, body: JobControlBody, user: dict = Depends(current_user)) -> dict:
    if body.action not in ("pause", "resume", "cancel"):
        raise HTTPException(status_code=400, detail="Action must be pause, resume or cancel.")
    row = db.request_background_job_control(user["id"], job_id, body.action)
    if not row:
        raise HTTPException(status_code=409, detail="Job cannot perform that action in its current state.")
    return {"job": _public(row)}


def _wait_while_paused(job_id: str) -> bool:
    while not _STOP.is_set():
        row = db.get_background_job_internal(job_id)
        if not row or row["status"] == "cancelled":
            return False
        if row["status"] != "paused":
            return True
        time.sleep(1)
    return False


def _execute(row: dict) -> None:
    job_id = row["id"]
    try:
        payload = json.loads(row.get("payload") or "{}")
        message = str(payload.get("message") or "").strip()
        if not message:
            raise ValueError("Job payload is missing its message.")
        user_id = row["user_id"]
        conversation_id = row.get("conversation_id") or ""
        if not conversation_id:
            conversation_id = db.create_conversation(user_id, message[:60])["id"]
        existing_run_id = row.get("run_id") or ""
        conversation_messages = db.list_messages(conversation_id)
        history = payload.get("history") or conversation_messages
        if existing_run_id:
            # A paused task may be picked up by a replacement Actions runner.
            # Keep its original user message, close the previous run, and restart
            # the agent from the saved conversation instead of duplicating input.
            if history and history[-1].get("role") == "user" and history[-1].get("content") == message:
                history = history[:-1]
            db.finish_run(existing_run_id, status="interrupted", steps_used=0, provider="", model="")
        else:
            db.add_message(conversation_id, "user", message)
        user_settings = db.get_settings(user_id)
        run_id = db.create_run(conversation_id, user_id, mode=row.get("mode") or "loop")
        db.update_background_job(job_id, run_id=run_id, progress={
            "stage": "working", "conversation_id": conversation_id, "events": 0
        })
        runner = council.run if row.get("mode") == "council" else agent.run
        answer, events_seen, steps_used, provider, model = "", 0, 0, "", ""
        for event in runner(user_id=user_id, conversation_id=conversation_id, user_message=message,
                            history=history, user_settings=user_settings, run_id=run_id):
            if not _wait_while_paused(job_id):
                db.finish_run(run_id, status="cancelled", steps_used=steps_used, provider=provider, model=model)
                db.update_background_job(job_id, status="cancelled", finished_at=time.time(),
                                          progress={"stage": "cancelled", "events": events_seen})
                return
            events_seen += 1
            kind = event.get("type", "working")
            if kind == "answer":
                answer = str(event.get("text") or "")
            elif kind == "done":
                steps_used = int(event.get("steps_used") or 0)
                provider, model = str(event.get("provider") or ""), str(event.get("model") or "")
            db.update_background_job(job_id, progress={
                "stage": "answering" if answer else "working", "event": kind,
                "events": events_seen, "conversation_id": conversation_id,
            })
        if answer:
            db.add_message(conversation_id, "assistant", answer)
            db.add_step(run_id, steps_used + 1, "answer", name="answer", output=answer)
            db.finish_run(run_id, status="done", steps_used=steps_used, provider=provider, model=model)
            db.update_background_job(job_id, status="done", result=answer, finished_at=time.time(),
                                      progress={"stage": "completed", "conversation_id": conversation_id})
        else:
            db.finish_run(run_id, status="error", steps_used=steps_used, provider=provider, model=model)
            db.update_background_job(job_id, status="failed", error="JagX AI did not produce a final answer.",
                                      finished_at=time.time(), progress={"stage": "failed"})
    except Exception as exc:
        logger.exception("Background job %s failed", job_id)
        db.update_background_job(job_id, status="failed", error=f"Task failed ({type(exc).__name__}).",
                                 finished_at=time.time(), progress={"stage": "failed"})


def run_one() -> bool:
    """Claim and execute one queued job. Used by a short-lived Actions worker."""
    row = db.claim_background_job()
    if not row:
        return False
    _execute(row)
    return True


def _worker_loop() -> None:
    logger.info("Background job worker started")
    while not _STOP.is_set():
        try:
            if run_one():
                continue
        except Exception:
            logger.exception("Background job worker cycle failed")
        _STOP.wait(2)


def start_worker() -> None:
    global _THREAD
    if _THREAD and _THREAD.is_alive():
        return
    _STOP.clear()
    try:
        recovered = db.interrupt_stale_background_jobs()
        if recovered:
            logger.warning("Marked %s stale background job(s) interrupted", recovered)
    except Exception:
        logger.exception("Could not recover stale background jobs")
    _THREAD = threading.Thread(target=_worker_loop, name="jagx-job-worker", daemon=True)
    _THREAD.start()


def stop_worker() -> None:
    _STOP.set()
