"""Authenticated durable background-job API tests."""
from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from app.api import create_app


def _auth(client: TestClient) -> dict:
    email = f"job{uuid.uuid4().hex[:8]}@example.com"
    response = client.post("/api/auth/signup", json={"email": email, "password": "password123"})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_create_list_read_and_cancel_background_job():
    client = TestClient(create_app())
    auth = _auth(client)
    created = client.post("/api/jobs", headers=auth, json={
        "message": "Research the latest Python release",
        "mode": "loop",
    })
    assert created.status_code == 200, created.text
    job = created.json()["job"]
    assert job["status"] == "queued"
    assert job["conversation_id"]
    assert "payload" not in job

    listed = client.get("/api/jobs", headers=auth)
    assert listed.status_code == 200
    assert any(item["id"] == job["id"] for item in listed.json()["jobs"])

    detail = client.get(f"/api/jobs/{job['id']}", headers=auth)
    assert detail.status_code == 200
    assert detail.json()["job"]["id"] == job["id"]

    cancelled = client.post(f"/api/jobs/{job['id']}/control", headers=auth, json={"action": "cancel"})
    assert cancelled.status_code == 200
    assert cancelled.json()["job"]["status"] == "cancelled"


def test_background_job_isolation_between_users():
    client = TestClient(create_app())
    owner = _auth(client)
    stranger = _auth(client)
    created = client.post("/api/jobs", headers=owner, json={"message": "Private task"})
    job_id = created.json()["job"]["id"]

    assert client.get(f"/api/jobs/{job_id}", headers=stranger).status_code == 404
    assert client.post(f"/api/jobs/{job_id}/control", headers=stranger,
                       json={"action": "cancel"}).status_code == 409


def test_background_job_requires_authentication():
    client = TestClient(create_app())
    assert client.post("/api/jobs", json={"message": "Do work"}).status_code == 401
    assert client.get("/api/jobs").status_code == 401


def test_worker_restart_marks_running_jobs_interrupted_without_requeueing():
    from app import db

    client = TestClient(create_app())
    auth = _auth(client)
    created = client.post("/api/jobs", headers=auth, json={"message": "A task that may have side effects"})
    job_id = created.json()["job"]["id"]

    db.update_background_job(job_id, status="running", started_at=1.0)
    assert db.interrupt_stale_background_jobs() == 1

    detail = client.get(f"/api/jobs/{job_id}", headers=auth).json()["job"]
    assert detail["status"] == "interrupted"
    assert detail["progress"]["stage"] == "interrupted"
    assert "Review the conversation" in detail["error"]
    assert db.interrupt_stale_background_jobs() == 0


def test_one_shot_worker_exits_when_queue_is_empty(monkeypatch):
    from app import jobs

    monkeypatch.setattr(jobs.db, "claim_background_job", lambda: None)
    assert jobs.run_one() is False


def test_one_shot_worker_executes_only_the_claimed_job(monkeypatch):
    from app import jobs

    claimed = {"id": "job-one"}
    seen = []
    monkeypatch.setattr(jobs.db, "claim_background_job", lambda: claimed)
    monkeypatch.setattr(jobs, "_execute", lambda row: seen.append(row["id"]))

    assert jobs.run_one() is True
    assert seen == ["job-one"]
