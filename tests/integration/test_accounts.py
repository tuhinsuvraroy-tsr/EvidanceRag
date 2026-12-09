"""User accounts: sign-up/sign-in, session handling, per-user document isolation and saved chats."""

import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from evidencerag.api.main import create_app
from evidencerag.services.accounts import hash_password, verify_password
from tests import pdf_factory as pf
from tests.conftest import TEST_PASSWORD, sign_up

QUESTION = "How many epochs was the encoder fine-tuned for?"


@pytest.fixture
def app_client(services):
    with TestClient(create_app(services=services)) as c:
        yield c


def _as(client: TestClient, token: str) -> TestClient:
    client.headers["x-evidencerag-session"] = token
    return client


def _upload(client: TestClient, name: str, data: bytes) -> dict:
    return client.post("/api/documents", files=[("files", (name, data, "application/pdf"))]).json()["results"][0]


def _wait_ready(client: TestClient, doc_id: str, timeout: float = 10) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc.get("status") in ("ready", "failed"):
            return doc
        time.sleep(0.05)
    raise AssertionError("document did not finish processing")


# ----------------------------------------------------------------------------- passwords


def test_password_hashing_round_trip():
    stored = hash_password("s3cret pass")
    assert stored.startswith("scrypt$") and "s3cret" not in stored
    assert verify_password("s3cret pass", stored)
    assert not verify_password("s3cret pasS", stored)
    assert hash_password("s3cret pass") != stored  # random salt
    assert not verify_password("x", "garbage") and not verify_password("x", "md5$1$1$1$AA==$AA==")


# ----------------------------------------------------------------------------- sign-up / sign-in


def test_register_login_logout(app_client, services):
    response = app_client.post("/api/auth/register",
                               json={"username": " Alice ", "email": " Alice@Example.COM ", "password": TEST_PASSWORD})
    assert response.status_code == 201
    body = response.json()
    assert body["user"]["username"] == "alice" and body["user"]["email"] == "alice@example.com" and body["token"]
    # Only a hash of the session token and of the password is stored.
    store = services.accounts._store
    assert body["token"] not in store._sessions
    assert TEST_PASSWORD not in store._users["alice"][1]

    assert _as(app_client, body["token"]).get("/api/auth/me").json()["username"] == "alice"
    assert app_client.post("/api/auth/logout").status_code == 204
    assert app_client.get("/api/auth/me").status_code == 401
    assert app_client.get("/api/documents").json()["error"]["code"] == "session_expired"

    # Sign in with either the username or the e-mail address (case-insensitive).
    for login_name in ("ALICE", "alice@example.com", " Alice@Example.com "):
        login = app_client.post("/api/auth/login", json={"login": login_name, "password": TEST_PASSWORD})
        assert login.status_code == 200, login_name
        assert _as(app_client, login.json()["token"]).get("/api/auth/me").json()["username"] == "alice"


def test_bad_credentials_and_validation(app_client):
    sign_up(app_client, "alice")
    wrong = app_client.post("/api/auth/login", json={"login": "alice", "password": "wrong password"})
    wrong_email = app_client.post("/api/auth/login", json={"login": "alice@example.com", "password": "wrong password"})
    unknown = app_client.post("/api/auth/login", json={"login": "nobody@example.com", "password": "wrong password"})
    assert wrong.status_code == wrong_email.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == wrong_email.json()  # does not reveal which accounts exist

    attempts = iter(range(100))

    def register(username, email=None, password=TEST_PASSWORD):
        # A fresh client id per attempt: these checks are about validation, not the sign-up rate limit.
        return app_client.post("/api/auth/register",
                               json={"username": username, "email": email or f"{username}@x.org", "password": password},
                               headers={"x-evidencerag-client": f"t{next(attempts)}"})

    assert register("Alice").json()["error"]["code"] == "username_taken"
    assert register("alice2", "ALICE@example.com").json()["error"]["code"] == "email_taken"
    assert register("ab").json()["error"]["code"] == "invalid_username"
    assert register("../root").json()["error"]["code"] == "invalid_username"
    assert register("bob", password="short").json()["error"]["code"] == "invalid_password"
    for bad in ("bob", "bob@", "@x.org", "bob@x", "bob @x.org", "bob@x..org"):
        assert register("bob", bad).json()["error"]["code"] == "invalid_email", bad
    assert app_client.post("/api/auth/register", json={"username": "bob", "password": TEST_PASSWORD}).status_code == 422


def test_expired_session_is_rejected(app_client, services):
    token = sign_up(app_client, "alice")
    store = services.accounts._store
    user_id, _ = next(iter(store._sessions.values()))
    for key in list(store._sessions):
        store._sessions[key] = (user_id, datetime.now(UTC) - timedelta(seconds=1))
    assert _as(app_client, token).get("/api/documents").status_code == 401


def test_signup_controls(services):
    services.settings.signup_code = SecretStr("invite-123")
    with TestClient(create_app(services=services)) as c:
        creds = {"username": "alice", "email": "alice@example.com", "password": TEST_PASSWORD}
        assert c.get("/api/auth/options").json() == {"signup_open": True, "signup_code_required": True,
                                                     "google_client_id": None}
        assert c.post("/api/auth/register", json=creds).json()["error"]["code"] == "invalid_signup_code"
        assert c.post("/api/auth/register", json={**creds, "signup_code": "invite-123"}).status_code == 201
        services.settings.max_users = 1
        assert c.post("/api/auth/register", json={**creds, "username": "bob", "email": "bob@example.com",
                                                  "signup_code": "invite-123"}).json()["error"]["code"] == "user_limit"
        services.settings.allow_signup = False
        assert c.post("/api/auth/register", json={**creds, "username": "carol", "email": "carol@example.com"}
                      ).json()["error"]["code"] == "signup_disabled"
        login = {"login": "alice@example.com", "password": TEST_PASSWORD}
        assert c.post("/api/auth/login", json=login).status_code == 200  # existing users can still sign in


def test_login_attempts_are_rate_limited(app_client):
    sign_up(app_client, "alice")
    codes = [app_client.post("/api/auth/login", json={"login": "alice", "password": "nope-nope"},
                             headers={"x-evidencerag-client": f"c{i}"}).status_code for i in range(12)]
    assert codes.count(429) == 2  # per-username limit holds even when the client id changes


# ----------------------------------------------------------------------------- isolation


def test_users_only_see_their_own_documents(app_client):
    alice = sign_up(app_client, "alice")
    bob = sign_up(app_client, "bob")

    pdf = pf.research_paper_pdf()
    paper = _upload(_as(app_client, alice), "paper.pdf", pdf)
    doc = _wait_ready(app_client, paper["doc_id"])
    assert doc["status"] == "ready"
    page = doc["page_count"]

    _as(app_client, bob)
    assert app_client.get("/api/documents").json() == []
    assert app_client.get("/api/collections").json() == {}
    for path in (f"/api/documents/{doc['doc_id']}", f"/api/documents/{doc['doc_id']}/pages/1",
                 f"/api/documents/{doc['doc_id']}/pages/{page}/image"):
        assert app_client.get(path).status_code == 404
    assert app_client.delete(f"/api/documents/{doc['doc_id']}").status_code == 404
    assert app_client.post(f"/api/documents/{doc['doc_id']}/reprocess").status_code == 404
    for mode in ("dense", "bm25", "hybrid"):
        assert app_client.post("/api/retrieve", json={"question": "epochs encoder", "mode": mode}).json()["chunks"] == []
    answer = app_client.post("/api/ask", json={"question": QUESTION}).json()
    assert answer["status"] == "insufficient_evidence" and answer["evidence"] == []
    assert app_client.get("/api/system").json()["counts"]["documents"] == 0

    # The same file can be uploaded by both users; each gets their own copy.
    bob_copy = _upload(app_client, "paper.pdf", pdf)
    assert bob_copy["accepted"] and bob_copy["doc_id"] != doc["doc_id"]
    assert _upload(app_client, "again.pdf", pdf)["error_code"] == "duplicate_document"
    _wait_ready(app_client, bob_copy["doc_id"])

    _as(app_client, alice)
    assert [d["doc_id"] for d in app_client.get("/api/documents").json()] == [doc["doc_id"]]
    assert app_client.post("/api/ask", json={"question": QUESTION}).json()["status"] == "answered"


def test_per_user_document_limit(app_client, services):
    services.settings.max_documents_per_user = 1
    sign_up(app_client, "alice")
    assert _upload(app_client, "a.pdf", pf.single_column_pdf(["first document"]))["accepted"]
    assert _upload(app_client, "b.pdf", pf.single_column_pdf(["second document"]))["error_code"] == "document_limit"


# ----------------------------------------------------------------------------- chats


def test_chats_are_saved_and_private(app_client):
    alice = sign_up(app_client, "alice")
    bob = sign_up(app_client, "bob")
    _as(app_client, alice)
    _wait_ready(app_client, _upload(app_client, "paper.pdf", pf.research_paper_pdf())["doc_id"])

    first = app_client.post("/api/ask", json={"question": QUESTION}).json()
    assert first["status"] == "answered" and first["conversation_id"]
    conv_id = first["conversation_id"]
    second = app_client.post("/api/ask", json={"question": "Which dataset was used?", "conversation_id": conv_id})
    assert second.json()["conversation_id"] == conv_id
    other = app_client.post("/api/ask", json={"question": "A separate chat"}).json()
    assert other["conversation_id"] != conv_id

    chats = app_client.get("/api/conversations").json()
    assert {c["conv_id"]: c["n_messages"] for c in chats} == {conv_id: 2, other["conversation_id"]: 1}
    assert next(c for c in chats if c["conv_id"] == conv_id)["title"] == QUESTION

    # Signing out and back in (a new session) shows the same chats with full answers.
    app_client.post("/api/auth/logout")
    token = app_client.post("/api/auth/login", json={"login": "alice@example.com", "password": TEST_PASSWORD}
                            ).json()["token"]
    detail = _as(app_client, token).get(f"/api/conversations/{conv_id}").json()
    assert [m["question"] for m in detail["messages"]] == [QUESTION, "Which dataset was used?"]
    saved = detail["messages"][0]["result"]
    assert saved["sentences"] == first["sentences"] and saved["evidence"] == first["evidence"]

    # Bob can neither read nor add to Alice's chat.
    _as(app_client, bob)
    assert app_client.get("/api/conversations").json() == []
    assert app_client.get(f"/api/conversations/{conv_id}").status_code == 404
    assert app_client.delete(f"/api/conversations/{conv_id}").status_code == 404
    assert app_client.post("/api/ask", json={"question": "hi", "conversation_id": conv_id}).status_code == 404

    _as(app_client, token)
    assert app_client.delete(f"/api/conversations/{conv_id}").status_code == 204
    assert [c["conv_id"] for c in app_client.get("/api/conversations").json()] == [other["conversation_id"]]
    assert app_client.get("/api/conversations/not-hex").status_code == 422


def test_documents_from_before_accounts_can_be_claimed(app_client, services):
    legacy = services.documents.submit("old.pdf", pf.single_column_pdf(["uploaded before accounts"]), "default")
    services.documents.process(legacy.doc_id)
    sign_up(app_client, "alice")
    assert app_client.get("/api/documents").json() == []  # ownerless documents are visible to nobody
    user_id = services.accounts._store.get_credentials("alice")[0].user_id
    assert services.documents.claim_unowned(user_id) == 1
    assert [d["doc_id"] for d in app_client.get("/api/documents").json()] == [legacy.doc_id]
    assert services.documents.claim_unowned(user_id) == 0


def test_original_pdf_is_served_only_to_its_owner(app_client):
    alice = sign_up(app_client, "alice")
    bob = sign_up(app_client, "bob")
    pdf = pf.research_paper_pdf()
    doc_id = _upload(_as(app_client, alice), 'my "paper".pdf', pdf)["doc_id"]
    response = app_client.get(f"/api/documents/{doc_id}/file")
    assert response.status_code == 200 and response.content == pdf
    assert response.headers["content-type"] == "application/pdf"
    assert '"' not in response.headers["content-disposition"].split("filename=")[1].strip('"')
    assert _as(app_client, bob).get(f"/api/documents/{doc_id}/file").status_code == 404



# ----------------------------------------------------------------------------- Google sign-in

GOOGLE_CLIENT = "test-client.apps.googleusercontent.com"
CLAIMS = {"sub": "1098765", "email": "Ada.Lovelace@gmail.com", "email_verified": True, "aud": GOOGLE_CLIENT}


@pytest.fixture
def google(services):
    """Google sign-in enabled, with a stand-in verifier in place of Google's key check."""
    from evidencerag.errors import Unauthorized

    services.settings.google_client_id = GOOGLE_CLIENT
    issued = {"good-token-123456789012": dict(CLAIMS)}

    def verify(credential, client_id):
        assert client_id == GOOGLE_CLIENT
        if credential not in issued:
            raise Unauthorized("Google sign-in could not be verified. Please try again.", code="google_invalid")
        return issued[credential]

    services.accounts._verify_google = verify
    return issued


def test_google_sign_in_creates_then_reuses_one_account(app_client, google):
    first = app_client.post("/api/auth/google", json={"credential": "good-token-123456789012"})
    assert first.status_code == 200
    user = first.json()["user"]
    assert user["email"] == "ada.lovelace@gmail.com" and user["username"] == "ada.lovelace"
    again = app_client.post("/api/auth/google", json={"credential": "good-token-123456789012"}).json()
    assert again["user"]["user_id"] == user["user_id"]  # same Google identity, same account
    assert _as(app_client, again["token"]).get("/api/auth/me").json()["user_id"] == user["user_id"]
    assert app_client.get("/api/auth/options").json()["google_client_id"] == GOOGLE_CLIENT
    # A Google-only account has no password: password sign-in fails with the usual message.
    for login in ("ada.lovelace", "ada.lovelace@gmail.com"):
        attempt = app_client.post("/api/auth/login", json={"login": login, "password": "google$no-password"})
        assert attempt.json()["error"]["code"] == "invalid_credentials"


def test_google_sign_in_refusals(app_client, google, services):
    assert app_client.post("/api/auth/google", json={"credential": "forged-token-1234567890"}
                           ).json()["error"]["code"] == "google_invalid"
    google["unverified-123456789012"] = {**CLAIMS, "sub": "2", "email_verified": False}
    assert app_client.post("/api/auth/google", json={"credential": "unverified-123456789012"}
                           ).json()["error"]["code"] == "google_email_unverified"
    # A password account already owns the e-mail: refuse instead of silently linking.
    app_client.post("/api/auth/register", json={"username": "ada", "email": "ada.lovelace@gmail.com",
                                                "password": TEST_PASSWORD})
    taken = app_client.post("/api/auth/google", json={"credential": "good-token-123456789012"})
    assert taken.status_code == 409 and taken.json()["error"]["code"] == "email_taken"
    services.settings.google_client_id = None
    assert app_client.post("/api/auth/google", json={"credential": "good-token-123456789012"}
                           ).json()["error"]["code"] == "google_disabled"


def test_google_username_avoids_collisions(app_client, google):
    app_client.post("/api/auth/register", json={"username": "ada.lovelace", "email": "other@example.com",
                                                "password": TEST_PASSWORD})
    user = app_client.post("/api/auth/google", json={"credential": "good-token-123456789012"}).json()["user"]
    assert user["username"].startswith("ada.lovelace-") and user["username"] != "ada.lovelace"


def test_google_verifier_rejects_bad_tokens(monkeypatch):
    from google.oauth2 import id_token

    from evidencerag.errors import Unauthorized
    from evidencerag.services.accounts import verify_google_id_token

    def wrong_audience(*args, **kwargs):
        raise ValueError("Token has wrong audience")

    monkeypatch.setattr(id_token, "verify_oauth2_token", wrong_audience)
    with pytest.raises(Unauthorized) as exc:
        verify_google_id_token("x" * 40, GOOGLE_CLIENT)
    assert exc.value.code == "google_invalid"


def test_a_sign_in_lasts_30_days_per_device(app_client):
    first = app_client.post("/api/auth/register", json={"username": "alice", "email": "alice@example.com",
                                                        "password": TEST_PASSWORD}).json()
    lifetime = datetime.fromisoformat(first["expires_at"]) - datetime.now(UTC)
    assert timedelta(days=29, hours=23) < lifetime <= timedelta(days=30)
    # A second device gets its own session; signing out on one leaves the other signed in.
    second = app_client.post("/api/auth/login", json={"login": "alice", "password": TEST_PASSWORD}).json()
    assert second["token"] != first["token"]
    app_client.post("/api/auth/logout", headers={"x-evidencerag-session": first["token"]})
    assert app_client.get("/api/auth/me", headers={"x-evidencerag-session": first["token"]}).status_code == 401
    assert app_client.get("/api/auth/me", headers={"x-evidencerag-session": second["token"]}).status_code == 200
