"""Operational CLI for the product.

  evidencerag init            create the Postgres schema and the Pinecone index (idempotent)
  evidencerag status          counts + consistency check (read-only)
  evidencerag reconcile       repair Postgres ↔ Pinecone inconsistencies
  evidencerag rebuild-index   re-upsert every ready document's vectors from stored embeddings
  evidencerag reembed         re-embed documents from another embedding model or that failed on quota/outage
  evidencerag ingest FILE.pdf [--collection NAME]
  evidencerag ask "question" [--collection NAME]
  evidencerag claim-documents USERNAME_OR_EMAIL   give documents uploaded before accounts existed to a user
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evidencerag.config import get_settings
from evidencerag.logging_setup import configure_logging
from evidencerag.services.accounts import normalize_login
from evidencerag.services.container import build_services


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evidencerag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("status")
    sub.add_parser("reconcile")
    sub.add_parser("rebuild-index")
    sub.add_parser("reembed")
    p = sub.add_parser("ingest")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--collection", default="default")
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--collection", default="default")
    p = sub.add_parser("claim-documents")
    p.add_argument("username")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    services = build_services(settings)  # init: schema + index are created here
    try:
        if args.command == "init":
            print("Postgres schema and vector index are ready.")
        elif args.command == "status":
            docs = services.documents.list()
            print(json.dumps({"documents": len(docs), "ready": sum(d.status == "ready" for d in docs),
                              "vectors": services.vectors.namespace_counts()}, indent=2))
        elif args.command == "reconcile":
            print(services.documents.reconcile().model_dump_json(indent=2))
        elif args.command == "rebuild-index":
            print("Rebuilt:", services.documents.rebuild_index())
        elif args.command == "reembed":
            for doc_id, outcome in services.documents.reembed_outdated():
                print(f"{doc_id}: {outcome}")
            print("Done.")
        elif args.command == "ingest":
            for path in args.files:
                record = services.documents.submit(path.name, path.read_bytes(), args.collection)
                doc = services.documents.process(record.doc_id)
                print(f"{path.name}: {doc.status} ({doc.n_chunks} chunks) {doc.error_message or ''}")
        elif args.command == "ask":
            result = services.qa.answer(args.question, collection=args.collection)
            print(f"[{result.status}] {result.message or ''}")
            for s in result.sentences:
                print(f"  {s.text} {s.citations}")
            for e in result.evidence:
                if e.cited:
                    print(f"  {e.label}: {e.chunk.filename} p.{e.chunk.page_start}-{e.chunk.page_end}")
        elif args.command == "claim-documents":
            found = services.repo.account_store().get_credentials(normalize_login(args.username))
            if found is None:
                print(f"No account named {args.username!r}. Create it in the app first.")
                return 1
            print(f"Assigned {services.documents.claim_unowned(found[0].user_id)} document(s) to {found[0].username}.")
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
