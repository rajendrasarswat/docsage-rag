"""Command line interface.

    python -m docsage.cli index docs/              # add every supported file under a folder
    python -m docsage.cli ask "What is the late payment fee?"
    python -m docsage.cli chat                     # multi-turn REPL
    python -m docsage.cli eval questions.json --k 5
    python -m docsage.cli docs                     # list / remove documents
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings, load_dotenv
from .ingest import SUPPORTED


def _app(args):
    from .pipeline import DocSage

    s = Settings.load(args.config)
    if args.encoder:
        s.encoder = args.encoder
    if args.provider:
        s.llm_provider = args.provider
    return DocSage(s)


def _print_answer(ans):
    print("\n" + ans.text + "\n")
    print(f"confidence={ans.confidence:.2f}  abstained={ans.abstained}  intent={ans.trace.get('intent')}")
    for i, p in enumerate(ans.passages, start=1):
        mark = "*" if i in ans.cited else " "
        print(f" {mark}[{i}] {p['doc_title']} › {p['section'] or '-'} (p.{p['page']})  score={p['score']}")


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(prog="docsage")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--encoder")
    ap.add_argument("--provider")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index"); p.add_argument("paths", nargs="+")
    p = sub.add_parser("ask"); p.add_argument("question")
    sub.add_parser("chat")
    p = sub.add_parser("eval"); p.add_argument("file"); p.add_argument("--k", type=int, default=5)
    p.add_argument("--generate", action="store_true"); p.add_argument("--judge", action="store_true")
    p.add_argument("--out", default="")
    p = sub.add_parser("docs"); p.add_argument("--remove", default="")
    args = ap.parse_args(argv)
    app = _app(args)

    if args.cmd == "index":
        files = []
        for raw in args.paths:
            path = Path(raw)
            files += [f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED] if path.is_dir() else [path]
        for f in files:
            info = app._add(__import__("docsage.ingest", fromlist=["load_document"]).load_document(f), rebuild=False)
            print(f"indexed {info['title']}: {info['pages']} pages, {info['chunks']} chunks, {info['tables']} tables")
        app.build()
        print(f"index ready: {len(app.chunks)} chunks, {len(app.glossary.acronyms)} glossary terms")
    elif args.cmd == "ask":
        _print_answer(app.ask(args.question))
    elif args.cmd == "chat":
        hist = []
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q in {"exit", "quit"}:
                break
            ans = app.ask(q, hist)
            _print_answer(ans)
            hist += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]
    elif args.cmd == "eval":
        from .evaluation import evaluate, load_items

        rows, summary = evaluate(app, load_items(args.file), args.k, args.generate, args.judge)
        print(json.dumps(summary, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    elif args.cmd == "docs":
        if args.remove:
            app.remove(args.remove)
        for d in app.store.documents():
            print(f"{d['doc_id']}  {d['title']}  pages={d['n_pages']} chunks={d['n_chunks']}")


if __name__ == "__main__":
    main()
