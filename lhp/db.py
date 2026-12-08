"""
LHP training database: one SQLite file holding all three corpora plus labels.

  Stack A (cipher)     -> quatrains        (unit: 4-line stanza)
  Stack B (statecraft) -> political speech (unit: paragraph)
  Stack C (sacred)     -> prophetic texts  (unit: verse)

Usage:
  python -m lhp.db init
  python -m lhp.db ingest A nostradamus.txt --title "Les Propheties" --year 1555 --license public-domain
  python -m lhp.db ingest C kjv_prophets.txt --title "KJV Isaiah-Malachi" --year 1611 --license public-domain
  python -m lhp.db ingest B speeches.txt --title "Speeches" --year 1960 --license <check>
  python -m lhp.db label 42 --theater 1 --archetype 3
  python -m lhp.db export lhp_train.pt --seq-len 64
  python -m lhp.db stats

No logging, telemetry or annotator identities are stored.
"""

import argparse, re, sqlite3, random

DB = "lhp.sqlite"
STACKS = {"A": "quatrain", "B": "paragraph", "C": "verse"}

# 8 classes, matching archetype_head = nn.Linear(dim, 8)
ARCHETYPES = [
    "rise", "hardening", "crack", "collapse",
    "judgment", "exile", "restoration", "lesson",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY, stack TEXT NOT NULL CHECK (stack IN ('A','B','C')),
  title TEXT NOT NULL, year INTEGER, license TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS segments (
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id),
  position INTEGER NOT NULL, text TEXT NOT NULL,
  split TEXT NOT NULL CHECK (split IN ('train','val','test')));
CREATE TABLE IF NOT EXISTS archetypes (id INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS labels (
  segment_id INTEGER PRIMARY KEY REFERENCES segments(id),
  theater INTEGER CHECK (theater IN (0,1)),
  archetype INTEGER REFERENCES archetypes(id),
  notes TEXT);
"""


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init():
    con = connect()
    con.executescript(SCHEMA)
    con.executemany("INSERT OR IGNORE INTO archetypes VALUES (?,?)", enumerate(ARCHETYPES))
    con.commit()


def segment(text, unit):
    text = text.replace("\r\n", "\n")
    if unit == "verse":  # split on "12:3" style verse markers, else on lines
        parts = re.split(r"\s*\b\d+:\d+\s+", text)
        if len(parts) < 3:
            parts = text.split("\n")
    elif unit == "quatrain":  # blank-line stanzas, keep 4-line ones
        parts = [b for b in re.split(r"\n\s*\n", text)
                 if len([l for l in b.splitlines() if l.strip()]) == 4]
    else:  # paragraphs
        parts = re.split(r"\n\s*\n", text)
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


def ingest(stack, path, title, year, license, seed=0):
    segs = segment(open(path, encoding="utf-8").read(), STACKS[stack])
    con = connect()
    cur = con.execute("INSERT INTO documents (stack,title,year,license) VALUES (?,?,?,?)",
                      (stack, title, year, license))
    doc = cur.lastrowid
    rng = random.Random(seed)
    rows = []
    for i, s in enumerate(segs):
        r = rng.random()
        rows.append((doc, i, s, "test" if r < .1 else "val" if r < .2 else "train"))
    con.executemany("INSERT INTO segments (doc_id,position,text,split) VALUES (?,?,?,?)", rows)
    con.commit()
    print(f"{len(rows)} {STACKS[stack]}s ingested")


def label(seg_id, theater, archetype, notes):
    con = connect()
    con.execute("""INSERT INTO labels VALUES (?,?,?,?) ON CONFLICT(segment_id) DO UPDATE
                   SET theater=excluded.theater, archetype=excluded.archetype, notes=excluded.notes""",
                (seg_id, theater, archetype, notes))
    con.commit()


def stats():
    con = connect()
    for row in con.execute("""SELECT d.stack, COUNT(s.id), COUNT(l.segment_id)
        FROM documents d JOIN segments s ON s.doc_id=d.id
        LEFT JOIN labels l ON l.segment_id=s.id GROUP BY d.stack"""):
        print(f"stack {row[0]}: {row[1]} segments, {row[2]} labeled")


def _encode(text, seq_len):
    b = list(text.encode("utf-8"))[:seq_len]  # byte tokens, vocab 256
    return b + [32] * (seq_len - len(b))       # pad with spaces


def export(out, seq_len, split="train"):
    import torch
    con = connect()

    def rows(stack, labeled=False):
        q = ("SELECT s.text, l.theater, l.archetype FROM segments s "
             "JOIN documents d ON d.id=s.doc_id "
             + ("JOIN labels l ON l.segment_id=s.id " if labeled
                else "LEFT JOIN labels l ON l.segment_id=s.id ")
             + "WHERE d.stack=? AND s.split=?")
        return con.execute(q, (stack, split)).fetchall()

    a = rows("A", labeled=True)  # aux labels attach to Stack A samples
    b, c = rows("B"), rows("C")
    if not (a and b and c):
        raise SystemExit("Need labeled A segments and some B and C segments in this split.")
    n = len(a)
    data = {
        "ids_a": torch.tensor([_encode(r[0], seq_len) for r in a]),
        "ids_b": torch.tensor([_encode(b[i % len(b)][0], seq_len) for i in range(n)]),
        "ids_c": torch.tensor([_encode(c[i % len(c)][0], seq_len) for i in range(n)]),
        "theater_labels": torch.tensor([r[1] if r[1] is not None else 0 for r in a]),
        "archetype_labels": torch.tensor([r[2] if r[2] is not None else 0 for r in a]),
    }
    torch.save(data, out)
    print(f"exported {n} samples to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init"); sp.add_parser("stats")
    g = sp.add_parser("ingest")
    g.add_argument("stack", choices=list(STACKS)); g.add_argument("path")
    g.add_argument("--title", required=True); g.add_argument("--year", type=int)
    g.add_argument("--license", required=True)
    l = sp.add_parser("label")
    l.add_argument("segment_id", type=int)
    l.add_argument("--theater", type=int, choices=[0, 1])
    l.add_argument("--archetype", type=int, choices=range(len(ARCHETYPES)))
    l.add_argument("--notes")
    e = sp.add_parser("export")
    e.add_argument("out"); e.add_argument("--seq-len", type=int, default=64)
    e.add_argument("--split", default="train", choices=["train", "val", "test"])
    a = p.parse_args()
    if a.cmd == "init": init()
    elif a.cmd == "ingest": ingest(a.stack, a.path, a.title, a.year, a.license)
    elif a.cmd == "label": label(a.segment_id, a.theater, a.archetype, a.notes)
    elif a.cmd == "export": export(a.out, a.seq_len, a.split)
    else: stats()
