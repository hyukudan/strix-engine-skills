#!/usr/bin/env python3
"""Cheap pre-flight over the lines a change adds, before any build or device run.

Checks (added lines of C, C++, HIP and CUDA sources only, unless noted):
  string    a string literal cut by a real newline: the classic damage when an editor turns the
            two characters backslash-n inside a printf format into a line break
            ("missing terminating character" at compile time, after a wasted build slot)
  getenv    raw getenv / std::getenv, also split over lines: switches go through the engine
            config layer (strix::envcfg)
  forbid    --forbid REGEX (repeatable, case-insensitive) over every added line of every file and
            over --message-file (commit message), for words that must not ship

The new side of each hunk (context and added lines) is lexed as one piece of C/C++ text, with
line splicing, // and /* */ comments, string / char literals, raw strings R"d(...)d" and
preprocessing numbers (1'000'000) carried across lines. Findings are reported on added lines only.
A hunk without leading context (e.g. `git diff -U0`) starts in an unknown lexer state: that is
printed as a note (not a finding); `--source-root DIR` lexes the whole new file from DIR instead
(e.g. `--source-root .` with `--git BASE` on the working tree).

Input: a unified diff on stdin (`git diff BASE | precheck_diff.py -`) or `--git BASE` to run
`git diff BASE` in the current repository. Exit 0 clean (notes allowed), 1 findings, 2 usage error.
Python 3.8+ standard library only.
"""

import argparse
import os
import re
import subprocess
import sys

SOURCE_EXT = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".cu", ".cuh", ".hip")
GETENV_RX = re.compile(r"(?<![\w:])(?:std\s*::\s*)?getenv\s*\(|::\s*getenv\s*\(")
DEFAULT_GETENV_ALLOW = (r"(^|/)env_flags\.hpp$", r"(^|/)envcfg[^/]*$")
HUNK_RX = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
SPLICE_RX = re.compile(r"\\[ \t]*\n")
RAW_OPEN_RX = re.compile(r'"([^()\\ \t\n\v\f]{0,16})\(')
RAW_PREFIX = ("R", "u8R", "uR", "UR", "LR")
LIT_PREFIX = ("u8", "u", "U", "L")
_ESC = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def lex(lines):
    """Lex a run of consecutive physical source lines as C/C++ text.

    Returns (open_lines, code, code_line): open_lines is the set of line indexes where a non-raw
    string literal met an unspliced newline; code is the text with comments and literal contents
    removed; code_line[k] is the line index of code[k]."""
    text = "\n".join(lines) + "\n"
    line_of = []
    for idx, line in enumerate(lines):
        line_of.extend([idx] * (len(line) + 1))
    n = len(text)
    code, code_line, bad = [], [], set()

    def sk(j):  # skip backslash-newline splices starting at j
        while j < n and text[j] == "\\":
            m = SPLICE_RX.match(text, j)
            if not m:
                break
            j = m.end()
        return j

    def emit(s, pos):
        for ch in s:
            code.append(ch)
            code_line.append(line_of[min(pos, n - 1)])

    i = sk(0)
    while i < n:
        c = text[i]
        j = sk(i + 1)
        d = text[j] if j < n else ""
        if c == "/" and d == "/":  # line comment, continued by splices
            k = j + 1
            while True:
                k = sk(k)
                if k >= n or text[k] == "\n":
                    break
                k += 1
            emit(" ", i)
            i = k
            continue
        if c == "/" and d == "*":
            k = j + 1
            while True:
                k = sk(k)
                if k >= n:
                    break
                if text[k] == "*":
                    k2 = sk(k + 1)
                    if k2 < n and text[k2] == "/":
                        k = k2 + 1
                        break
                k += 1
            emit(" ", i)
            i = k
            continue
        if c.isalpha() or c == "_":  # identifier, maybe a literal prefix
            k, name = i, []
            while k < n and (text[k].isalnum() or text[k] == "_"):
                name.append(text[k])
                emit(text[k], k)
                k = sk(k + 1)
            name = "".join(name)
            if k < n and text[k] == '"' and name in RAW_PREFIX:
                m = RAW_OPEN_RX.match(text, k)  # no splicing inside a raw string
                if m:
                    close = ")" + m.group(1) + '"'
                    end = text.find(close, m.end())
                    emit('""', k)
                    i = n if end < 0 else end + len(close)  # open at chunk end: legal, unknown
                    continue
            i = k  # a prefixed "..." or '...' is handled by the quote branch
            continue
        if c.isdigit() or (c == "." and d.isdigit()):  # pp-number: 1'000'000, 1e+5, 0x1p-3f, 10_km
            k, prev = i, ""
            while k < n:
                ch = text[k]
                if ch == "'":
                    nk = sk(k + 1)
                    if not (nk < n and (text[nk].isalnum() or text[nk] == "_")):
                        break
                elif not (ch.isalnum() or ch in "_." or (ch in "+-" and prev in "eEpP")):
                    break
                emit(ch, k)
                prev = ch
                k = sk(k + 1)
            i = k
            continue
        if c in "\"'":
            k = j
            while k < n:
                ch = text[k]
                if ch == "\n":
                    if c == '"':
                        bad.add(line_of[k])
                    break  # the newline ends the broken literal; lexing resumes as code
                if ch == "\\":
                    e = sk(k + 1)
                    k = e if e >= n or text[e] == "\n" else sk(e + 1)
                    continue
                if ch == c:
                    k += 1
                    break
                k = sk(k + 1)
            emit(c * 2, i)
            i = k
            continue
        emit(c, i)
        i = j
    return bad, "".join(code), code_line


def decode_git_path(s):
    """Undo Git's C-style quoting of a path ("b/na\\303\\257ve.cpp" -> b/naïve.cpp)."""
    if len(s) < 2 or not (s.startswith('"') and s.endswith('"')):
        return s.split("\t", 1)[0]  # plain diff may append a tab and a timestamp
    body, out, i = s[1:-1], bytearray(), 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            m = re.match(r"[0-7]{1,3}", body[i + 1:])
            if m:
                out.append(int(m.group(0), 8) & 0xFF)
                i += 1 + len(m.group(0))
                continue
            out.append(_ESC.get(body[i + 1], ord(body[i + 1])) if ord(body[i + 1]) < 128 else 63)
            i += 2
            continue
        out.extend(c.encode("utf-8"))
        i += 1
    return out.decode("utf-8", errors="replace")


def parse_files(text):
    """Parse a unified diff into [{'path', 'hunks': [{'start', 'lines': [(tag, new_no, text)]}]}].

    Hunk line counts are tracked, so an added line that reads '++ x' ('+++ x' in the diff) stays an
    added line instead of being taken for a file header."""
    files, cur, hunk = [], None, None
    old_left = new_left = 0
    rows = text.split("\n")
    if rows and rows[-1] == "":
        rows.pop()
    new_no = 0
    for raw in rows:
        if raw.endswith("\r"):
            raw = raw[:-1]
        if hunk is not None and (old_left > 0 or new_left > 0):
            tag = raw[:1] if raw else " "
            if tag == "\\":
                continue
            if tag == " " and old_left > 0 and new_left > 0:
                hunk["lines"].append((" ", new_no, raw[1:]))
                new_no, old_left, new_left = new_no + 1, old_left - 1, new_left - 1
                continue
            if tag == "+" and new_left > 0:
                hunk["lines"].append(("+", new_no, raw[1:]))
                new_no, new_left = new_no + 1, new_left - 1
                continue
            if tag == "-" and old_left > 0:
                old_left -= 1
                continue
        hunk = None
        m = HUNK_RX.match(raw)
        if m:
            if cur is None:
                cur = {"path": None, "hunks": []}
                files.append(cur)
            old_left = 1 if m.group(2) is None else int(m.group(2))
            new_left = 1 if m.group(4) is None else int(m.group(4))
            new_no = int(m.group(3))
            hunk = {"start": new_no, "lines": []}
            cur["hunks"].append(hunk)
            continue
        if raw.startswith("diff "):
            cur = {"path": None, "hunks": []}
            files.append(cur)
        elif raw.startswith("+++ "):
            target = decode_git_path(raw[4:])
            if cur is None or cur["hunks"]:
                cur = {"path": None, "hunks": []}
                files.append(cur)
            cur["path"] = None if target == "/dev/null" else re.sub(r"^b/", "", target)
    return [f for f in files if f["path"] is not None]


def parse_diff(text):
    """Yield (path, new_line_number, added_text) for each added line of a unified diff."""
    for f in parse_files(text):
        for h in f["hunks"]:
            for tag, no, line in h["lines"]:
                if tag == "+":
                    yield f["path"], no, line


def _scan(lines, first_no, added):
    """Lex lines numbered from first_no; return [(line_no, kind)] restricted to added numbers."""
    bad, code, code_line = lex(lines)
    out = [(first_no + b, "string") for b in sorted(bad) if first_no + b in added]
    for m in GETENV_RX.finditer(code):
        span = range(code_line[m.start()] + first_no, code_line[m.end() - 1] + first_no + 1)
        hit = [no for no in span if no in added]
        if hit:
            out.append((hit[0], "getenv"))
    return out


def _read_new_file(source_root, path, added):
    try:
        with open(os.path.join(source_root, path), encoding="utf-8", errors="replace", newline="") as fh:
            lines = [ln[:-1] if ln.endswith("\r") else ln for ln in fh.read().split("\n")]
    except OSError:
        return None
    if all(0 < no <= len(lines) and lines[no - 1] == txt for no, txt in added.items()):
        return lines
    return None


def check(diff_text, forbid, getenv_allow, message=None, notes=None, source_root=None):
    """Return findings [(path, line, kind, message)]; lexing notes are appended to `notes`."""
    findings = []
    notes = [] if notes is None else notes
    forbid_rx = [re.compile(f, re.IGNORECASE) for f in forbid]
    allow_rx = [re.compile(a) for a in getenv_allow]
    for f in parse_files(diff_text):
        path = f["path"]
        added = {no: txt for h in f["hunks"] for tag, no, txt in h["lines"] if tag == "+"}
        hits = []
        if path.lower().endswith(SOURCE_EXT) and added:
            whole = _read_new_file(source_root, path, added) if source_root else None
            if source_root and whole is None:
                notes.append((path, min(added), "note", "--source-root copy missing or differs from the "
                              "diff's new side; lexing hunks instead"))
            if whole is not None:
                hits = _scan(whole, 1, added)
            else:
                for h in f["hunks"]:
                    if not h["lines"]:
                        continue
                    if h["start"] > 1 and h["lines"][0][0] == "+":
                        notes.append((path, h["start"], "note", "lexing context unavailable (hunk has no "
                                      "leading context, e.g. -U0); lexed from a code state; use --source-root"))
                    hits += _scan([t for _, _, t in h["lines"]], h["lines"][0][1], added)
            if any(a.search(path) for a in allow_rx):
                hits = [x for x in hits if x[1] != "getenv"]
        rank = {"string": 0, "getenv": 1, "forbid": 2}
        for no, txt in added.items():
            for rx in forbid_rx:
                m = rx.search(txt)
                if m:
                    hits.append((no, "forbid:" + m.group(0)))
        for no, kind in sorted(hits, key=lambda x: (x[0], rank[x[1].split(":")[0]])):
            txt = added[no].strip()[:90]
            if kind == "string":
                findings.append((path, no, "string", "string literal cut by a newline: %s" % txt))
            elif kind == "getenv":
                findings.append((path, no, "getenv", "raw getenv; use the config layer: %s" % txt))
            else:
                findings.append((path, no, "forbid", "forbidden word %r" % kind.split(":", 1)[1]))
    if message is not None:
        for k, line in enumerate(message.splitlines(), 1):
            for rx in forbid_rx:
                m = rx.search(line)
                if m:
                    findings.append(("<commit message>", k, "forbid", "forbidden word %r" % m.group(0)))
    return findings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("diff", nargs="?", help="'-' to read a unified diff from stdin, or a diff file")
    src.add_argument("--git", metavar="BASE", help="run `git diff BASE` here (BASE may be A...B)")
    ap.add_argument("--forbid", action="append", default=[], metavar="REGEX")
    ap.add_argument("--message-file", help="also scan this commit message for --forbid words")
    ap.add_argument("--getenv-allow", action="append", default=list(DEFAULT_GETENV_ALLOW), metavar="PATH_REGEX",
                    help="files where getenv is the implementation (default: env_flags.hpp, envcfg*)")
    ap.add_argument("--source-root", metavar="DIR",
                    help="lex whole new files from DIR (the new side's tree) instead of hunks alone")
    args = ap.parse_args(argv)
    notes = []
    try:
        if args.git:
            text = subprocess.run(["git", "diff", "--no-color", "--no-ext-diff", args.git], check=True,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        elif args.diff == "-":
            text = sys.stdin.read()
        else:
            with open(args.diff, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        message = None
        if args.message_file:
            with open(args.message_file, encoding="utf-8", errors="replace") as fh:
                message = fh.read()
        findings = check(text, args.forbid, args.getenv_allow, message, notes, args.source_root)
    except (OSError, re.error, subprocess.CalledProcessError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    for path, line_no, kind, msg in notes + findings:
        print("%s:%d: [%s] %s" % (path, line_no, kind, msg))
    print("precheck: %d finding(s), %d note(s)" % (len(findings), len(notes)))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
