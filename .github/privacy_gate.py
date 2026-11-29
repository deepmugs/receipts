#!/usr/bin/env python3
"""Privacy gate for the public deepmugs/receipts repo: nothing that identifies the owner gets committed or pushed.

Runs as code, not as a prompt:
  privacy_gate.py staged             pre-commit: every staged file, its path and its bytes
  privacy_gate.py msg FILE           commit-msg: the commit message
  privacy_gate.py push               pre-push: every commit being pushed (stdin as git gives it): author,
                                     committer, message, and every file each commit adds or changes
  privacy_gate.py history            every commit reachable from HEAD (the server check runs this)
  privacy_gate.py tree PATH [...]    files on disk (git-tracked files when PATH is a repo)
  privacy_gate.py strip FILE [...]   remove metadata from PNG and JPEG files in place
  privacy_gate.py hash-terms         print the keyed hashes of the local terms, for the server check's secret

Exit 0 clean, 1 on any finding, 2 when it cannot check (no denylist terms loaded): it fails closed.

Terms come from the private denylist files under ~/.config/ai-channel/ (local hooks), or as keyed hashes
from PRIVACY_TERM_HASHES (the server check, from an Actions secret; `hash-terms` prints that value), so the
plain terms never leave the owner's machine. This file holds no terms, so it is safe to publish.
"""
import hashlib
import hmac
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path

ALLOWED_IDENTITY = ("deepmugs", "362398821+deepmugs@users.noreply.github.com")
ALLOWED_EMAILS = {"362398821+deepmugs@users.noreply.github.com", "noreply@github.com"}
ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "example.net")
ALLOWED_IPS = {"0.0.0.0", "127.0.0.1"}
CONFIG = Path.home() / ".config/ai-channel"
TERM_FILES = ["denylist.txt", "publish-denylist.txt", "identity-denylist.txt"]
KEY_FILES = [Path.home() / ".config/qwen38/api-key"]
PATTERNS = {
    "IP address": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    "IPv6 tailnet address": re.compile(r"\bfd7a:115c:[0-9a-f:]+", re.I),
    "home path": re.compile(r"/home/[\w.-]+|/Users/[\w.-]+|-home-[\w.-]+|[A-Za-z]:\\Users\\[\w.-]|/root/[\w.-]"),
    "private host name": re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.(?:ts\.net|internal|lan|home\.arpa)\b", re.I),
    "email address": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "token": re.compile(
        r"(?:sk-ant-[\w-]{20,}|sk-[A-Za-z0-9_-]{16,}|sk_[0-9a-f]{32,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}"
        r"|AKIA[0-9A-Z]{16}|xox[abprs]-[\w-]{10,}|AIza[\w-]{30,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY"
        r"|Bearer [\w.~+/-]{20,})"),
}


def load_terms():
    terms = []
    for name in TERM_FILES:
        p = CONFIG / name
        if p.exists():
            terms += p.read_text().splitlines()
    return sorted({t.strip().lower() for t in terms if t.strip() and not t.strip().startswith("#")})


def load_hashed():
    """PRIVACY_TERM_HASHES: first line 'key:<hex>', then one HMAC-SHA256 hex digest per term. The server check
    uses this, so the plain terms never leave the owner's machine."""
    lines = [l.strip() for l in os.environ.get("PRIVACY_TERM_HASHES", "").splitlines() if l.strip()]
    if not lines or not lines[0].startswith("key:"):
        return None, set()
    return bytes.fromhex(lines[0][4:]), set(lines[1:])


def term_hash(key, term):
    return hmac.new(key, term.encode(), hashlib.sha256).hexdigest()


def candidates(low):
    """Every word and every run of up to 3 words joined by one '-', '_', '.' or ' ' (how terms are written)."""
    words = list(re.finditer(r"[a-z0-9]+", low))
    out = set()
    for i, w in enumerate(words):
        out.add(w.group(0))
        for j in range(i + 1, min(i + 3, len(words))):
            if low[words[j - 1].end():words[j].start()] not in ("-", "_", ".", " "):
                break
            out.add(low[w.start():words[j].end()])
    return out


TERMS = load_terms()
HASH_KEY, HASHES = load_hashed()
SECRETS = [k.read_text().strip() for k in KEY_FILES if k.exists() and k.read_text().strip()]


def text_findings(where, text):
    out = []
    low = text.lower()
    for t in TERMS:
        if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low):
            out.append(f"{where}: a denylisted term")  # never print the term itself into logs
    if HASHES:
        out += [f"{where}: a denylisted term" for c in candidates(low) if term_hash(HASH_KEY, c) in HASHES]
    out += [f"{where}: the local model key" for s in SECRETS if s in text]
    for name, pat in PATTERNS.items():
        for m in pat.finditer(text):
            hit = m.group(0)
            if name == "IP address" and (hit in ALLOWED_IPS or not all(int(x) < 256 for x in hit.split("."))):
                continue
            if name == "email address" and (hit in ALLOWED_EMAILS or hit.split("@")[1].lower().endswith(ALLOWED_EMAIL_DOMAINS)):
                continue
            line = text.count("\n", 0, m.start()) + 1
            out.append(f"{where}:{line}: {name}")
    return out


def png_meta(data):
    found, i = [], 8
    while i + 8 <= len(data):
        n = int.from_bytes(data[i:i + 4], "big")
        kind = data[i + 4:i + 8]
        if kind in (b"tEXt", b"zTXt", b"iTXt", b"eXIf"):
            found.append(kind.decode())
        i += 12 + n
    return found


def jpeg_meta(data):
    found, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker in (0xD9, 0xDA):
            break
        n = int.from_bytes(data[i + 2:i + 4], "big")
        if marker == 0xE1:
            found.append("Exif/XMP")
        elif marker == 0xED:
            found.append("IPTC")
        elif marker == 0xFE:
            found.append("comment")
        i += 2 + n
    return found


def binary_findings(where, data):
    out = []
    meta = []
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        meta = png_meta(data)
    elif data.startswith(b"\xff\xd8"):
        meta = jpeg_meta(data)
    elif data[4:8] == b"ftyp" and re.search(rb"\xa9(?:xyz|ART|aut|nam|cmt|day)", data):
        meta = ["video tags"]
    elif data.startswith(b"%PDF") and re.search(rb"/(?:Author|Creator|Producer|Title)\s*\(", data):
        meta = ["PDF info"]
    if meta:
        out.append(f"{where}: file metadata ({', '.join(sorted(set(meta)))}); run: privacy_gate.py strip FILE")
    for chunk in (data, zlib_text(data)):
        if chunk:
            strings = "\n".join(re.findall(r"[ -~]{6,}", chunk.decode("latin-1")))
            out += [f.replace(f"{where}:", f"{where} (inside the file):", 1) for f in text_findings(where, strings)
                    if "IP address" not in f]  # binary noise often looks like IP addresses
    return out


def zlib_text(data):
    """Text hidden in compressed PNG or PDF streams."""
    parts = []
    for m in re.finditer(rb"x[\x01\x5e\x9c\xda]", data[:4_000_000]):
        try:
            parts.append(zlib.decompressobj().decompress(data[m.start():m.start() + 2_000_000], 2_000_000))
        except zlib.error:
            continue
        if sum(map(len, parts)) > 20_000_000:
            break
    return b"\n".join(p for p in parts if p)


def check_blob(path, data):
    out = text_findings(f"{path} (file name)", path)
    if Path(path).name == ".env" or path.endswith(".env"):
        out.append(f"{path}: .env file")
    if path.endswith((".pyc", ".pyo")) or "__pycache__" in path:
        out.append(f"{path}: compiled file (can carry local paths)")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return out + binary_findings(path, data)
    return out + text_findings(path, text)


def git(*args, inp=None):
    return subprocess.run(["git", *args], capture_output=True, input=inp, check=True).stdout


def check_commit(sha):
    out = []
    an, ae, cn, ce = git("log", "-1", "--format=%an%x00%ae%x00%cn%x00%ce", sha).decode().strip().split("\0")
    short = sha[:10]
    if (an, ae) != ALLOWED_IDENTITY:
        out.append(f"commit {short}: author is not deepmugs")
    if (cn, ce) != ALLOWED_IDENTITY and not (ce == "noreply@github.com" and (an, ae) == ALLOWED_IDENTITY):
        out.append(f"commit {short}: committer is not deepmugs")
    out += text_findings(f"commit {short} message", git("log", "-1", "--format=%B", sha).decode("utf-8", "replace"))
    for line in git("diff-tree", "-r", "--root", "--no-commit-id", "-z", sha).split(b"\0:"):
        line = line.lstrip(b":")
        if not line:
            continue
        meta, _, path = line.partition(b"\0")
        fields = meta.split()
        if len(fields) < 5 or fields[4].startswith(b"D") or set(fields[3].decode()) == {"0"}:
            continue
        p = path.split(b"\0")[0].decode("utf-8", "replace")
        out += [f"commit {short}: {f}" for f in check_blob(p, git("cat-file", "blob", fields[3].decode()))]
    return out


def commits_to_push(stdin):
    shas = []
    for line in stdin.splitlines():
        parts = line.split()
        if len(parts) != 4 or set(parts[1]) == {"0"}:
            continue
        new = git("rev-list", parts[1], "--not", "--remotes").decode().split()
        shas += [s for s in new if s not in shas]
    return shas


def strip(paths):
    for p in map(Path, paths):
        data = p.read_bytes()
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            out, i = bytearray(data[:8]), 8
            while i + 8 <= len(data):
                n = int.from_bytes(data[i:i + 4], "big")
                if data[i + 4:i + 8] not in (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"):
                    out += data[i:i + 12 + n]
                i += 12 + n
        elif data.startswith(b"\xff\xd8"):
            out, i = bytearray(data[:2]), 2
            while i + 4 <= len(data) and data[i] == 0xFF and data[i + 1] not in (0xD9, 0xDA):
                n = int.from_bytes(data[i + 2:i + 4], "big")
                if data[i + 1] not in (0xE1, 0xED, 0xFE):
                    out += data[i:i + 2 + n]
                i += 2 + n
            out += data[i:]
        else:
            print(f"{p}: not PNG or JPEG; strip it with its own tool (ffmpeg -map_metadata -1, qpdf, ...)")
            continue
        p.write_bytes(bytes(out))
        print(f"{p}: stripped")
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    mode, rest = argv[0], argv[1:]
    if mode == "strip":
        return strip(rest)
    if mode == "hash-terms":  # print the PRIVACY_TERM_HASHES value for the server check, from the local term files
        key = os.urandom(32)
        print("key:" + key.hex())
        print("\n".join(sorted(term_hash(key, t) for t in TERMS)))
        return 0
    if not TERMS and not HASHES:
        print("privacy gate: no denylist terms loaded; refusing (set PRIVACY_TERM_HASHES or the files in ~/.config/ai-channel)")
        return 2
    findings = []
    if mode == "staged":
        names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split(b"\0")
        for n in filter(None, names):
            p = n.decode("utf-8", "replace")
            findings += check_blob(p, git("show", f":{p}"))
    elif mode == "msg":
        findings += text_findings("commit message", Path(rest[0]).read_text())
    elif mode in ("push", "history"):
        shas = commits_to_push(sys.stdin.read()) if mode == "push" else git("rev-list", "HEAD").decode().split()
        for s in shas:
            findings += check_commit(s)
    elif mode == "tree":
        for root in map(Path, rest):
            root = root.resolve()
            if root.is_dir() and (root / ".git").exists():
                files = [root / f for f in git("-C", str(root), "ls-files", "-z").decode().split("\0") if f]
            else:
                files = [root] if root.is_file() else [f for f in root.rglob("*") if f.is_file() and ".git" not in f.parts]
            for f in files:
                rel = str(f.relative_to(root if root.is_dir() else root.parent))
                findings += check_blob(rel, f.read_bytes())
    else:
        print(f"unknown mode {mode}")
        return 2
    print("\n".join(findings) if findings else "privacy gate: clean")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
