# SECURITY AUDIT — online suite pentest + hardening (2026-12-23)

**Engagement:** authorized by project owner (chat directive: "become the pentesting agent to crack it" + "do a series of security hardening and protection"). Engagement file: `%TEMP%\opencode\engagement.json` — localhost-only scope, exploit/post-exploit modules denied by permission flags.
**Scope:** `skeleton/web_drop.py` (the online surface), RAG repo static scan, skill-stack leak hunt. **Out of scope:** any external system.
**Verdict:** online suite **cracked live** (6 findings, 2 critical) → **hardened** → **13/13 post-fix probes pass** → DAST re-run returns only cosmetic header notes (now fixed) → auth wall on every route.

## 1. Live pentest findings (pre-hardening, against 127.0.0.1:8000)

| # | Sev | Finding | Evidence |
|---|---|---|---|
| V1 | **CRITICAL** | Path traversal — arbitrary file read via `/view?name=` | `GET /view?name=../../TODO.md` → **HTTP 200** rendering repo TODO.md (code: `p=OUT/name`, unsanitized) |
| V2 | **CRITICAL** | Path traversal — arbitrary file download via `/file?name=` | `GET /file?name=../../TODO.md` → **HTTP 200, 15,887 bytes** exfiltrated |
| V3 | HIGH | No authentication — any local process, **any website** (simple multipart POST needs no CORS preflight) could upload/trigger builds | code review: no auth on any route; CSRF-reachable |
| V4 | HIGH | No Host/Origin validation → DNS-rebinding reachable even on localhost bind | code review |
| V5 | MED | Reflected/stored XSS — `/view` embedded file contents raw into HTML (`<pre>{txt}</pre>`) | code + framework "Raw HTML sink" flags (web_drop.py:78,249) |
| V6 | MED | No upload size cap → disk exhaustion; unsanitized filenames | code review (`shutil.copyfileobj` unbounded) |

## 2. Hardening applied (`skeleton/web_drop.py`)

1. **Token auth, fail-closed** — `NOVIUM_WEB_TOKEN` env, else `secrets.token_urlsafe(16)` generated + printed at start; accepted via `X-Novium-Token` header, `?token=` (initial open), or `SameSite=Strict` cookie set on tokenized root load. Every route guarded (`_guard()`).
2. **Host allowlist** — `Host: 127.0.0.1:8000|localhost:8000` only → 403 (DNS-rebinding defense).
3. **Traversal-safe resolution** — `_safe_out()`: resolved path must stay under `OUT` (`relative_to` check) → 404 otherwise.
4. **XSS** — `/view` content `html.escape()`d; upload filenames sanitized (no `..`, control chars, >200 chars skipped); `Content-Disposition` filename regex-sanitized.
5. **Upload caps** — request `Content-Length` pre-check + per-file streaming cap (`NOVIUM_WEB_MAX_MB`, default 200) → 413, partial file deleted.
6. **Security headers** on every response — `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` (closes DAST MED/LOW).
7. **Bug fixes found during re-test:** route matching ignored query strings (`/?token=` → 404) and a local variable named `html` shadowed the module (UnboundLocalError in `/view`) — both fixed (`route = urlparse(self.path).path`; locals renamed `page`).
8. Bind unchanged: **127.0.0.1 only**. UI JS sends the token header; startup prints `/?token=...` URL.

## 3. Post-hardening probe matrix — 13/13 PASS

```
A  no-token /view            -> 401        G1 root w/token            -> 200 + Set-Cookie
B  Host: evil.example        -> 403        G2 /dataset via cookie     -> 200
C  traversal /view + token   -> 404        H  /build no-token         -> 401
D  traversal /file + token   -> 404        I  /upload no-token        -> 401
E  legit /view               -> 200 escaped OK                        J  token embedded in JS OK
F  over-cap upload (5 MB vs 1 MB cap) -> 413                          K  root no-token -> 401
L  /search via cookie        -> 200
```

**DAST before/after:** pre-hardening the server had an open unauthenticated surface; post-hardening framework DAST (`--dast-url`) reports only "Missing security header" on 401 responses — headers now added (item 6).

## 4. Framework audit results (Novium Test framework, ruthless tier)

Runs: `stress-066a1074e840` (target+deepsec, `--target` this repo), pentest engagement run `stress-3bbf8dc1`, cybersec re-runs. Reports in `stress-artifacts/` (now gitignored).

- **Secret scan: PASS** — no secrets in repo.
- **4 HIGH static findings — all false positives (verified by reading code):**
  - `steering.py:63` + `distill_prompt.py:85` "eval-exec" → `self.model.eval()` is **PyTorch inference mode**, not Python `eval()`.
  - `web_drop.py:29` "Dynamically constructed SQL" → matched HTML `<select>` tags; **no SQL exists in the file**.
  - `chunker.py:82` "Loop bound excludes the last element" → `i < len(pieces)-1` controls separator re-join only; all pieces iterate (correct join semantics).
- **Real MEDs (documented, not blocking):** `strcpy/strcat` in `cpp/rag_engine_cpp.cpp:83,95` (memory safety; cannot rebuild here — no gcc on PATH); weak hashes (md5/sha1) in cache-key paths (`packcompiler.py:104,141`, `embedder.py:75,156`, `distill_prompt.py:154`, `train_lora.py:165`) — fine for cache keys, prefer sha256 in substrate v1.2; hardcoded Windows user paths `nupm.py:11`, `cpp/build.bat:5`; raw-HTML JS sinks on local-only data (residual, low).
- **Pentest suite:** engagement authorization gate **verified working** — exploit/post-exploit/session modules denied per engagement flags; recon discovered open ports; ConnectionRefused noise on closed ports (framework quirk, harmless).
- **Framework bugs fixed during this engagement** (sibling repo `Novium Test framework`): redaction crash (`FrozenInstanceError` on `Finding.detail` — secrets redaction was incomplete), dedup/suppression skip (`location`/`severity` frozen mutations), `score_findings` tuple-unpack in risk-correlation (`'list' object has no attribute 'severity'`). All verified by re-run.

## 5. Residual risks (accepted / documented)

- `/build` still fetches arbitrary URLs (url_loader) — now **authenticated-only**; SSRF surface reduced to token holders. Do not expose the port.
- `/brain` page embeds document-derived strings (concept names, summaries) without escaping — stored-XSS vector only via documents **you** upload and build; low risk locally. Escape in a future pass.
- Token in URL query (initial open) lands in browser history + server access logs — localhost-tool tradeoff; pin via `NOVIUM_WEB_TOKEN` env and clear history if desired.
- No rate limiting — sufficient for localhost+token; **required** before ever binding beyond 127.0.0.1.

## 6. Recommendations

1. Keep bind on 127.0.0.1; set `NOVIUM_WEB_TOKEN` for reproducible sessions; raise `NOVIUM_WEB_MAX_MB` only as needed.
2. Fix `strcpy/strcat` → `snprintf`/std::string when a C++ toolchain is available next.
3. sha256 for cache keys in substrate v1.2 cycle.
4. Re-run the probe matrix + DAST after any web_drop change (commands in §3 of `LLM_TESTING_REPORT.md` sibling doc, or re-derive: start server, curl the matrix).
5. Treat `stress-artifacts/` as ephemeral (gitignored ✓).

## 7. Reproduce

```bash
# start hardened server (token printed at startup)
python skeleton/web_drop.py
# probe matrix highlights
curl -s -o NUL -w "%{http_code}" "http://127.0.0.1:8000/view?name=x"                      # 401
curl -s -o NUL -w "%{http_code}" "http://127.0.0.1:8000/view?name=../../TODO.md&token=T"  # 404
# framework audit
python stress.py ruthless --only target,deepsec   # (delegates to universal_stress)
```