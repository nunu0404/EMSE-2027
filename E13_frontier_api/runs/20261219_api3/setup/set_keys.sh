#!/bin/bash
: "${REPRO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"; export REPRO_ROOT  # package root
# E13 API keys: typed by the person who runs the experiment (input hidden), stored in ~/.config/e13_api/keys.env with mode 600.
# Nothing is printed except whether a key was saved and the HTTP status of a free model-lookup request.
# Leave an answer empty to keep the key already stored.
set -u
set +x
umask 077
DIR="$HOME/.config/e13_api"; F="$DIR/keys.env"
mkdir -p "$DIR"; chmod 700 "$DIR"
OLD_A=""; OLD_O=""
if [ -f "$F" ]; then
  OLD_A=$(bash -c "source '$F' >/dev/null 2>&1; printf %s \"\${ANTHROPIC_API_KEY:-}\"")
  OLD_O=$(bash -c "source '$F' >/dev/null 2>&1; printf %s \"\${OPENAI_API_KEY:-}\"")
fi
read -rsp "Anthropic API key (Enter = keep current): " A; echo
read -rsp "OpenAI API key    (Enter = keep current): " O; echo
A=${A:-$OLD_A}; O=${O:-$OLD_O}
A=$(printf %s "$A" | tr -d '[:space:]'); O=$(printf %s "$O" | tr -d '[:space:]')
TMP=$(mktemp "$DIR/.keys.XXXXXX")
{ printf 'export ANTHROPIC_API_KEY=%q\n' "$A"; printf 'export OPENAI_API_KEY=%q\n' "$O"; } > "$TMP"
chmod 600 "$TMP"; mv -f "$TMP" "$F"
unset A O OLD_A OLD_O
echo "saved: $F (mode $(stat -c %a "$F"))"
# free checks: model lookup only (no tokens, no cost)
bash -c "source '$F'; exec ${PYTHON:-python3} -I -" <<'PY'
import os, httpx
a, o = os.environ.get("ANTHROPIC_API_KEY", ""), os.environ.get("OPENAI_API_KEY", "")
print("Anthropic key:", "set" if a else "EMPTY", "| OpenAI key:", "set" if o else "EMPTY")
def get(url, headers):
    try:
        return httpx.get(url, headers=headers, timeout=20).status_code
    except Exception as e:
        return type(e).__name__
if a:
    for m in ("claude-opus-5-5", "claude-haiku-5-5"):
        s = get(f"https://api.anthropic.com/v1/models/{m}", {"x-api-key": a, "anthropic-version": "2023-06-01"})
        print(f"  {m:18s} HTTP {s}", "OK" if s == 200 else "(401 = wrong key, 404 = no access to this model)")
if o:
    s = get("https://api.openai.com/v1/models/gpt-6.2-sol", {"Authorization": f"Bearer {o}"})
    print(f"  {'gpt-6.2-sol':18s} HTTP {s}", "OK" if s == 200 else "(401 = wrong key, 404 = no access to this model)")
PY
