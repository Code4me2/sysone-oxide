#!/usr/bin/env bash
# Make the groundhog-1 reference (R1): OneJev@81ce62f + groundhog-1's serve.patch, installed editable into its own
# venv pinned to transformers 5.17.0 (the groundhog constraints.txt), with the sm_121 torch build of the shared
# reference venv. Idempotent: an existing patched copy is verified against a fresh application of the patch, and the
# venv is only created when missing. The unpatched OneJev copy and the elephant venv are never modified.
#
#   bash reference/setup_groundhog.sh
#
# Overrides (env): SYSONE_REF (default /home/velvet/Desktop/sysone-ref), GROUNDHOG_UPSTREAM (default
# $SYSONE_REF/groundhog-upstream: serve.patch, setup.sh, constraints.txt from `hf download baselabs/groundhog-1
# serve.patch setup.sh constraints.txt --local-dir <dir>` at revision f4e4a46e).
set -euo pipefail

REF=${SYSONE_REF:-/home/velvet/Desktop/sysone-ref}
UP=${GROUNDHOG_UPSTREAM:-$REF/groundhog-upstream}
SRC=$REF/OneJev
DST=$REF/OneJev-groundhog
BASE_VENV=$REF/venv
VENV=$REF/venv-groundhog
PY=$VENV/bin/python
PATCH=$UP/serve.patch
CONSTRAINTS=$UP/constraints.txt
ONEJEV=81ce62f1597c91e46767d4d02d6ac2e18534fe94
PATCH_SHA=c76a20d7367daa18575d13570505ca1a8cad1f89ab4f9dce6c901ce6b7d481ba
CONSTRAINTS_SHA=177adaf310722f83f9d04e510871fb190ccec945fea2538c0ece73482651dfcd

die() { echo "setup_groundhog.sh: $*" >&2; exit 1; }
[ -f "$PATCH" ] || die "missing $PATCH (hf download baselabs/groundhog-1 serve.patch setup.sh constraints.txt --local-dir $UP)"
[ -f "$CONSTRAINTS" ] || die "missing $CONSTRAINTS"
[ "$(sha256sum "$PATCH" | cut -d' ' -f1)" = "$PATCH_SHA" ] || die "$PATCH is not groundhog-1@f4e4a46e's serve.patch"
[ "$(sha256sum "$CONSTRAINTS" | cut -d' ' -f1)" = "$CONSTRAINTS_SHA" ] || die "$CONSTRAINTS is not groundhog-1@f4e4a46e's constraints.txt"
head=$(git -C "$SRC" rev-parse HEAD) || die "$SRC is not a git checkout"
[ "$head" = "$ONEJEV" ] || die "$SRC is at $head, expected $ONEJEV"

# 1. The venv: a copy of the elephant reference venv (torch 2.13.0+cu132, which runs on sm_121; no other CUDA build
#    is downloaded), then the groundhog pins. Only the serving stack's packages are taken from constraints.txt.
if [ ! -x "$PY" ]; then
    [ -x "$BASE_VENV/bin/python" ] || die "missing base venv $BASE_VENV"
    cp -a "$BASE_VENV" "$VENV"
    sed -i "s#$BASE_VENV\$#$VENV#" "$VENV/pyvenv.cfg"
    sed -i "s#$BASE_VENV\\b#$VENV#g" "$VENV"/bin/activate*
    grep -l "^#!$BASE_VENV/bin/python" "$VENV"/bin/* 2>/dev/null | xargs -r sed -i "1s#^\#!$BASE_VENV/bin/python#\#!$VENV/bin/python#"
    "$PY" -m pip install -q -c "$CONSTRAINTS" transformers huggingface_hub tokenizers safetensors accelerate fastapi \
        starlette pydantic pydantic_core uvicorn
    echo "created $VENV"
fi

# 2. OneJev + serve.patch, applied to a scratch copy and compared byte for byte with the installed copy.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
(cd "$SRC" && tar --exclude=.git --exclude=__pycache__ --exclude='*.egg-info' -cf - .) | (cd "$scratch" && tar -xf -)
(cd "$scratch" && GIT_CEILING_DIRECTORIES="$(dirname "$scratch")" git apply "$PATCH")
if [ ! -d "$DST" ]; then
    mkdir -p "$DST"
    (cd "$scratch" && tar -cf - .) | (cd "$DST" && tar -xf -)
    echo "created $DST"
fi
diff -r -q -x __pycache__ -x '*.egg-info' "$scratch" "$DST" || die "$DST differs from OneJev@$ONEJEV + groundhog serve.patch"
echo "verified $DST == OneJev@${ONEJEV:0:7} + groundhog serve.patch (sha256 ${PATCH_SHA:0:16}...)"

loc=$("$PY" -I -c 'import qev, os; print(os.path.dirname(os.path.dirname(os.path.abspath(qev.__file__))))' 2>/dev/null || true)
if [ "$loc" != "$DST" ]; then
    "$PY" -m pip uninstall -q -y qev 2>/dev/null || true
    "$PY" -m pip install -q --no-deps -e "$DST"
fi

# 3. The versions the reference is pinned to.
"$PY" -I - <<'EOF'
import compressed_tensors, torch, transformers, tokenizers, huggingface_hub
import qev, qev.readout, qev.engine, qev.server
assert transformers.__version__ == "5.17.0", transformers.__version__
assert torch.__version__.startswith("2.13.0"), torch.__version__
# the W4A4 QDQ semantics (TENSOR_GROUP dynamic scales, _dequantize) are compressed-tensors 0.20.1's
assert compressed_tensors.__version__ == "0.20.1", compressed_tensors.__version__
print("qev importable from", qev.__file__)
print(f"torch {torch.__version__}, transformers {transformers.__version__}, tokenizers {tokenizers.__version__}, "
      f"huggingface_hub {huggingface_hub.__version__}, compressed-tensors {compressed_tensors.__version__}")
EOF
