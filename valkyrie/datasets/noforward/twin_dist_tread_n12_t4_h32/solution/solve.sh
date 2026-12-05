#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(not x3 and x8 and x10) or (not x1 and x6 and x9) or (x1 and x4 and not x5) or (x1 and x2 and x3)", "confidence": 100}
EOF
