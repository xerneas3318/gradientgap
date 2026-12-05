#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(x2 and x3 and x4) or (not x0 and x1 and x8) or (x0 and x5 and x6) or (x0 and x1 and x4)", "confidence": 100}
EOF
