#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(not x0 and not x2 and not x6) or (not x3 and x7 and x11) or (not x3 and x7 and x8) or (x1 and x2 and x6)", "confidence": 100}
EOF
