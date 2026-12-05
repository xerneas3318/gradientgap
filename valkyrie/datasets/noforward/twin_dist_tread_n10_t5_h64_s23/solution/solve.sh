#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(not x3 and x5 and not x8) or (not x4 and x5 and x9) or (x2 and x8 and not x9) or (x1 and not x7 and x9) or (x1 and x8 and x9)", "confidence": 100}
EOF
