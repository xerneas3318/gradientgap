#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(x5 and x7 and x9) or (x1 and x6 and x9) or (x1 and x4 and x8) or (x0 and not x4 and x7) or (x0 and x3 and not x9)", "confidence": 100}
EOF
