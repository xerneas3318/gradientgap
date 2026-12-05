#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(x7 and not x8 and x9) or (not x0 and x6 and x7) or (x2 and x7 and x8) or (x0 and x1 and x8)", "confidence": 100}
EOF
