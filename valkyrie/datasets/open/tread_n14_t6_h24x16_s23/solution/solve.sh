#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(x6 and x8 and not x9 and not x11) or (x2 and not x4 and x9 and not x10) or (not x0 and x1 and x4 and x13) or (x1 and x3 and not x4 and x12) or (x0 and x9 and x11 and x13) or (x0 and x2 and not x9 and not x10)", "confidence": 100}
EOF
