#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(x2 and not x4 and not x7 and x8 and x10) or (not x1 and x2 and x8 and x10) or (x1 and not x4 and not x7 and x8) or (x1 and not x3 and x6 and x8) or (x0 and not x2 and x5 and x7) or (x0 and x1 and x7 and not x8)", "confidence": 100}
EOF
