#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(not x1 and not x10 and x12 and not x13) or (not x1 and not x5 and not x7 and x10) or (not x7 and x9 and x11 and not x13) or (x4 and x7 and not x9 and x10) or (x0 and x7 and x9 and x13) or (x0 and x1 and x4 and not x9)", "confidence": 100}
EOF
