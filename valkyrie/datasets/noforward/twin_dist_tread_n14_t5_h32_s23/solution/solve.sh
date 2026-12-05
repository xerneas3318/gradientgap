#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(not x2 and x8 and not x11 and x13) or (not x7 and x8 and x10 and not x13) or (x4 and not x5 and x11 and x12) or (x2 and x4 and x5 and x8) or (x0 and x6 and x7 and not x13)", "confidence": 100}
EOF
