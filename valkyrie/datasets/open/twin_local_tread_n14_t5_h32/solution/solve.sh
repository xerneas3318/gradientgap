#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(not x0 and not x5 and not x7 and not x8) or (not x1 and not x2 and not x5 and x7) or (not x0 and x3 and x6 and x7) or (not x2 and not x5 and x7 and x9 and x10) or (x1 and x7 and x9 and x10) or (x2 and not x5 and not x7 and not x8 and x9 and x11) or (x0 and x2 and x9 and x11)", "confidence": 100}
EOF
