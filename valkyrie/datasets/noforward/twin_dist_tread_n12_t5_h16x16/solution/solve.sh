#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "(x2 and not x7 and x9 and x11) or (x1 and x6 and x10 and not x11) or (x1 and x3 and x10 and x11) or (x0 and x3 and not x4 and x9) or (x0 and not x2 and x3 and x7)", "confidence": 100}
EOF
