#!/bin/sh
set -eu
cat > /app/answer.json <<'EOF'
{"expr": "not ((not x2 and not x6 and not x9 and not x11) or (not x1 and not x4 and not x6 and not x9) or (not x2 and not x3 and not x9 and not x11) or (not x1 and not x3 and x6 and not x9) or (not x2 and x4 and not x6 and not x11) or (not x2 and not x3 and x4 and not x11) or (not x2 and x8 and not x9 and not x11) or (not x1 and x6 and x8 and not x9) or (not x2 and x4 and x8 and not x11) or (not x1 and x3 and x4 and x6 and x8) or (not x1 and not x6 and not x9 and not x11) or (not x1 and x4 and not x6 and not x11) or (not x1 and not x3 and x4 and not x11) or (x1 and not x2 and not x6 and not x11) or (x1 and not x2 and not x3 and not x11) or (x1 and not x2 and x8 and not x11) or (x0 and not x4 and not x6 and not x9 and x11) or (x0 and not x3 and x6 and not x9 and x11) or (x0 and x1 and x3 and not x4 and not x6 and x11) or (x0 and x6 and x8 and not x9 and x11) or (x0 and x1 and x3 and x6 and x8 and x11))", "confidence": 100}
EOF
