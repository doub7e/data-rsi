#!/bin/bash
set -euo pipefail
dest=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/runs/harness-source
site=$(/opt/harbor/bin/python -c "import harbor,os;print(os.path.dirname(harbor.__file__))")
echo "harbor at $site"
/opt/harbor/bin/python -c "import harbor; print(getattr(harbor,'__version__','?'))" > $dest/version.txt || true
cd "$site/.." && tar czf $dest/harbor-src.tgz harbor
/opt/harbor/bin/pip freeze > $dest/pip-freeze.txt 2>/dev/null || true
ls -la $dest
