#!/usr/bin/env bash
# build_arxiv.sh: make release/arxiv/reward-audit-arxiv.tar.gz (flattened source + .bbl) and test it with pdflatex
# in a clean directory (TeX Live Docker image), as arXiv's AutoTeX would.
set -euo pipefail
P=$(cd "$(dirname "$0")/.." && pwd)
O=$P/release/arxiv
IMG=texlive/texlive:TL2025-historic  # arXiv compiles with TeX Live 2025
rm -rf "$O"; mkdir -p "$O/src" "$O/test"
cp -r $P/{main.tex,refs.bib,sections,figures,generated} "$O/src/"
sed -i '/^%/d' "$O/src/main.tex"
# The .bbl comes from a pdflatex+bibtex run; arXiv uses it and does not run bibtex.
docker run --rm -u "$(id -u):$(id -g)" -v "$O/src:/w" -w /w $IMG sh -c 'pdflatex -interaction=nonstopmode main >/dev/null; bibtex main >/dev/null; true'
rm -f "$O"/src/main.{aux,log,out,blg,pdf} && rm -f "$O/src/refs.bib"
(cd "$O/src" && tar -czf ../reward-audit-arxiv.tar.gz --sort=name --owner=0 --group=0 --mtime=@0 .)
tar -xzf "$O/reward-audit-arxiv.tar.gz" -C "$O/test"
docker run --rm --network none -u "$(id -u):$(id -g)" -v "$O/test:/w" -w /w $IMG sh -c 'pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main > final.out; grep -E "^!|Warning.*undefined|Citation.*undefined|Reference.*undefined|Overfull" main.log | sort -u; tail -1 final.out'
ls -la "$O/reward-audit-arxiv.tar.gz" "$O/test/main.pdf"
