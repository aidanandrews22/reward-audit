#!/usr/bin/env bash
# stage_release.sh: build paper/release/staging/{github,osf} (local only; nothing is published).
# No video or frames are staged. Logs lose credential-manager lines and local home paths; everything else is copied as is.
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)
R=$P/paper/release
S=$R/staging
rm -rf "$S"; mkdir -p "$S/github" "$S/osf"
G=$S/github

cp $R/README-draft.md $G/README.md
cp $R/{LICENSE,LICENSE-DATA.md} $G/
cp $P/pyproject.toml $P/uv.lock $G/
mkdir -p $G/{pilot/runs,gpu/runs,blind,paper/scripts,data}
cp $P/pilot/{audit.py,fetch_roboarena.py,score.py,run_phase1.sh,static_tail_eps.txt,success_eps.txt} $G/pilot/
cp $P/pilot/runs/{gpt61terra,gem3flash,qwen3vl235}.jsonl $G/pilot/runs/
cp $P/gpu/{conditions.py,qwen_video.py,run_all.sh,run_robometer.py,run_roboreward.py,run_topreward.py,score_trained.py} $G/gpu/
cp $P/gpu/runs/{robometer4b,roboreward8b,topreward_qwen3vl8b,topreward_qwen3vl8b_asis}.jsonl $G/gpu/runs/
cp $P/blind/{overlap.py,roboreward_overlap.json,rrb_blind.py,rrb_length.py,rrb_test_lengths.json,rrb_val_lengths.json} $G/blind/
cp -r $P/paper/{main.tex,refs.bib,sections,figures,generated} $G/paper/
cp $P/paper/scripts/{make_results.py,stage_release.sh,build_arxiv.sh,arxiv_abstract.py} $G/paper/scripts/
# Episode metadata (instruction, label, policy, RoboArena session path, clip stats) for the 600 episodes; frames are not released.
python3 -I -c 'import json,sys,pathlib
for m in sorted(pathlib.Path(sys.argv[1]).glob("*/meta.json")): print(json.dumps({"episode": m.parent.name, **json.loads(m.read_text())}))' $P/pilot/data > $G/data/episodes.jsonl

# OSF: all run records and logs, including failed smoke runs, the credit-failure logs and the dropped Gemini 3.1 Pro probe.
tmp=$(mktemp -d); mkdir -p $tmp/records/{pilot,gpu}
cp $P/pilot/runs/* $tmp/records/pilot/; cp $P/gpu/runs/* $tmp/records/gpu/
cp $P/pilot/{fetch300.log,score_seed0.txt,score_phase1_partial.txt,score_phase1_terra.txt} $P/gpu/{score_trained.txt,score_phase1.txt} $P/blind/rrb_*.txt $tmp/records/
find $tmp/records -name '*.log' -exec sed -i -e '/[Ii]nfisical/d' -e "s|$HOME|~|g" {} +
tar -C $tmp -cf - --mtime=@0 --owner=0 --group=0 --numeric-owner --sort=name records | gzip -n > $S/osf/records.tar.gz
rm -rf $tmp

(cd $S && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
du -sh $G $S/osf
