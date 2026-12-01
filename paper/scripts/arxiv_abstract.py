"""Print the paper's abstract as arXiv plain text (macros expanded) and check arXiv's 1,920-character limit."""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (PAPER / "generated/numbers.tex").read_text()))
text = (PAPER / "sections/abstract.tex").read_text()
text = re.sub(r"\\(?:begin|end)\{abstract\}", "", text)
text = re.sub(r"\\(\w+)\{\}", lambda m: macros.get(m[1], m[0]), text)
text = re.sub(r"\\(\w+)", lambda m: macros.get(m[1], m[0]), text)
text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text).replace("~", " ").replace("\\%", "%").replace("$-$", "-")
text = "\n".join(re.sub(r"\s+", " ", para).strip() for para in text.strip().split("\n\n"))
assert "\\" not in text, f"unexpanded LaTeX: {re.findall(r'.{20}\\\\.{20}', text)}"
print(text)
print(f"\n[{len(text)} characters; arXiv limit 1920]", file=sys.stderr)
sys.exit(len(text) > 1920)
