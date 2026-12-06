#!/usr/bin/env python3
"""Re-embed freshly rendered docs/figures/fig_b*.png into both HTML essays by exact alt text."""
import base64
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "docs" / "figures"

ALT_TO_PNG = {
    "KL precursor to writer format collapse": "fig_b1_kl_precursor.png",
    "KL spike precedes format collapse": "fig_b1_kl_precursor.png",
    "Solver abandons search when bank empties": "fig_b2_solver_abandonment.png",
    "Without citations writer spams ADDs": "fig_b3_citations_add_spam.png",
    "Uncited writer spams ADDs": "fig_b3_citations_add_spam.png",
    "Budget pressure forces UPDATE consolidation": "fig_b4_budget_consolidation.png",
    "Tight budgets force UPDATE consolidation": "fig_b4_budget_consolidation.png",
    "Rewarded duplicate entry padding": "fig_b5_duplicate_padding.png",
    "Duplicate-entry padding late in training": "fig_b5_duplicate_padding.png",
    "Cross-family behavioral emergence": "fig_b6_cross_family_emergence.png",
}

b64_cache = {}
for png in set(ALT_TO_PNG.values()):
    p = FIG_DIR / png
    if p.exists():
        b64_cache[png] = base64.b64encode(p.read_bytes()).decode("ascii")

for rel in ["docs/memsp_failure_modes_story.html", "docs/why_training_memory_agents_is_hard.html"]:
    path = REPO / rel
    html = path.read_text()
    replaced = 0

    def _sub(m):
        nonlocal replaced
        alt = m.group(2)
        png = ALT_TO_PNG.get(alt)
        if png and png in b64_cache:
            replaced += 1
            return f'<img src="data:image/png;base64,{b64_cache[png]}" alt="{alt}">'
        return m.group(0)

    new_html = re.sub(r'<img src="data:image/png;base64,([^"]+)" alt="([^"]+)">', _sub, html)
    path.write_text(new_html)
    print(f"Updated {rel}: replaced {replaced} embedded figures")
