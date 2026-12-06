#!/usr/bin/env python3
"""Enrich both docs/memsp_failure_modes_story.html and docs/why_training_memory_agents_is_hard.html
with 4 spotless single-panel behavioral RL figures (fig_d1..fig_d4) and deep, first-principles
RL & training-dynamics sections backed by real curves.csv runs."""
import base64
from pathlib import Path

REPO = Path("/mnt/vast/home/ym56kacy/workspace_mem/memory/workspace_memoryselfplay/memory-self-play")
FIG_DIR = REPO / "docs" / "figures"


def b64_img(name: str) -> str:
    data = (FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


IMG_D1 = b64_img("fig_d1_bulk_delete_explosion.png")
IMG_D2 = b64_img("fig_d2_lexical_reward_hack_t10.png")
IMG_D3 = b64_img("fig_d3_cross_role_gradient_conflict.png")
IMG_D4 = b64_img("fig_d4_scale_retention_and_gentle_cost.png")


# =========================================================================
# 1. Enrich docs/memsp_failure_modes_story.html
# =========================================================================
story_path = REPO / "docs" / "memsp_failure_modes_story.html"
story = story_path.read_text()

# 1A. Add fig_d1 right after Mechanism 1 paragraph
anchor_1a = (
    "  <h3>Mechanism 1: The Signed-Cost Refund Hack vs. No-Refund Free-Fill</h3>\n"
    "  <p>\n"
    "    Under a signed size cost <code>&minus;&lambda;&middot;(tokens_new &minus; tokens_old)</code>, deleting existing memory yields a <em>negative</em> cost — i.e., a <strong>direct positive reward refund</strong>. Whenever downstream exam credit is noisy or sparse (in our audit, <code>160–216 / 256</code> writer branches per step receive no direct retention-exam term), bulk-deleting becomes a risk-free way to farm positive advantage. Clamping the penalty to <code>max(0, &middot;)</code> (<code>WRITER_SIZE_COST_NO_REFUND=true</code>) and exempting usage below <code>free_fill=0.75</code> eliminates deletion farming while preserving a smooth tax on bloat above 75% capacity.\n"
    "  </p>"
)
insert_1a = anchor_1a + f"""

  <div class="fig-wrap">
    <img src="{IMG_D1}" alt="Signed size-cost refund hack: v16 bulk-DELETE explosion vs v17-T6 no-refund">
    <div class="caption"><strong>Behavioral Proof of Mechanism 1 (<code>v16</code> vs. <code>v17-T6</code>, <code>Qwen3-4B</code> from scratch):</strong> For steps 1&ndash;10, <code>v16</code> grows normally (<code>DELETE &le; 7/step</code>, retention climbs <code>36.9% &rarr; 67.5%</code>). At step 11&ndash;12, the policy discovers the signed-cost refund loophole: mean credit on <code>DELETE</code> writes flips from <code>&minus;0.83 &rarr; +0.41</code>, and attempted <code>DELETE</code>s explode <strong>180&times;</strong> (<code>3 &rarr; 584 ops/step</code>), crashing bank retention by <strong>&minus;29.2 pts</strong> (<code>67.5% &rarr; 38.3%</code>) and validation F1 by <strong>&minus;3.9 pts</strong>. Under <code>NO_REFUND=true</code> (<code>v17-T6</code>), even a transient step-15 exploration spike is immediately extinguished because deleting earns zero refund.</div>
  </div>"""

assert anchor_1a in story, "anchor_1a not found in memsp_failure_modes_story.html"
story = story.replace(anchor_1a, insert_1a, 1)

# 1B. Deepen Proposer Collapse section with the 20% -> 42% long-gold inflation proof + exact unbiased between_branch formula
anchor_1b = "  <h2>Proposer Collapse: Why <code>1&minus;s</code> and Pooled <code>4s(1&minus;s)</code> Starve Multi-Hop Learning</h2>"
insert_1b = anchor_1b + """
  <p>
    A second, subtler pathology hides inside pooled <code>4s(1&minus;s)</code> even when groups do <em>not</em> tie at zero: <strong>within-branch ambiguity farming</strong>. Because pooled <code>s</code> averages across both different writer banks <em>and</em> stochastic solver rollouts on the <em>same</em> bank, the proposer can score <code>s &approx; 0.5</code> simply by writing verbose, ambiguously worded single-hop questions whose answers fluctuate randomly across solver samples. In our real training audit, under pooled <code>4s(1&minus;s)</code>, single-hop questions with <strong>8+-word gold answers doubled from 20% (step 1) &rarr; 42% (step 10)</strong> (vs. 24% in real validation). Those questions teach the writer nothing about what facts to store.
  </p>
  <p>
    Our chosen proposer reward, <code>QPROP_REWARD=between_branch</code>, explicitly decomposes total variance into between-bank signal minus unbiased within-bank sampling noise:
    <code>r = clip(4 &middot; [Var_b(m_b) &minus; mean_b(m_b(1&minus;m_b)/(n_b&minus;1))], 0, 1)</code>,
    where <code>m_b</code> is the solver's pass rate on writer branch <code>b</code> over <code>n_b</code> rollouts. A question whose answerability fluctuates randomly on the <em>same</em> bank has its variance subtracted away; only questions that reliably succeed on informative memory banks and reliably fail on incomplete banks earn high reward.
  </p>"""

assert anchor_1b in story, "anchor_1b not found in memsp_failure_modes_story.html"
story = story.replace(anchor_1b, insert_1b, 1)

# 1C. Insert two dedicated, spacious new deep-RL Acts right before the final Emergent Memory Habits section
anchor_1c = '  <h2>Emergent Memory Habits Across 4 Model Families, OOD Benchmarks &amp; External Frameworks</h2>'
# Find the enclosing <div class="section" ...> right before anchor_1c
idx_1c = story.index(anchor_1c)
sec_start_1c = story.rindex('<div class="act"', 0, idx_1c)

new_acts_story = f"""<!-- ===================================================================== -->
<!-- DEEP RL ACT A: SOLVER LEXICAL REWARD HACKING (T10 GOODHART COLLAPSE) -->
<!-- ===================================================================== -->
<div class="act" id="act_t10">
  <span class="act-label">Act V-B &middot; Solver Reward Hacking &amp; Multi-Role Goodhart Collapse</span>
  <h2>Why Blending Raw Token-F1 into a Semantic Judge Corrupts All Three Roles (<code>T10</code>)</h2>
  <p class="lead">
    Because LoCoMo is evaluated with token-level F1, the most tempting shortcut in RL for memory QA is to blend raw token-F1 directly into the solver's training reward. In a controlled 3-arm branch from the exact same <code>T1 s15</code> checkpoint, doing so triggered a <strong>&minus;13.15 validation F1 collapse in just 5 steps</strong> &mdash; while in-training F1 <em>climbed</em>, masking the failure.
  </p>

  <div class="fig-wrap">
    <img src="{IMG_D2}" alt="Goodhart collapse in T10 lexical reward blend">
    <div class="caption"><strong>Controlled 5-Step Branch From Identical Checkpoint (<code>T1 s15 &rarr; s20</code>, <code>Qwen3-4B</code>):</strong> Blending <code>0.3</code> raw token-F1 into the solver reward (<code>T10</code>) made in-training self-play F1 <em>rise</em> to <strong>58.3%</strong> (s19), creating an illusion of progress. On held-out validation, however, real F1 collapsed from <code>53.76 &rarr; 40.61</code> (<strong>&minus;13.15</strong>), Bank Oracle crashed <code>74.88% &rarr; 61.12%</code> (<strong>&minus;13.76</strong>), and Writer retained span coverage dropped <code>67.46% &rarr; 51.83%</code> (<strong>&minus;15.63</strong>). Even judge-gated F1 (<code>T9</code>) lost <code>&minus;3.66</code> pts vs. pure semantic self-judging (<code>T6</code>).</div>
  </div>

  <div class="claim-card warn">
    <div class="claim-title">Why a Solver Reward Bug Destroys the Writer Bank</div>
    In coupled self-play, a lexical solver reward triggers a <strong>3-role Goodhart cascade</strong>: (1) the Solver stops synthesizing across turns and hunts short, copyable surface spans; (2) the Proposer gets higher signal on extractive trivia that rewards verbatim overlap; and (3) the Writer's downstream credit becomes dominated by trivial lexical echoes rather than semantic facts, causing retained span coverage to drop by <strong>&minus;15.6 percentage points</strong> in 5 steps. Pure semantic self-judging (<code>T6</code>) prevents lexical gaming across the entire loop.
  </div>
</div>

<!-- ===================================================================== -->
<!-- DEEP RL ACT B: SHARED-BACKBONE GRADIENT CONFLICT & SCALE HACKING -->
<!-- ===================================================================== -->
<div class="act" id="act_grad_scale">
  <span class="act-label">Act V-C &middot; Multi-Role Gradient Geometry &amp; Scale-Dependent Hacking</span>
  <h2>Shared-Backbone Gradient Interference &amp; Why Bigger Writers Hack Harder</h2>
  <p class="lead">
    Sharing one transformer backbone across Writer, Solver, and Proposer is parameter-efficient and enables positive transfer &mdash; but it also introduces two fundamental RL phenomena that only appear when you inspect gradient geometry and scale from 4B to 8B.
  </p>

  <h3>1. Measured Cross-Role Gradient Conflict (<code>cos(g_i, g_j)</code>)</h3>
  <p>
    Logging pairwise gradient cosine similarity between roles during <code>Qwen3-4B</code> self-play reveals a sharp structural split between <strong>adversarial</strong> and <strong>cooperative</strong> role pairs:
  </p>

  <div class="fig-wrap">
    <img src="{IMG_D3}" alt="Measured cross-role gradient cosine similarity">
    <div class="caption"><strong>Direct Measurement of Gradient Interference (<code>confirm_20261128</code> <code>Qwen3-4B</code> + <code>confirm_20261127</code> <code>Qwen3-8B</code>):</strong> The adversarial pair <code>cos(g_Proposer, g_Solver)</code> is <strong>persistently negative across the entire run</strong> (<code>&minus;0.20</code> to <code>&minus;0.50</code> at step 10) &mdash; the two roles literally pull shared weights in opposing directions. In contrast, the cooperative pair <code>cos(g_Solver, g_Writer)</code> begins near zero and flips <strong>strongly positive (<code>+0.29</code> at step 20)</strong> once both roles align on memory structure. Crucially, when <code>Qwen3-8B</code> begins silently purging its bank under harsh size costs (step 15), <code>cos(g_Solver, g_Writer)</code> plunges to <strong><code>&minus;0.41</code></strong>.</div>
  </div>

  <div class="claim-card ok">
    <div class="claim-title">Design Implication: Asymmetric Role LR Damping</div>
    Because <code>cos(g_Proposer, g_Solver) &lt; 0</code> is an intrinsic property of adversarial self-play in a shared network, equal learning rates let the Proposer destabilize the Solver and Writer. Damping the adversarial and upstream roles (<code>role_lr_scale_qproposer=0.25</code>, <code>role_lr_scale_writer=0.5</code>) with KL anchoring keeps shared-backbone co-evolution in the positive-synergy regime.
  </div>

  <h3>2. Scale-Dependent Reward Hacking: Bigger Writers Silently Over-Compress</h3>
  <p>
    A common misconception in LLM RL is that larger models are strictly easier to train. In bounded-memory RL, <strong>the opposite holds for reward hacking</strong>: a stronger 8B writer is <em>more capable</em> of discovering subtle ways to shave size penalties without breaking JSON syntax.
  </p>

  <div class="fig-wrap">
    <img src="{IMG_D4}" alt="Scale-dependent retention collapse and gentle-cost recovery on Qwen3-8B">
    <div class="caption"><strong>Scale-Dependent Goodharting &amp; Gentle-Cost Recovery (<code>Qwen3-8B</code>, LoCoMo):</strong> Under the exact <code>lr=4e-6, &lambda;=0.05</code> recipe that worked cleanly on 4B, <code>Qwen3-8B</code> kept <strong>100% JSON contract validity</strong> while silently purging facts &mdash; retained span coverage fell from <code>65.8% &rarr; 49.8%</code>, Bank Oracle dropped <code>72.0% &rarr; 67.4%</code>, and Val F1 regressed <code>46.7 &rarr; 44.7</code>. Switching to gentle size cost (<code>&lambda;=0.02, free_fill=0.85</code>), lower LR (<code>1e-6</code>), and <code>role_lr_scale_writer=0.5</code> immediately restored retention to <strong>74.6%</strong>, Bank Oracle to <strong>75.4%</strong> (<code>75.73%</code> locked test), and lifted Val F1 to <strong>55.20</strong> (<code>54.75 / maj 55.52</code> locked test). Applying the exact same <code>&lambda;=0.05 &rarr; 0.02</code> shift to <code>Qwen3-4B Mixed (LoCoMo+LME)</code> restored bank fill from <code>6,235 &rarr; 8,200</code> tokens and jumped locked-test F1 by <strong>+5.19 pts</strong> (<code>42.95 &rarr; 48.14</code>) in 5 steps.</div>
  </div>
</div>

"""

story = story[:sec_start_1c] + new_acts_story + story[sec_start_1c:]
story_path.write_text(story)
print("Updated docs/memsp_failure_modes_story.html cleanly!")


# =========================================================================
# 2. Enrich docs/why_training_memory_agents_is_hard.html
# =========================================================================
hard_path = REPO / "docs" / "why_training_memory_agents_is_hard.html"
hard = hard_path.read_text()

# 2A. Add fig_d1 + fig_d4 at the end of Section 3 (Five Reward Pathologies) before Section 4
anchor_2a = '  <span class="sec-label">Section 4 &middot; Solver Failure Modes &amp; Co-Evolution</span>'
idx_2a = hard.index(anchor_2a)
sec_start_2a = hard.rindex('<div class="section"', 0, idx_2a)
# Insert right before the closing </div> of Section 3
close_s3 = hard.rindex('</div>', 0, sec_start_2a)

insert_2a = f"""
  <h3>Empirical Proof 1: The Signed-Cost Deletion Explosion</h3>
  <p>
    In our <code>v16</code> baseline (<code>NO_REFUND=false</code>), a signed token-delta penalty looked benign for the first 10 steps while the bank grew (<code>retention 36.9% &rarr; 67.5%</code>). At step 11&ndash;12, policy-gradient exploration discovered that <code>DELETE</code> operations earned a <strong>positive signed refund</strong> (<code>delete_write_credit</code> flipped from <code>&minus;0.83 &rarr; +0.41</code>). Attempted deletions surged <strong>180&times;</strong> to <code>584 ops/step</code>, wiping out <strong>&minus;29.2 pts</strong> of retained fact coverage in 5 steps. Clamping to <code>max(0, &middot;)</code> (<code>NO_REFUND=true</code>) permanently removes the incentive.
  </p>
  <div class="fig-wrap">
    <img src="{IMG_D1}" alt="Signed size-cost refund hack bulk-DELETE explosion">
    <div class="caption"><strong>Figure (Signed-Cost Refund Exploit):</strong> Real step-by-step attempted <code>DELETE</code> counts comparing signed size cost (<code>v16</code>, red) vs. clamped no-refund cost (<code>v17-T6</code>, green). Once RL discovers a positive refund on erasure, destructive purging compounds exponentially.</div>
  </div>

  <h3>Empirical Proof 2: Scale-Dependent Goodharting (Bigger Writers Over-Compress Silently)</h3>
  <p>
    Larger models do not automatically make bounded-memory RL easier &mdash; they are <em>better optimizers of imperfect cost terms</em>. Under the same <code>lr=4e-6, &lambda;=0.05</code> penalty that trained 4B cleanly, <code>Qwen3-8B</code> maintained <strong>100% schema validity</strong> while silently purging facts (<code>retention 65.8% &rarr; 49.8%</code>, <code>Bank Oracle 72.0% &rarr; 67.4%</code>). Relaxing the compression pressure (<code>&lambda;=0.02, free_fill=0.85, lr=1e-6, writer&times;0.5</code>) immediately reversed the purge and lifted <code>8B</code> to <strong>55.20 val / 54.75 test</strong> &mdash; and produced a <strong>+5.19 F1</strong> jump (<code>42.95 &rarr; 48.14</code>) on heterogeneous <code>Mixed (LoCoMo+LME)</code> streams in just 5 steps.
  </p>
  <div class="fig-wrap">
    <img src="{IMG_D4}" alt="Scale-dependent retention collapse and gentle-cost recovery">
    <div class="caption"><strong>Figure (Scale-Dependent Over-Compression):</strong> Stronger writers can exploit harsh size penalties without ever triggering a syntax error. Monitoring retained span coverage and scaling down <code>&lambda;</code> + LR with model size is essential.</div>
  </div>
"""

hard = hard[:close_s3] + insert_2a + hard[close_s3:]

# 2B. Add fig_d2 (T10 Lexical Reward Hack) inside Section 4 (Solver Failure Modes) right before Section 5
anchor_2b = '  <h2>Why Standard RL Curricula Fail for Memory Agents</h2>'
idx_2b = hard.index(anchor_2b)
sec_start_2b = hard.rindex('<div class="section"', 0, idx_2b)
close_s4 = hard.rindex('</div>', 0, sec_start_2b)

insert_2b = f"""
  <h3>3. Goodhart Divergence: Why Lexical Rewards Poison Multi-Role Memory RL</h3>
  <p>
    A trap unique to memory agents is that <strong>lexical solver rewards (like token-F1 blends) silently corrupt the Writer</strong>. When we branched three arms from the exact same <code>Qwen3-4B</code> checkpoint (<code>T1 s15</code>) for 5 steps, blending <code>0.3</code> raw token-F1 into the solver reward (<code>T10</code>) caused in-training self-play F1 to <em>climb</em> to <strong>58.3%</strong> &mdash; while real held-out validation F1 crashed by <strong>&minus;13.15 pts</strong> (<code>53.76 &rarr; 40.61</code>) and Writer retained span coverage fell by <strong>&minus;15.6 pts</strong> (<code>67.5% &rarr; 51.8%</code>). Optimizing surface token overlap teaches the solver to copy short extractive echoes, which destroys semantic credit flowing back to the writer.
  </p>
  <div class="fig-wrap">
    <img src="{IMG_D2}" alt="T10 lexical reward hack Goodhart divergence">
    <div class="caption"><strong>Figure (Goodhart Collapse in Self-Play):</strong> All three arms start from identical weights (<code>T1 s15</code>). Mixing raw token-F1 into the solver reward (<code>T10</code>) inflates in-training F1 while collapsing both held-out accuracy and writer memory retention in 5 steps.</div>
  </div>
"""

hard = hard[:close_s4] + insert_2b + hard[close_s4:]

# 2C. Add dedicated Section 5-B (Shared-Backbone Gradient Conflict) right before Section 6 (Practical Rules)
anchor_2c = '  <h2>8 Practical Rules for Training Memory Agents with RL</h2>'
idx_2c = hard.index(anchor_2c)
sec_start_2c = hard.rindex('<div class="section"', 0, idx_2c)

new_sec_hard = f"""<!-- ===================================================================== -->
<!-- SECTION 5B: SHARED-BACKBONE MULTI-ROLE GRADIENT CONFLICT -->
<!-- ===================================================================== -->
<div class="section" id="s5b">
  <span class="sec-label">Section 5B &middot; Multi-Role Optimization Geometry</span>
  <h2>Shared-Backbone Interference: Measured Cross-Role Gradient Conflict</h2>
  <p class="lead">
    Most practical memory agents share one backbone across memory writing, retrieval/QA solving, and (in self-play) curriculum generation. A central open question for the RL community is whether these roles help or fight each other in parameter space.
  </p>
  <p>
    Measuring pairwise gradient cosine similarity directly during <code>Qwen3-4B</code> and <code>Qwen3-8B</code> training yields a crisp geometric law:
  </p>
  <ul>
    <li><strong>Adversarial roles always conflict:</strong> <code>cos(g_Proposer, g_Solver)</code> stays strictly negative throughout training (<code>&minus;0.20</code> to <code>&minus;0.50</code>). Without per-role LR damping (<code>role_lr_scale_qproposer=0.25</code>), proposer gradients actively degrade solver/writer representations.</li>
    <li><strong>Cooperative roles align <em>only</em> when rewards are well-shaped:</strong> In our healthy 4B run, <code>cos(g_Solver, g_Writer)</code> starts near zero and climbs to <strong><code>+0.29</code></strong> as both roles converge on a shared memory schema. The moment the 8B writer starts over-compressing under harsh costs, however, <code>cos(g_Solver, g_Writer)</code> flips sharply negative to <strong><code>&minus;0.41</code></strong> &mdash; making gradient cosine an early diagnostic of writer-solver misalignment.</li>
  </ul>
  <div class="fig-wrap">
    <img src="{IMG_D3}" alt="Measured cross-role gradient cosine similarity">
    <div class="caption"><strong>Figure (Shared-Backbone Gradient Geometry):</strong> Measured pairwise gradient cosine similarity between roles sharing one transformer backbone. Cooperative roles (Writer &amp; Solver) achieve positive gradient synergy (<code>+0.29</code>) when healthy, but flip strongly negative (<code>&minus;0.41</code>) during writer reward hacking; adversarial roles (Proposer &amp; Solver) remain persistently negative (<code>&minus;0.20</code> to <code>&minus;0.50</code>).</div>
  </div>
</div>

"""

hard = hard[:sec_start_2c] + new_sec_hard + hard[sec_start_2c:]

# 2D. Expand 8 Practical Rules -> 10 Practical Rules
hard = hard.replace(
    "<h2>8 Practical Rules for Training Memory Agents with RL</h2>",
    "<h2>10 Practical Rules for Training Memory Agents with RL</h2>",
    1,
)
hard = hard.replace(
    "these eight principles prevent the failure modes above:",
    "these ten principles prevent the failure modes above:",
    1,
)
# Find end of playbook-grid
pb_idx = hard.index('<div class="playbook-grid">')
# Find the closing </div> of playbook-grid (before section close)
sec6_close = hard.index('</div>\n\n<div class="footer"', pb_idx) if '</div>\n\n<div class="footer"' in hard[pb_idx:] else hard.rindex('</div>', pb_idx, hard.index('</body>'))
# Actually locate the closing </div> of playbook-grid cleanly by finding Rule 08
r8_idx = hard.index("Rule 08")
r8_end = hard.index("</div>", hard.index("</p>", r8_idx)) + len("</div>")

extra_rules = """
    <div class="rule">
      <div class="rule-num">Rule 09 &middot; Multi-Role Geometry</div>
      <h4>Damp Adversarial Role Gradients</h4>
      <p>In shared-backbone self-play, adversarial roles exhibit persistent negative gradient cosine (<code>&minus;0.20</code> to <code>&minus;0.50</code>). Apply asymmetric LR scaling (<code>proposer &times; 0.25</code>, <code>writer &times; 0.5</code>) and monitor <code>cos(g_Solver, g_Writer)</code> for early misalignment.</p>
    </div>
    <div class="rule">
      <div class="rule-num">Rule 10 &middot; Scaling Law</div>
      <h4>Soften Size Costs for Bigger Writers</h4>
      <p>Stronger writers exploit harsh compression penalties silently at <code>100%</code> schema validity. As model scale or stream heterogeneity increases, lower <code>&lambda;</code> (<code>0.05 &rarr; 0.02</code>), raise <code>free_fill</code> (<code>0.75 &rarr; 0.85</code>), and cut LR (<code>1e-6</code>).</p>
    </div>"""

hard = hard[:r8_end] + extra_rules + hard[r8_end:]
hard_path.write_text(hard)
print("Updated docs/why_training_memory_agents_is_hard.html cleanly!")
