# A32: generation strips on busier scenes (fire hydrant, polar bear) with every window-D ablation row

Branch `A31-generation-strips` (follow-up to A31, own output folder because one job may claim a results folder). Visualisation only; no quantitative claim.

**Why:** the user found the A31 random prompts too simple ("something like fire hydrant one is better"). The two deck examples, chosen by hand earlier, have busier scenes: 558436 fire hydrant (A27/A28) and 541911 polar bear (A16). Both are test prompts. **These rows are hand-picked, not drawn;** figures made from them will say so.

**Methods (39 per prompt):** the 22 A31 methods (`trace.run31`), plus every window-D ablation row not already among them (`trace.a32_ladder`, 17): the E61 window-D ladder rows, push + nudges right after (`winD_runa_push_p075`) and nudges only, no push (`ladA_2b`, shared by every window with the guidance point after step 2).

**Fidelity check, noise, networks, frames:** as A31 (replicate-0 test noise and networks; each traced final must equal an untraced run, mean pixel difference ≤ 1).

**Resources:** 1 job, 1× L40S, bu-mlb, about 10 min (A31: 176 traces in 867 s); h_rt 2 h. Output `results/A32-hydrant-strips` on bu-mlb with a link back.
