Proposal: Guidance-Responsive Macro-Step Distillation

Objective: Develop a few-step diffusion or flow generator that preserves a multi-step teacher’s response to guidance introduced inside a skipped sampling interval. The goal is improved controllability on unseen constraints while maintaining generation quality, diversity, and low inference cost.



Hypothesis. Matching ordinary teacher outputs does not explicitly preserve how intermediate guidance changes later states. Learning this response may enable more accurate control during a large student sampling step.

Method and Flow

Use a pretrained teacher and train a student whose individual steps replace several teacher steps.

For each training example:

Run the teacher across an interval to obtain an unguided endpoint (y).

Repeat from the same starting state, applying a guidance perturbation at an intermediate time $$(\tau)$$, to obtain endpoint $$(y_c)$$.

Train the student to reproduce both the ordinary endpoint and the guidance-induced change.

For a differentiable constraint loss $$(\mathcal L_c)$$, guidance is:

$$[g_\tau=-\nabla_{x_\tau}\mathcal L_c(\hat x_0(x_\tau,\tau)),]$$

where $$(\hat x_0)$$ is the teacher’s estimated clean image. Examples include matching a target layout or preserving a reference region.

The proposed student predicts:

$$[ \hat y=F_\theta(x_a,a,b),\qquad \hat y_c=\hat y+R_\psi(x_a,a,b,\tau)[\lambda g_\tau], ]$$

where $$(F_\theta)$$ approximates the teacher transition and $$(R_\psi)$$ is a compact response operator. Train with:

$$[ \mathcal L= |\hat y-y|_2^2+ \beta|(\hat y_c-\hat y)-(y_c-y)|_2^2. ]$$

The initial formulation targets a single, small intervention. A low-rank response operator is a candidate implementation.

Inference requirement.

The student must compute guidance using an inexpensive approximation of the intermediate state, without executing the skipped teacher steps. Training must accommodate errors in this approximation; its design remains an unresolved part of the method.

Evaluation

Primary metric: constraint satisfaction rate (CSR) on unseen constraints, at matched end-to-end latency.

$$\frac{100}{N}\sum_{i=1}^{N} \mathbf 1[x_i\text{ satisfies }c_i]. ]$$

For an initial object-position task, success requires the requested object to be present and its center to fall within a predefined normalized distance of the target. Missing objects count as failures. Use an independent evaluator and fix thresholds before testing.



Compare the proposed student with ordinary guided few-step distillation and relevant existing methods. Include a baseline allowed additional sampling steps within the same latency budget; report the slower teacher as a reference.

Test unseen constraint parameters and intervention times first, then a held-out constraint family. Use multiple random seeds and report confidence intervals. Count intermediate-state prediction, guidance gradients, correction, and decoding in latency.




Supporting checks: FID/KID for distributional image quality and generative precision–recall for fidelity and coverage. These prevent improved CSR from concealing degraded images or reduced diversity.

Intended Outcome

A student that satisfies more unseen constraints than existing fast baselines at comparable total inference cost, without materially degrading quality or coverage.