"""Small hash-guarded instrumentation of external GAD; no vendored training script."""

from __future__ import annotations

import ast
import hashlib
from typing import Any

SCRIPT_SHA = "e732f234d1602279c1f436d96fa0e3778611aef539833ff81b5534bf968b20d0"


def replace_once(text: str, before: str, after: str, count: int = 1) -> str:
    if text.count(before) != count:
        raise ValueError("pinned upstream instrumentation anchor mismatch")
    return text.replace(before, after)


def instrument(source: str) -> str:
    if hashlib.sha256(source.encode()).hexdigest() != SCRIPT_SHA:
        raise ValueError("unexpected GAD source digest")
    # Accelerate0.32 expects None, rather than the CLI string "none", to disable
    # tracking. Preserve explicitly selected tracker names and source checks.
    source = replace_once(
        source,
        "        log_with=args.report_to,",
        '        log_with=None if args.report_to == "none" else args.report_to,',
    )
    source = replace_once(
        source, "betas=(0., 0.95),", "betas=(args.adam_beta1, args.adam_beta2),", 2
    )
    # Fixed preselected smoke order allows exact batch-position recovery.
    source = replace_once(source, "        shuffle=True,", "        shuffle=False,")
    source = replace_once(
        source,
        "        text_encoder = T5EncoderModel.from_pretrained(",
        "        text_encoder = _grmd.load_encoder(T5EncoderModel,",
    )
    # Upstream's save/load hooks omit the fake model and do not restore model weights.
    # Our bounded atomic checkpoint owns both models/optimizers/scaler/RNG and resume.
    source = replace_once(
        source,
        "        accelerator.register_save_state_pre_hook(save_model_hook)",
        "        pass # GRMD owns validated atomic recovery",
    )
    source = replace_once(
        source,
        "        accelerator.register_load_state_pre_hook(load_model_hook)",
        "        pass # GRMD owns validated atomic recovery",
    )
    source = replace_once(
        source,
        "    for epoch in range(first_epoch, args.num_train_epochs):",
        "    _runtime = _grmd.start(locals())\n    global_step = _runtime.next_step\n    for epoch in range(first_epoch, args.num_train_epochs):",
    )
    source = replace_once(
        source,
        "        for step, batch in enumerate(train_dataloader):",
        "        for step, batch in _runtime.batches(train_dataloader):",
    )
    source = replace_once(
        source,
        "                global_step += 1",
        "                global_step += 1\n                _runtime.completed(global_step, locals())",
    )
    source = replace_once(
        source,
        "                    if global_step % 50 == 0:",
        "                    if False: # disable extra preview RNG/work during timing",
    )
    start = source.index("                    # NSP:")
    stop = source.index(
        "                    loss = loss_instruct + args.lambda_nsp * loss_nsp", start
    )
    block = source[start:stop]
    source = (
        source[:start]
        + "                    if args.lambda_nsp:\n"
        + "".join(
            "    " + line if line.strip() else line
            for line in block.splitlines(keepends=True)
        )
        + "                    else:\n                        loss_nsp = torch.zeros_like(loss_instruct)\n\n"
        + source[stop:]
    )
    ast.parse(source)
    return source


def schedule(
    total: int = 900, student_steps: int = 4, teacher_steps: int = 20
) -> dict[str, Any]:
    if total < teacher_steps or total % teacher_steps or teacher_steps % student_steps:
        raise ValueError("integer nested teacher/student schedules required")
    student = [total - 1 - i * (total // student_steps) for i in range(student_steps)]
    teacher = [total - 1 - i * (total // teacher_steps) for i in range(teacher_steps)]
    boundaries = student + [-1]  # virtual clean endpoint; no model evaluation at -1
    return dict(
        total_steps=total,
        student=student,
        teacher=teacher,
        intervals=[
            dict(start=a, end=b, hidden=[t for t in teacher if b < t < a])
            for a, b in zip(boundaries, boundaries[1:])
        ],
    )
