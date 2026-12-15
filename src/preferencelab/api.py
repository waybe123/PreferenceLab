import json
import random
import time
from pathlib import Path

import torch as t
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

device = "cuda" if t.cuda.is_available() else "cpu"


def generate(path="pairs.json", n=160):
    rows = [
        dict(prompt=f"Is {i} positive?", chosen="yes", rejected="no")
        for i in range(1, n + 1)
    ]
    Path(path).write_text(json.dumps(rows))
    return path


def prepare(path="pairs.json", limit=96, template="User: {}\nAssistant:"):
    rows = Path(path).read_text(encoding="utf8")
    seen = set()
    out = []
    for r in (
        json.loads(rows)
        if rows.lstrip().startswith("[")
        else map(json.loads, rows.splitlines())
    ):
        p, a, b = [r[k].strip() for k in ("prompt", "chosen", "rejected")]
        if not all((p, a, b)) or a == b or (p, b, a) in seen:
            raise ValueError("invalid or conflicting pair")
        if (p, a, b) in seen:
            raise ValueError("duplicate")
        seen.add((p, a, b))
        q = template.format(p)
        if (
            len(q.encode()) + max(len(a.encode()), len(b.encode())) + 1
            <= min(limit, 96)
            and q
        ):
            out.append((q, a, b))
    groups = sorted(set(x[0] for x in out))
    random.Random(42).shuffle(groups)
    if len(groups) < 3:
        raise ValueError("need three valid prompts")
    return [
        [x for x in out if x[0] in g]
        for g in (
            groups[2::10] + [p for i, p in enumerate(groups) if i % 10 > 2],
            groups[1::10],
            groups[::10],
        )
    ]


def validate(path="pairs.json"):
    parts = prepare(path)
    return dict(
        splits=list(map(len, parts)),
        means=[
            dict(
                chars=sum(len(x[i]) for x in sum(parts, [])) / sum(map(len, parts)),
                bytes=sum(len(x[i].encode()) for x in sum(parts, []))
                / sum(map(len, parts)),
            )
            for i in range(3)
        ],
    )


def base():
    t.manual_seed(7)
    return (
        GPT2LMHeadModel(
            GPT2Config(
                vocab_size=258,
                n_layer=2,
                n_head=4,
                n_embd=64,
                n_positions=96,
                bos_token_id=256,
                eos_token_id=256,
                pad_token_id=257,
                resid_pdrop=0.0,
                embd_pdrop=0.0,
                attn_pdrop=0.0,
            )
        )
        .to(device)
        .eval()
    )


def scores(model, rows):
    seq = [
        (list((p + a).encode()) + [256], len(p.encode()))
        for p, *answers in rows
        for a in answers
    ]
    ids = t.nn.utils.rnn.pad_sequence(
        [t.tensor(x) for x, _ in seq], batch_first=True, padding_value=257
    ).to(device)
    mask = (ids[:, 1:] != 257) & (
        t.arange(1, ids.size(1), device=device)
        >= t.tensor([k for _, k in seq], device=device)[:, None]
    )
    logits = model(ids, attention_mask=ids.ne(257)).logits[:, :-1].float()
    lp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (lp * mask).sum(1).view(-1, 2), mask.sum(1).view(-1, 2)


def margin(x):
    return x[:, 0] - x[:, 1]


def dpo(policy: t.Tensor, ref: t.Tensor, beta: float = 0.1):
    return -t.nn.functional.logsigmoid(beta * margin(policy - ref)).mean()


def train_dpo(
    path="pairs.json",
    output="adapter",
    beta=0.1,
    epochs=3,
    batch=16,
    accumulate=1,
    resume=False,
    reference_free=False,
    sft=False,
):
    rows = prepare(path)[0]
    ref = base().requires_grad_(False)
    with t.no_grad():
        cache = t.cat(
            [scores(ref, rows[i : i + batch])[0] for i in range(0, len(rows), batch)]
        )
    m = (
        PeftModel.from_pretrained(base(), output, is_trainable=True)
        if resume
        else get_peft_model(
            base(),
            LoraConfig(
                r=8, lora_alpha=16, target_modules=["c_attn", "c_proj", "lm_head"]
            ),
        )
    )
    opt = t.optim.AdamW(m.parameters(), lr=0.003)
    state = Path(output) / "optimizer.pt"
    if resume:
        opt.load_state_dict(t.load(state, weights_only=True, map_location=device))
    m.train()
    for _ in range(epochs):
        for i in range(0, len(rows), batch):
            with t.autocast(
                "cuda",
                dtype=t.bfloat16,
                enabled=device == "cuda" and t.cuda.is_bf16_supported(),
            ):
                z, k = scores(m, rows[i : i + batch])
                r = cache[i : i + batch]
                loss = (
                    -(z[:, 0] / k[:, 0]).mean()
                    if sft
                    else dpo(z, r * 0 if reference_free else r, beta)
                )
            (loss / accumulate).backward()
            if (i // batch + 1) % accumulate == 0 or i + batch >= len(rows):
                t.nn.utils.clip_grad_norm_(m.parameters(), 1)
                opt.step()
                opt.zero_grad()
    m.save_pretrained(output)
    t.save(opt.state_dict(), state)
    return output


def train_sft(path="pairs.json", output="adapter-sft", **kwargs):
    return train_dpo(path, output, sft=True, **kwargs)


@t.no_grad()
def evaluate(path="pairs.json", adapter=None, beta=0.1):
    rows = prepare(path)[2]
    m = base()
    r, k = scores(m, rows)
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).eval()
    start = time.perf_counter()
    z, _ = scores(m, rows)
    a, b = z.mean(0).tolist()
    elapsed = time.perf_counter() - start
    return dict(
        pair_seconds=elapsed / len(rows),
        accuracy=margin(z).gt(0).float().mean().item(),
        chosen=a,
        rejected=b,
        margin=a - b,
        reward=(beta * margin(z - r)).mean().item(),
        loss=dpo(z, r, beta).item(),
        chosen_nll=(-z[:, 0].sum() / k[:, 0].sum()).item(),
        longer_win=((margin(z) * margin(k) > 0).float().mean().item()),
        normalized_accuracy=margin(z / k).gt(0).float().mean().item(),
    )


def compare(path="pairs.json"):
    return {
        a: evaluate(path, a) for a in ["adapter-sft", "adapter-small", "adapter-large"]
    }


def benchmark():
    path = generate()
    out = dict(data=validate(), base=evaluate())
    ref = base()
    with t.no_grad():
        rows = prepare()[2]
        cache = scores(ref, rows)[0]
        for key in ("fresh", "cached"):
            cache.sum().item()
            start = time.perf_counter()
            for _ in range(20):
                (cache if key == "cached" else scores(ref, rows)[0]).sum().item()
            out[key + "_seconds"] = time.perf_counter() - start
    for name, b in [("sft", 0), ("small", 0.1), ("large", 0.5)]:
        start = time.perf_counter()
        adapter = train_dpo(path, "adapter-" + name, b, sft=b == 0)
        elapsed = time.perf_counter() - start
        out[name] = dict(training_seconds=elapsed, **evaluate(path, adapter, b or 0.1))
    return out
