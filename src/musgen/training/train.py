"""Training loop: mixed precision, gradient accumulation, warmup + cosine schedule, evaluation and
checkpoints that survive Colab disconnects (written atomically, resumed automatically).

Run directory::

    last.pt     full state (model, optimizer, scaler, step, spec, tokenizer) for resuming
    best.pt     model only, best validation loss so far (for generation)
    log.csv     one row per evaluation
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import miditok
import numpy as np
import torch
import torch.nn.functional as F

from ..model.gpt import GPT, GPTConfig
from .conditions import ConditionSpec
from .data import IGNORE, BatchMaker, TokenInfo, build_spec, load_dataset

LOG_FIELDS = ["step", "tokens", "lr", "train_loss", "val_loss_cond", "val_loss_uncond", "minutes"]


def load_run_config(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pad_vocab(n: int, multiple: int = 64) -> int:
    return (n + multiple - 1) // multiple * multiple


def autocast_dtype(device: torch.device):
    """bf16 on Ampere or newer, fp16 (with loss scaling) on older GPUs such as the T4, none on CPU."""
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def lr_at(step: int, total_steps: int, t: dict) -> float:
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    progress = min(1.0, (step - t["warmup_steps"]) / max(1, total_steps - t["warmup_steps"]))
    min_lr = t["lr"] * t["min_lr_ratio"]
    return min_lr + 0.5 * (t["lr"] - min_lr) * (1 + math.cos(math.pi * progress))


def load_tokenizer(cache_dir) -> miditok.MusicTokenizer:
    cfg = json.loads((Path(cache_dir) / "config.json").read_text(encoding="utf-8"))
    return getattr(miditok, cfg["tokenizer"])(params=Path(cache_dir) / "tokenizer.json")


def _save(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _batches(x: np.ndarray, y: np.ndarray, size: int):
    return [(x[i:i + size], y[i:i + size]) for i in range(0, len(x), size)]


@torch.no_grad()
def evaluate(model, batches, device, amp_dtype) -> float:
    model.eval()
    total, count = 0.0, 0
    for x, y in batches:
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(x)
        total += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                 ignore_index=IGNORE, reduction="sum").item()
        count += int((y != IGNORE).sum())
    model.train()
    return total / max(count, 1)


def train(run_cfg: dict, cache_dir, run_dir, max_minutes: float | None = None, device=None, log=print) -> dict:
    """Train (or resume) the run described by ``run_cfg``. Returns a short status dict."""
    cache_dir, run_dir = Path(cache_dir), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t, m, c = run_cfg["train"], run_cfg["model"], run_cfg["conditions"]
    torch.manual_seed(t["seed"])
    ctx = m["context"]

    tokenizer = load_tokenizer(cache_dir)
    info = TokenInfo(tokenizer.vocab)
    tokenizer_json = (cache_dir / "tokenizer.json").read_text(encoding="utf-8")
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    ckpt = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
    if ckpt is not None:
        spec = ConditionSpec.from_dict(ckpt["spec"])
    else:
        log("Bestimme Komponisten-Klassen und Quantil-Grenzen für Dichte und Dynamik ...")
        spec = build_spec(cache_dir, info, ctx, n_bins=c["bins"], top_k=c["top_k_composers"], seed=t["seed"])
    (run_dir / "config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    (run_dir / "conditions.txt").write_text(spec.describe(), encoding="utf-8")

    gpt_cfg = GPTConfig(vocab_size=pad_vocab(spec.base_id + spec.n_tokens), **m)
    model = GPT(gpt_cfg).to(device)
    optimizer = torch.optim.AdamW(model.optimizer_groups(t["weight_decay"]), lr=t["lr"],
                                  betas=tuple(t["betas"]), fused=device.type == "cuda")
    amp_dtype = autocast_dtype(device)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    step, tokens_seen, best = 0, 0, float("inf")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, tokens_seen, best = ckpt["step"], ckpt["tokens"], ckpt["best_val"]
        log(f"Fortsetzen ab Schritt {step} (bester Val-Loss bisher {best:.4f})")
        del ckpt
    rng = np.random.default_rng([t["seed"], step])  # fresh, reproducible stream after every resume

    train_maker = BatchMaker(load_dataset(cache_dir, "train", info, spec, ctx), spec, ctx,
                             run_cfg.get("augment"), c["dropout"])
    val_maker = BatchMaker(load_dataset(cache_dir, "validation", info, spec, ctx), spec, ctx)
    val_cond = _batches(*val_maker.make(t["eval_windows"], np.random.default_rng(1234), train=False), t["micro_batch"])
    val_uncond = _batches(*val_maker.make(t["eval_windows"], np.random.default_rng(1234), train=False,
                                          conditioned=False), t["micro_batch"])
    unconditional_run = c["dropout"].get("all", 0.0) >= 1.0  # baseline: judge by the ANY prefix

    tokens_per_step = t["micro_batch"] * t["grad_accum"] * ctx
    total_steps = math.ceil(t["total_tokens"] / tokens_per_step)
    compiled = torch.compile(model) if t.get("compile") else model
    log(f"Gerät: {device} ({amp_dtype or 'float32'}) | Parameter: {model.num_params() / 1e6:.1f} Mio. | "
        f"Kontext: {ctx} | Schritte: {step}/{total_steps} ({tokens_per_step} Tokens/Schritt)")

    def payload(full: bool) -> dict:
        p = {"model": model.state_dict(), "step": step, "tokens": tokens_seen, "best_val": best,
             "run_cfg": run_cfg, "gpt_cfg": gpt_cfg.to_dict(), "spec": spec.to_dict(),
             "tokenizer_json": tokenizer_json}
        if full:
            p.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
        return p

    log_path = run_dir / "log.csv"
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(LOG_FIELDS)

    start = last_save = time.time()
    window_start, window_tokens, losses = time.time(), 0, []
    train_loss = float("nan")
    model.train()
    try:
        while step < total_steps:
            lr = lr_at(step, total_steps, t)
            for group in optimizer.param_groups:
                group["lr"] = lr
            for _ in range(t["grad_accum"]):
                x, y = train_maker.make(t["micro_batch"], rng)
                x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits, _ = compiled(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=IGNORE)
                scaler.scale(loss / t["grad_accum"]).backward()
                losses.append(loss.detach())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += tokens_per_step
            window_tokens += tokens_per_step

            if step % t["log_every"] == 0 or step == total_steps:
                train_loss = torch.stack(losses).mean().item()
                losses.clear()
                speed = window_tokens / (time.time() - window_start)
                eta = (total_steps - step) * tokens_per_step / speed / 60
                log(f"Schritt {step:>6}/{total_steps} | Loss {train_loss:.4f} | LR {lr:.2e} | "
                    f"{speed / 1000:.0f}k Tokens/s | noch ~{eta:.0f} min")
                window_start, window_tokens = time.time(), 0

            if step % t["eval_every"] == 0 or step == total_steps:
                vc = evaluate(model, val_cond, device, amp_dtype)
                vu = evaluate(model, val_uncond, device, amp_dtype)
                current = vu if unconditional_run else vc
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([step, tokens_seen, f"{lr:.3e}", f"{train_loss:.4f}",
                                            f"{vc:.4f}", f"{vu:.4f}", f"{(time.time() - start) / 60:.1f}"])
                marker = ""
                if current < best:
                    best = current
                    _save(best_path, payload(full=False))
                    marker = "  <- neues Bestes"
                log(f"  Val-Loss mit Conditions {vc:.4f} | ohne (ANY) {vu:.4f}{marker}")
            if step == total_steps or time.time() - last_save > t["save_every_min"] * 60:
                _save(last_path, payload(full=True))
                last_save = time.time()

            if max_minutes is not None and time.time() - start > max_minutes * 60:
                _save(last_path, payload(full=True))
                log(f"Zeitlimit ({max_minutes} min) erreicht, Checkpoint gespeichert. Erneut starten setzt fort.")
                break
    except KeyboardInterrupt:
        _save(last_path, payload(full=True))
        log(f"Unterbrochen bei Schritt {step}, Checkpoint gespeichert. Erneut starten setzt fort.")
    return {"step": step, "total_steps": total_steps, "best_val": best, "done": step >= total_steps}
