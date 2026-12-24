"""
07_chat.py — CLI REPL for local inference with Astrasphosio.

Usage:
    python scripts/07_chat.py [--temperature 0.7] [--top_k 40]
                              [--top_p 0.9] [--max_new_tokens 100]
                              [--device cpu] [--no-stream] [--model_size 100m]
                              [--block_size 512] [--can_it_think]
                              [--max_thinking_tokens 128]
                              [--max_output_tokens 256]

Commands:
    /help              Show commands
    /temp <float>      Set temperature
    /topk <int>        Set top-k
    /topp <float>      Set top-p
    /max <int>         Set max new tokens (output limit)
    /think <on|off>    Toggle thinking mode at runtime (hybrid AI)
    /maxt <int>        Set max thinking tokens
    /json              Toggle JSON mode
    /reset             Reset all settings to defaults
    /clear             Clear screen
    /settings          Show current settings
    /quit              Exit
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from config import ModelConfig, TrainConfig, parse_model_size
from model.gpt import GPT, _get_device, THINK_START, THINK_END


def load_tokenizer():
    import sentencepiece as spm
    model_path = BASE / "tokenizer" / "spm.model"
    if not model_path.exists():
        print("Tokenizer not found. Run 02_train_tokenizer.py first.", file=sys.stderr)
        sys.exit(1)
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_path))
    return sp


def load_checkpoint(model_config, train_config, device):
    sft_path = BASE / train_config.sft_checkpoint
    pt_path = BASE / train_config.pretrain_checkpoint
    ckpt_path = sft_path if sft_path.exists() else (pt_path if pt_path.exists() else None)
    if ckpt_path is None:
        print("No checkpoint found. Run 04_pretrain.py first.", file=sys.stderr)
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(model_config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt_path.name


def format_prompt(sp, text, json_mode=False, think_mode=False):
    if json_mode:
        text += "\n\nPlease answer in valid JSON format."
    if think_mode:
        # Ask the model to enter its thinking phase before answering.
        text += "\n\nThink through this step by step, then give your answer."
    ids = sp.encode(f"<|user|>{text}<|end|>\n<|assistant|>", out_type=int)
    return torch.tensor([ids], dtype=torch.long)


def decode_response(sp, token_ids, think_mode=False):
    end_id = sp.piece_to_id("<|end|>")
    eos_id = sp.piece_to_id("<eos>")
    think_start_id = sp.piece_to_id(THINK_START)
    think_end_id = sp.piece_to_id(THINK_END)

    truncated = []
    thinking_part = []
    answer_part = []
    in_thinking = False
    in_answer = False

    for tid in token_ids:
        if tid in (end_id, eos_id):
            break
        if tid == think_start_id:
            in_thinking = True
            in_answer = False
            continue
        if tid == think_end_id:
            in_thinking = False
            in_answer = True
            continue
        if in_thinking:
            thinking_part.append(tid)
        else:
            in_answer = True
            answer_part.append(tid)

    pieces = []
    if think_mode and thinking_part:
        pieces.append("[thinking] " + sp.decode(thinking_part).strip() + " [/thinking]")
    if answer_part:
        pieces.append(sp.decode(answer_part).strip())
    return "\n".join(pieces).strip()


def show_help():
    print("""  /temp <n>     Set temperature (0.0-2.0, default 0.7)
  /topk <n>     Set top-k (0=off, default 40)
  /topp <n>     Set top-p (0.0-1.0, default 0.9)
  /max <n>      Set max new tokens / output limit (default 100)
  /think <on|off>  Toggle thinking mode at runtime (hybrid AI)
  /maxt <n>     Set max thinking tokens (default 128)
  /json         Toggle JSON output mode
  /reset        Reset all settings to defaults
  /settings     Show current settings
  /clear        Clear screen
  /help         Show this
  /quit         Exit""")


def show_settings(temp, top_k, top_p, max_tokens, json_mode, think_mode,
                  max_thinking_tokens, model_size, block_size):
    print(f"  temp={temp}  top_k={top_k}  top_p={top_p}  max={max_tokens}")
    print(f"  think={'on' if think_mode else 'off'}  max_think={max_thinking_tokens}")
    print(f"  json={'on' if json_mode else 'off'}  model_size={model_size}  block_size={block_size}")


def main():
    parser = argparse.ArgumentParser(description="Chat with Astrasphosio")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-stream", action="store_true", help="Disable token streaming")
    # --- Model size / architecture ---
    parser.add_argument("--model_size", type=str, default=None,
                        help="Model size preset, e.g. '100m', '1b', '2b'.")
    parser.add_argument("--block_size", type=int, default=None,
                        help="Context window size in tokens (e.g. 512, 1024, 2048, 4096).")
    # --- Thinking / generation limits ---
    parser.add_argument("--can_it_think", action="store_true",
                        help="Enable thinking/reasoning mode by default.")
    parser.add_argument("--max_thinking_tokens", type=int, default=128,
                        help="Max tokens for the thinking phase.")
    parser.add_argument("--max_output_tokens", type=int, default=256,
                        help="Max tokens the model can generate per response.")
    args = parser.parse_args()

    # Build model config from CLI args (supports m/b suffix via model_size).
    model_config = ModelConfig(
        model_size=args.model_size,
        block_size=args.block_size if args.block_size is not None else 256,
        can_it_think=args.can_it_think,
        max_thinking_tokens=args.max_thinking_tokens,
        max_output_tokens=args.max_output_tokens,
    )
    train_config = TrainConfig()

    device_str = args.device if args.device != "auto" else _get_device()
    device = torch.device(device_str)

    sp = load_tokenizer()

    # Ensure the model's vocab_size matches the tokenizer so encoded prompt IDs
    # are always in range (important when --model_size overrides vocab_size).
    model_config.vocab_size = sp.vocab_size()

    model, ckpt_name = load_checkpoint(model_config, train_config, device)

    # Resolve thinking token IDs from the tokenizer (so the model can use them).
    think_start_id = sp.piece_to_id(THINK_START)
    think_end_id = sp.piece_to_id(THINK_END)
    model.think_start_token = think_start_id
    model.think_end_token = think_end_id

    stop_token_id = sp.piece_to_id("<|end|>")

    defaults = (args.temperature, args.top_k, args.top_p, args.max_new_tokens,
                args.json, args.can_it_think, args.max_thinking_tokens,
                args.max_output_tokens, args.model_size, args.block_size)
    (temp, top_k, top_p, max_tokens, json_mode, think_mode,
     max_thinking_tokens, max_output_tokens, model_size, block_size) = defaults

    # Clamp max_tokens to the configured output limit.
    max_output_tokens = model_config.max_output_tokens
    max_tokens = min(max_tokens, max_output_tokens)

    cols = shutil.get_terminal_size().columns
    print("=" * cols)
    print(f"  Astrasphosio — {ckpt_name.replace('.pt','')}  |  {device}")
    print(f"  model_size={model_size or 'default'}  block_size={block_size}")
    print(f"  think={'on' if think_mode else 'off'}  max_output={max_output_tokens}  max_think={max_thinking_tokens}")
    print(f"  /help for commands  |  /quit to exit")
    print("=" * cols)

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()

        if cmd in ("quit", "exit", "/quit", "/exit"):
            break
        if cmd == "/help":
            show_help()
            continue
        if cmd == "/clear":
            print("\n" * 2)
            continue
        if cmd == "/settings":
            show_settings(temp, top_k, top_p, max_tokens, json_mode, think_mode,
                          max_thinking_tokens, model_size, block_size)
            continue
        if cmd == "/json":
            json_mode = not json_mode
            print(f"  JSON mode: {'on' if json_mode else 'off'}")
            continue
        if cmd == "/think":
            val = parts[1].lower() if len(parts) > 1 else "toggle"
            if val in ("on", "1", "true", "yes"):
                think_mode = True
                print("  Thinking mode: ON (model will use <thinking>...</thinking>)")
            elif val in ("off", "0", "false", "no"):
                think_mode = False
                print("  Thinking mode: OFF (direct answers)")
            elif val == "toggle":
                think_mode = not think_mode
                print(f"  Thinking mode: {'ON' if think_mode else 'OFF'}")
            else:
                print("  Usage: /think <on|off>")
            continue
        if cmd == "/maxt":
            try:
                val = int(parts[1]) if len(parts) > 1 else 0
            except (IndexError, ValueError):
                print("  Usage: /maxt <value>")
                continue
            max_thinking_tokens = max(0, val)
            print(f"  max_thinking_tokens: {max_thinking_tokens}")
            continue
        if cmd == "/reset":
            temp, top_k, top_p, max_tokens, json_mode, think_mode, max_thinking_tokens = (
                args.temperature, args.top_k, args.top_p, args.max_new_tokens,
                args.json, args.can_it_think, args.max_thinking_tokens)
            max_output_tokens = model_config.max_output_tokens
            max_tokens = min(max_tokens, max_output_tokens)
            print("  Settings reset to defaults")
            continue
        if cmd in ("/temp", "/topk", "/topp", "/max"):
            try:
                val = float(parts[1]) if len(parts) > 1 else 0
            except (IndexError, ValueError):
                print(f"  Usage: {cmd} <value>")
                continue
            if cmd == "/temp":
                temp = max(0.0, min(2.0, val))
            elif cmd == "/topk":
                top_k = max(0, int(val))
            elif cmd == "/topp":
                top_p = max(0.0, min(1.0, val))
            elif cmd == "/max":
                max_tokens = max(1, min(int(val), max_output_tokens))
            print(f"  {cmd[1:]}: {val}")
            continue

        if cmd.startswith("/"):
            print(f"  Unknown command: {cmd}. Type /help")
            continue

        print()
        prompt_tensor = format_prompt(sp, user_input, json_mode, think_mode).to(device)

        with torch.no_grad():
            if think_mode:
                # Hybrid AI: thinking phase then answer phase.
                output = model.generate_with_thinking(
                    prompt_tensor,
                    tokenizer=sp,
                    max_thinking_tokens=max_thinking_tokens,
                    max_output_tokens=max_output_tokens,
                    temperature=temp,
                    top_k=top_k if top_k > 0 else None,
                    top_p=top_p,
                    stop_token_id=stop_token_id,
                    think_start_token=think_start_id,
                    think_end_token=think_end_id,
                )
            else:
                output = model.generate(
                    prompt_tensor,
                    max_new_tokens=max_output_tokens,
                    temperature=temp,
                    top_k=top_k if top_k > 0 else None,
                    top_p=top_p,
                    stop_token_id=stop_token_id,
                )

        generated_ids = output[0, prompt_tensor.size(1):].tolist()
        response = decode_response(sp, generated_ids, think_mode=think_mode)
        print(f"  assistant: {response}\n")


if __name__ == "__main__":
    main()
