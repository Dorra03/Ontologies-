"""Local, schema-constrained generation from safetensors checkpoints."""

import hashlib
import json
from functools import cached_property


def checkpoint_identity(path):
    if not path.is_dir():
        raise ValueError(f"Checkpoint is not a directory: {path}")
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not (path / "config.json").is_file():
        raise ValueError("Expected a local saved checkpoint with config.json and safetensors weights")
    files = {}
    for file in sorted([
        *weights,
        *(item for item in path.iterdir() if item.is_file() and item.suffix in (".json", ".txt", ".model", ".jinja")),
    ]):
        with file.open("rb") as stream:
            files[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"checkpoint": path.name, "sha256": digest, "files": files}


def _dependencies():
    try:
        import torch
        import transformers
    except ImportError as error:
        raise ValueError("Install research/requirements-models.txt to run local transformers") from error
    return torch, transformers


class TextModel:
    def __init__(self, checkpoint, device="cpu", max_new_tokens=512):
        self.checkpoint = checkpoint
        self.device = device
        self.max_new_tokens = max_new_tokens

    @cached_property
    def metadata(self):
        torch, transformers = _dependencies()
        return {
            **checkpoint_identity(self.checkpoint), "device": self.device,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "decoding": "schema_constrained_greedy",
            "max_new_tokens": self.max_new_tokens,
        }

    @cached_property
    def _loaded(self):
        torch, transformers = _dependencies()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.checkpoint, local_files_only=True, trust_remote_code=False,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.checkpoint, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype="auto",
        ).eval().to(self.device)
        return torch, tokenizer, model

    def _inputs(self, tokenizer, model, system, payload, output_tokens):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, return_tensors="pt", return_dict=True, add_generation_prompt=True,
        ).to(self.device)
        limit = getattr(model.config, "max_position_embeddings", None)
        if limit is not None and inputs["input_ids"].shape[1] + output_tokens > limit:
            raise ValueError("Prompt exceeds the model context window. Shorten the prompt.")
        return inputs

    @cached_property
    def _constraint_tokenizer(self):
        try:
            from lmformatenforcer import TokenEnforcerTokenizerData
        except ImportError as error:
            raise ValueError("Install lm-format-enforcer from requirements-models.txt") from error
        _, tokenizer, _ = self._loaded
        special = set(tokenizer.all_special_ids)
        identifiers = [token for token in range(len(tokenizer)) if token not in special]
        zero = tokenizer.encode("0", add_special_tokens=False)[-1]
        # Decode behind a prefix as well as alone to retain leading-space behavior.
        alone = tokenizer.batch_decode([[token] for token in identifiers])
        prefixed = tokenizer.batch_decode([[zero, token] for token in identifiers])
        regular = [
            (token, following[1:], len(following[1:]) > len(original))
            for token, original, following in zip(identifiers, alone, prefixed)
        ]
        return TokenEnforcerTokenizerData(
            regular, lambda tokens: tokenizer.decode(tokens).rstrip("\ufffd"),
            tokenizer.eos_token_id, False, len(tokenizer),
        )

    def generate(self, system, payload, schema=None):
        torch, tokenizer, model = self._loaded
        inputs = self._inputs(tokenizer, model, system, payload, self.max_new_tokens)
        generation = {}
        if schema is not None:
            token_data = self._constraint_tokenizer
            from lmformatenforcer import JsonSchemaParser, TokenEnforcer

            permitted = TokenEnforcer(token_data, JsonSchemaParser(schema))

            def prefix_allowed_tokens(_batch_id, prompt_and_output):
                return permitted.get_allowed_tokens(prompt_and_output.tolist()).allowed_tokens

            generation["prefix_allowed_tokens_fn"] = prefix_allowed_tokens
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens, **generation,
            )
        return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
