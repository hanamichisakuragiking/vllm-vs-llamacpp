# How LLMs work, animated

Four interactive lessons. Live site: https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/

1. [Transformer](https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/transformer.html): tokens, embeddings, attention, encoder and decoder, picking the next word.
2. [Training](https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/training.html): pretraining, fine-tuning, LoRA, post-training.
3. [Engine race](https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/): vLLM, SGLang and llama.cpp on the same GPU.
4. [KV cache](https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/kv-cache.html): the same text written with and without the cache, plus a GPU memory calculator.

Lessons 1, 2 and 4 run a real GPT-style model (153,792 parameters) in the browser. `nn.js` is the whole model in plain JavaScript. `model*.js` hold the weights after each training stage. The training code is in `train/` (JAX, about 15 minutes on two CPU cores):

```
pip install jax optax
cd train && python pre.py && python post.py && python export.py
```

There is no build step. The topics follow Sebastian Raschka's books; the text, model and animations are original. `gpt2-tokenizer.js` is a bundle of [gpt-tokenizer](https://github.com/niieani/gpt-tokenizer) (MIT license, included in `gpt2-tokenizer.LICENSE`).
