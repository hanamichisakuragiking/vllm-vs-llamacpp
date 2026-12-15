# vLLM vs SGLang vs llama.cpp, animated

An interactive page that races three LLM inference engines on the same GPU and explains why vLLM and SGLang are faster than llama.cpp when many people use it at once.

Live page: https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/

It is one static file, `index.html`, with no build step. Open it in a browser to run it locally.

The race uses output speeds measured on one H100 in [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) (Qwen4-35B-A3B, vLLM and SGLang with FP8, llama.cpp with Q8_0 and 64 slots). All references are listed at the end of the page.
