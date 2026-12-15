# vLLM vs llama.cpp, animated

An interactive page that shows why vLLM is faster than llama.cpp when many people use the same GPU, and why the two tie for a single user.

Live page: https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/

It is one static file, `index.html`, with no build step. Open it in a browser to run it locally.

The race uses output speeds measured on one H100 in [arXiv 2612.17856](https://arxiv.org/abs/2612.17856) (Qwen4-35B-A3B, vLLM FP8 and llama.cpp Q8_0 with 64 slots). All references are listed at the end of the page.
