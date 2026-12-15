# vLLM vs llama.cpp, animated

An interactive page that shows why vLLM is faster than llama.cpp when many people use the same GPU, and why the two tie for a single user.

Live page: https://hanamichisakuragiking.github.io/vllm-vs-llamacpp/

It is one static file, `index.html`, with no build step. Open it in a browser to run it locally.

The race uses a best-case estimate from memory bandwidth (Llama 3.1 8B at 16-bit on one H200), not a benchmark. The measured figures and their sources are cited on the page.
