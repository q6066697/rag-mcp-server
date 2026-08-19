# Self-hosting an LLM with vLLM

vLLM is an inference server for running open-weight models behind an OpenAI-compatible API. On a Tesla T4 the GPU lacks bfloat16 support, so the server must be started with --dtype half to load the model in float16; omitting it fails at load time.

Tool calling needs two flags. Pass --enable-auto-tool-choice together with a matching --tool-call-parser for the model family, or the server returns HTTP error 400 on any request that includes tools. A quantised checkpoint such as an AWQ build of Qwen2.5-7B-Instruct fits the T4's memory and leaves room for the KV cache. These flags are easy to miss because the error message does not name the missing option directly.
