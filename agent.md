# PaperTrail agent rules

## Readability and design

- Read this file before changing the project.
- Write code that a careful human engineer could have written and maintained.
- Prefer plain, direct Python over clever patterns, excessive indirection, or framework-like abstractions.
- Keep functions small enough to understand locally and give variables precise names.
- Use classes only when they represent real state, a stable boundary, or a useful lifecycle. Do not add classes, interfaces, wrappers, factories, registries, or helpers without a concrete need.
- Apply SOLID principles when they make the code easier to change or test. Do not force SOLID patterns into simple code.
- Keep comments rare. Explain a non-obvious reason or constraint; do not narrate obvious code.
- Avoid duplicated logic, dead code, speculative features, and unnecessary configuration.
- Keep modules focused and public interfaces small.
- Make the project look human-written: use natural names, practical structure, consistent style, and documentation that explains real decisions. Do not include AI-generated wording, model self-references, assistant language, prompt traces, artificial filler, or anything suggesting that the project was produced by an AI system.

## Scope

- Follow the PaperTrail build specification and its six-phase plan.
- Keep the API stateless and the retrieval stages independently testable.
- Do not build the out-of-scope features listed in the specification.
- Use local inference only. The default generator is Ollama with `qwen3.5:4b`.
- Do not add Anthropic, Bedrock, OpenAI, Ollama Cloud, or any paid inference service.
- The public arXiv metadata feed is allowed. Model inference and retrieval stay local.
- Never invent evaluation, latency, throughput, or quality numbers.

## Python and services

- Target Python 3.11 or newer.
- Use type hints and Pydantic v2 models where they improve the contract.
- Keep async code genuinely non-blocking. Move CPU-heavy embedding and reranking work off the event loop.
- Load models and clients once per process, not once per request.
- Keep secrets in environment variables and never commit them.
- Make failures visible through useful errors, logs, statuses, and metrics.

## Tests and experiments

- Add focused unit tests for parsing, chunking, fusion, citations, and other deterministic behavior.
- Add smoke tests for service boundaries and milestone acceptance checks.
- Keep exploratory scripts and temporary outputs in clearly named experiment locations.
- Do not make tests depend on paid services or an external model provider.
- Do not weaken tests or evaluation data to make a result look better.

## Git workflow

- Do not commit unless the user explicitly asks after a phase is complete.
- After phase approval, split the phase into as many coherent commits as the work needs. Do not pad the history with trivial commits.
- Each commit must contain only related work from the approved phase and must leave the repository understandable.
- Commit messages must be one lowercase line, natural, descriptive, and long enough to explain the change. Vary the wording; do not use a repetitive template such as starting every message with `added`.
- Do not use `feat:`, `fix:`, `test:`, `chore:`, or similar prefixes.
- Do not add co-author trailers.
- Never push without explicit user approval.
