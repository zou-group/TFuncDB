# API keys template. Copy it OUTSIDE the repo, fill it in, and keep it private:
#
#     cp secrets.example.sh ~/.immune_screen_keys.sh
#     chmod 600 ~/.immune_screen_keys.sh
#     $EDITOR ~/.immune_screen_keys.sh
#
# `source agent/curator/env.sh` (and agent/retrieval/scripts/setup_env.sh) load this file
# automatically; point CURATOR_KEYS_FILE elsewhere to use a different path.
#
# NEVER commit a file containing real keys. This template holds placeholders only.

# Anthropic (Claude). Used by the benchmark's judge (claude-sonnet-5-5), by the LLM stages of
# the discovery and retrieval agents, and by the curator with `--backend anthropic`.
# https://console.anthropic.com/settings/keys
export ANTHROPIC_API_KEY="REPLACE_ME"

# OpenAI. Used by the curator's default backend (gpt-5.5), which is also the backend of the
# configuration benchmarked in the paper (`benchmark/run_benchmark.sh`, PRESET=paper), and by the
# GPT baseline arm. https://platform.openai.com/api-keys
export OPENAI_API_KEY="REPLACE_ME"

# Contact address the retrieval and discovery agents send to NCBI, Unpaywall and OpenAlex
# (not a secret, but please use your own).
# export RETRIEVAL_AGENT_EMAIL="you@example.edu"
# export DISCOVERY_AGENT_EMAIL="you@example.edu"
