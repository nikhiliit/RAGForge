# Security policy

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability or exposed
credential. Use GitHub's private vulnerability reporting feature for this
repository. If it is unavailable, contact the repository owner privately.

Include the affected module, reproduction steps, expected impact, and any
suggested mitigation. Do not include live credentials or sensitive documents.

## Secrets and private data

This repository must contain only public configuration templates. Keep API
keys in `config/env/keys.env`, shell environment variables, or a secret
manager. Keep machine-specific overrides in `config/env/*.local.env`. These
paths are ignored by Git.

Downloaded datasets, parsed artifacts, vector databases, result JSONL files,
SQLite indexes, model logs, and process IDs are also ignored. Review dataset
licenses and access conditions before sharing derived data or experiment
artifacts.

If a secret is committed, revoke or rotate it immediately. Removing it from a
later commit is not sufficient because it remains in Git history.

## Security boundaries

The SQL and Cypher guards in this project are defense in depth, not permission
systems. Use least-privilege database accounts, isolate experimental services,
and do not expose local vLLM, Chroma, PostgreSQL, or Neo4j ports to untrusted
networks without authentication and transport security.
