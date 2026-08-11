# Environment configuration

Files ending in `.example.env` are public, credential-free defaults for each
dataset workflow. They may be committed.

Create a private override before running a workflow:

```bash
cp config/env/hotpotqa.example.env config/env/hotpotqa.local.env
```

The scripts prefer the corresponding `.local.env` file and fall back to the
public example when no override exists. You can select another file with
`DATASET_ENV_FILE=/path/to/config.env`.

Do not put credentials in dataset configuration. Use environment variables, a
secret manager, or copy `keys.example.env` to `keys.env` and populate it
locally. Both `keys.env` and `*.local.env` are ignored by Git.
