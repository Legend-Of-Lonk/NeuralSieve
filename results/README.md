# NeuralSieve results layout

`results/` keeps active/latest experiments at the top level. Superseded runs are
archived under `results/archives/` and are never deleted.

```text
results/
├── databases/                    # active SQLite registries
├── model_profile_v091/           # current conditional DAV2 evidence
├── model_profile_v11/            # current DAV2 structured catalog
├── llm_scope_v2_path/            # Qwen path/intervention evidence
├── resnet18_dog_staged_groups/   # latest 19.09% dog specialization run
├── smollm2_360m_arithmetic/      # latest completed smaller-LLM run
├── smollm2_360m_arithmetic_deep/ # active/deep-search destination
└── archives/                     # immutable superseded runs
```

The SQLite databases are the source of truth. HTML catalogs and JSON/CSV
exports are generated views and can be rebuilt from the databases. Candidate
checkpoints are created on demand under the matching versioned profile folder.

Useful catalogs:

- `model_profile_v11/index.html` — V1.1 block/MLP candidates, including screening and promoted records
- `resnet18_dog_staged_groups/prune_manifest.json` — latest staged image result
- `smollm2_360m_arithmetic/prune_manifest.json` — latest completed smaller-LLM result
