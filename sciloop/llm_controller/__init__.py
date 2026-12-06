"""SciLoop LLM acquisition controller (design: design/llm_controller_*.md).

The controller replaces only the acquisition decision of the existing
ExperimentRunner. Pool inference, oracle reveal, training, validation,
checkpointing and backup are the existing implementations.

Modules
    metadata    whitelisted pre-DFT metadata (hash-pinned file)
    candidates  per-round candidate frame (pool mu/sigma + metadata)
    dsl         hypothesis filter DSL (CNF over whitelisted fields), ranking keys
    schema      action JSON schema and a strict structural validator
    validate_plan  semantic validation and feasibility report
    allocate    deterministic budget allocation
    calibration seed-only Student-t calibration (surrogate forecasts)
    evaluate    hypothesis verdicts (outcome criteria) and forecast metrics
    state       discovery state construction (aggregates only)
    audit       oracle-leakage audit of states and prompts
    ledger      structured memory carried between rounds
    planner     OpenRouter / stub / scripted (C0) planners
    prompts     frozen system prompt and user-message rendering
    runner      LLMExperimentRunner (ExperimentRunner subclass)
"""
