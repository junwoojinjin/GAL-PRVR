def get_configs(source_datasets):
    """Build the GAL config for a leave-one-out domain-generalization run.

    GAL is a multi-source model: training always uses >= 2 source domains
    (the held-out domain is the unseen target), so only the MSDG config path
    is supported here.
    """
    if len(source_datasets) < 2:
        raise ValueError(
            "GAL is a multi-source domain-generalization model and requires >= 2 "
            f"source domains (leave-one-out); got source_datasets={source_datasets}."
        )
    from Configs.msdg import get_msdg_cfg
    return get_msdg_cfg(source_datasets)
