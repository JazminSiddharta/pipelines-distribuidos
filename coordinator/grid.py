from itertools import product


def expand_configs(base_config: dict, grid_search: bool, grid: dict | None = None) -> list[dict]:
    if not grid_search or not grid:
        return [dict(base_config)]

    keys = list(grid.keys())
    values_lists = [grid[k] for k in keys]

    configs = []
    for combo in product(*values_lists):
        cfg = dict(base_config)
        cfg.update(zip(keys, combo))
        configs.append(cfg)
    return configs
