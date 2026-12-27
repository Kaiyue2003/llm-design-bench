"""Reviewed built-in roster for the integrated LLM-DM workflow.

The roster is not a training budget or a frozen plan. Custom registered methods
can also use the protocol.
"""

DOUBLE_METHODS = frozenset({"bo_qei", "ga_on_gp", "bdi"})

FORMAL_METHOD_IDS = (
    "best_logged",
    "random_search",
    "sobol",
    "offline_mlp",
    "standard_ga",
    "coms",
    "bdi",
    "ga_on_gp",
    "bo_qei",
    "cma_es",
    "reinforce",
    "mc_dropout",
    "roma",
    "ict",
    "tri_mentoring",
    "ltr",
    "match_opt",
    "pgs",
    "cbas",
    "mins",
    "ddom",
    "gabo",
    "gtg",
    "rgd",
    "bonet",
    "demo",
    "root",
    "spade",
)
