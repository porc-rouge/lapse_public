"""Label validation for the optional reorganized Juliet adapter."""


def project_metadata(project: str) -> dict:
    if not isinstance(project, str):
        raise ValueError("Juliet project must be a string ending in _good or _bad")
    lowered = project.lower()
    if lowered.endswith("_bad"):
        target, pair, side = 1, project[:-4], "bad"
    elif lowered.endswith("_good"):
        target, pair, side = 0, project[:-5], "good"
    else:
        raise ValueError(
            f"Unknown Juliet project label for {project!r}; expected a reorganized "
            "_good/_bad directory. For other datasets provide explicit target_project "
            "and pair_id in the prepared JSONL input."
        )
    if not pair:
        raise ValueError("Juliet project suffix must follow a nonempty pair identity")
    return {"target": target, "target_project": target, "pair_id": pair, "side": side}
