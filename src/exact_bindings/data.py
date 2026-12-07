"""Predetermined, explicitly synthetic observations; no expert/user labels."""
import hashlib
import json
import pathlib
import numpy as np
from .learning import teacher_tables


SPLITS = {
    "train": dict(seed=23101, worlds=96, names=8, length=32),
    "development": dict(seed=23103, worlds=24, names=8, length=32),
    "held_same": dict(seed=23113, worlds=64, names=8, length=32),
    "held_long": dict(seed=23121, worlds=64, names=8, length=96),
    "held_wide": dict(seed=23139, worlds=64, names=24, length=96),
}


def generate(destination):
    destination = pathlib.Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    names_pool = np.random.default_rng(23100).permutation(65536).tolist()
    cursor = 0
    table = teacher_tables()
    truth = []
    manifests = {}
    for split, spec in SPLITS.items():
        rng = np.random.default_rng(spec["seed"])
        episodes = []
        for world in range(spec["worlds"]):
            count, length = spec["names"], spec["length"]
            names = names_pool[cursor:cursor + count]
            cursor += count
            first, second = [int(x) for x in rng.choice(count, 2, replace=False)]
            ids, observations, latent = [], [], []
            recent = list(range(count))
            control = 0
            for t in range(length):
                if t % 32 < count:
                    if t % 32 == 0:
                        sweep = rng.permutation(count).tolist()
                    x = sweep[t % 32]
                else:
                    rank = min(int(rng.geometric(.4)) - 1, count - 1)
                    x = recent[rank]
                recent.remove(x)
                recent.insert(0, x)
                eq = 1 if x == first else 2 if x == second else 0
                draw = int(rng.choice(4, p=table[eq, :, :, control].reshape(-1)))
                y, control = divmod(draw, 2)
                ids.append(x)
                observations.append(y)
                latent.append(control)
            episodes.append(dict(episode_id=f"{split}-{world}", names=names, ids=ids, y=observations))
            truth.append(dict(episode_id=f"{split}-{world}", first_role=first, second_role=second, controls=latent))
        encoded = json.dumps(episodes, separators=(",", ":")).encode()
        path = destination / (split + ".json")
        path.write_bytes(encoded)
        manifests[split] = dict(**spec, sha256=hashlib.sha256(encoded).hexdigest(), bytes=len(encoded))
    (destination / "teacher-truth.json").write_text(json.dumps(truth))
    (destination / "manifest.json").write_text(json.dumps(dict(splits=manifests,teacher_tables=table.tolist(),
        labels="Synthetic Bernoulli/control draws from a specified latent-role model; not expert-reviewed or real user data.",
        information_boundary="Student input files contain candidate names, query IDs and observations only. Latent assignments/controls are in a separate truth file unused by training.",
        unseen_names="Raw identifiers are disjoint across every episode and split; all16 bit positions are randomly represented during training.",
        model_class="Ordered distinct pair fixed per episode, two hidden controls, role-conditional joint transition/emission probabilities; no binding-policy learning or individual overwrite."), indent=2))
    return manifests


def load(destination, split):
    if split not in SPLITS:
        raise ValueError("unknown split")
    return json.loads((pathlib.Path(destination) / (split + ".json")).read_text())
