"""Sequential validation search followed by independent measurement runs."""

import csv
import io

from .identity import check_space, code_hashes, runtime_versions
from .protocol import sha
from .scores import FIELDS, canonical, replay
from .selection import decision, next_stage
from .tables import build, planned_keys


class _SearchJournal:
    """Append completed validations in execution order, enforcing the study budget."""

    def __init__(self, stream, identity, budget):
        self.stream = stream
        self.writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        self.identity_sha = sha(canonical(identity))
        self.remaining = budget
        self.writer.writeheader()
        stream.flush()

    def reserve_attempt(self):
        if self.remaining <= 0:
            raise ValueError("search training budget exceeded")
        self.remaining -= 1

    def record(self, task, stage, width, seed, metric, score):
        self.writer.writerow(
            dict(
                task=task,
                stage=stage,
                width=width,
                seed=seed,
                metric=metric,
                validation_score=score,
                identity_sha256=self.identity_sha,
            )
        )
        self.stream.flush()


def _search_task(p, output, task, journal):
    from .training import train

    metric = p.spec["tasks"][task]["metric"]
    scores = {}
    while True:
        stage, widths = next_stage(p, task, scores)
        if stage == "complete":
            return decision(p, task, scores)

        for width in widths:
            for seed in p.spec["search_seeds"]:
                check_space(p, output)
                journal.reserve_attempt()

                score = train(p, task, width, seed)
                scores[width, seed] = score
                journal.record(task, stage, width, seed, metric, score)


def run_search(p, output):
    identity = {
        "kind": "fresh_sequential",
        "config_sha256": sha(p.raw),
        "runtime": runtime_versions(p),
        "code_sha256": code_hashes(),
    }
    choices = {}
    budget = p.spec["resources"]["max_trainings"] - 18

    with (output / "width-selection.csv").open("x", newline="") as stream:
        journal = _SearchJournal(stream, identity, budget)
        for task in sorted(p.spec["tasks"]):
            choices[task] = _search_task(p, output, task, journal)

    result = {
        "identity": identity,
        "scores_sha256": sha((output / "width-selection.csv").read_bytes()),
        "choices": choices,
    }
    if replay(p, (output / "width-selection.csv").read_bytes(), identity) != result:
        raise ValueError("fresh choice failed replay")

    return result


def run_measurements(p, choice, choice_sha256, output):
    from .training import train
    from .probes import snapshot

    states = {}
    folder = output / "probes"
    folder.mkdir()

    for task, role, width, seed in planned_keys(p, choice):
        check_space(p, output)

        def save(step, model, data):
            raw = snapshot(p, task, width, model, data)
            key = task, role, width, seed, step
            states[key] = raw
            (folder / ("%s-%s-w%d-s%d-step%d.npz" % key)).write_bytes(raw)

        train(p, task, width, seed, on_state=save)

    _write_measurements(p, choice, states, choice_sha256, output, folder)


def _write_measurements(p, choice, states, choice_sha256, output, folder):
    _, manifest, table = build(p, choice, states, choice_sha256)
    (folder / "manifest.csv").write_bytes(manifest)
    (output / "width-controls.csv").write_bytes(table)
    check_space(p, output)

    (output / "receipt.json").write_bytes(
        canonical(
            {
                "kind": "fresh_sequential",
                "choice_sha256": choice_sha256,
                "manifest_sha256": sha(manifest),
                "controls_sha256": sha(table),
                "states": len(states),
                "observations": len(list(csv.DictReader(io.StringIO(table.decode())))),
            }
        )
    )


def run_fresh(p, output):
    if sha(p.raw) != "23abd157304289e632fdf0782d75b691b6a8b2fb07f8d7461e2d481973317d55":
        raise ValueError("not the frozen scientific protocol")
    runtime_versions(p)
    output.mkdir(parents=True, exist_ok=False)

    choice = run_search(p, output)
    raw = canonical(choice)
    (output / "width-choice.json").write_bytes(raw)

    run_measurements(p, choice, sha(raw), output)
