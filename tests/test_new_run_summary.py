import json

from lw_hesse.batch.summary import summarize_run


def test_summary_uses_full_triples_and_rethresholds_smooth_spectra(tmp_path):
    def add(name, variant, status, eig=None, d=2, m=1):
        p = m * (d + 1)
        folder = tmp_path / name / variant
        folder.mkdir(parents=True)
        row = {
            "parameter_count": p,
            "status": status,
            "rank": {"structural_zero": 0, "computed": p, "undefined_at_kink": None}[
                status
            ],
            "eigenvalues": eig,
        }
        state = {
            "iteration": 1,
            "methodology": {"profile": "configured"},
            "layer.2": {},
            "layer.1": {
                "weights": [[1] * d] * m,
                "bias": [0] * m,
                "hessian_compact": row,
            },
        }
        (folder / "1-data.json").write_text(json.dumps(state))

    add("Example", "no", "structural_zero")
    add("Example", "sure", "computed", [1.0, 0.0, 1e-14])
    add("Example", "huge", "computed", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], m=2)
    add("Incomplete", "no", "undefined_at_kink")
    (tmp_path / "Incomplete" / "sure").mkdir()
    result = summarize_run(tmp_path, step=1)
    assert result["complete_datasets"] == ["Example"]
    assert result["datasets"]["Example"]["sure"]["rank"] == 1
    assert result["comparisons"]["sure_vs_huge"]["rank"]["higher"] == 1
    assert result["comparisons"]["sure_vs_huge"]["rank_over_m"]["equal"] == 1
    inc = result["datasets"]["Incomplete"]
    assert [inc[v]["status"] for v in ("no", "sure", "huge")] == [
        "undefined_at_kink",
        "no_checkpoint",
        "no_model_directory",
    ]
    assert all(item["rank"] is None for item in inc.values())


def test_rank_threshold_equality_is_excluded(tmp_path):
    from lw_hesse.batch.summary import observation

    path = tmp_path / "measurement.json"
    state = {
        "iteration": 7,
        "methodology": {"profile": "configured"},
        "layer.2": {},
        "layer.1": {
            "weights": [[1, 1]],
            "bias": [0],
            "hessian_compact": {
                "parameter_count": 3,
                "status": "computed",
                "rank": 3,
                "eigenvalues": [0.5, -0.5, 1.0],
            },
        },
    }
    path.write_text(json.dumps(state))
    result = observation(path, 7, atol=0.5, rtol=0)
    assert (result["rank"], result["p"], result["m"]) == (1, 3, 1)
    assert result["rank_over_p"] == 1 / 3


def test_existing_measurement_profile_is_preserved(tmp_path):
    from lw_hesse.batch.summary import observation

    path = tmp_path / "existing.json"
    path.write_text(
        json.dumps(
            {
                "iteration": 1,
                "methodology": {"profile": "recorded-profile"},
                "layer.2": {},
                "layer.1": {
                    "weights": [[1]],
                    "bias": [0],
                    "hessian_compact": {
                        "parameter_count": 2,
                        "status": "structural_zero",
                        "rank": 0,
                    },
                },
            }
        )
    )
    assert observation(path, 1, atol=0, rtol=0)["profile"] == "recorded-profile"
