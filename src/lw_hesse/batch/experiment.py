"""Run the selected datasets and model variants in sequence."""

from .trainers import ClassificationTrainer, RegressionTrainer


def run_jobs(
    jobs,
    *,
    data_dir,
    output_dir,
    device="cpu",
    smoke=False,
    profile="configured",
    hessian="compact",
    dense_max_parameters=1024,
    class_policy="strict",
    adapt_output=False,
    regression_loss="paired",
):
    """Run (task type, dataset, variant) jobs in order, preparing one dataset at a time.

    Returns a list of one early-stop flag per model. Errors are not hidden;
    earlier completed jobs remain in output_dir. Use selection.select_jobs to
    validate names before invoking this function.
    """
    classes = {"classification": ClassificationTrainer, "regression": RegressionTrainer}
    result = []
    current_key = None
    trainer = None
    for kind, name, variant in jobs:
        key = kind, name
        if key != current_key:
            trainer = None
            trainer = classes[kind](
                dataset_name=name,
                batch_size=4,
                device=device,
                data_dir=data_dir,
                output_dir=output_dir,
                smoke=smoke,
                profile=profile,
                hessian=hessian,
                dense_max_parameters=dense_max_parameters,
                class_policy=class_policy,
                adapt_output=adapt_output,
                regression_loss=regression_loss,
            )
            current_key = key
        result.append(trainer._train_one_variant(variant))
    return result
