# Agent workflow

## Branch safety

- Always use the branch named in the latest Arena branch note. Do not switch, rename, or create a branch.
- Never push to a branch other than that current Arena branch.
- Keep downloaded datasets, caches, and run checkpoints out of Git; use the existing `data/` and `runs/` ignore rules.

## Required loop for each completed pass

The repository owner requested a pull request and merge after every **complete, independently reviewable pass** (not after half-finished edits):

1. Run the relevant tests and inspect `git diff --check`, `git status`, and the final diff. Record model/data provenance and meaningful evaluation metrics.
2. Commit the finished pass on the current Arena branch and push only that branch.
3. Open a PR from the current branch to `main` with `gh pr create`; do not make a PR from another branch.
4. Wait for required checks/review to pass. Then merge that explicit PR number using `gh pr merge <number> --merge` (or the repository's requested merge strategy). Never use `--auto`.
5. If a check fails, the PR conflicts, or GitHub authentication needs attention, stop and report the blocker instead of forcing a merge.

Do not create a PR for an incomplete training run. A model experiment that regresses held-out metrics must be documented, but must not replace the serving checkpoint.

## Model and personalization

- The serving model is the exported NumPy LSTM in `fontgen/model/`; update it only after held-out validation supports the change.
- Preserve writer-disjoint train/validation/test splits. Never tune against the test writers.
- User personalization is currently reference-conditioned: accept labelled stroke samples or a line image with its exact transcript, compute a versioned style profile, and keep raw user samples out of persistent server storage.
- The iOS code is a client for the Python API, not a native offline inference engine. Keep that distinction explicit until native inference is implemented and tested.
- Maintain dataset/code attribution, document image-vectorization limits, and add regression tests for API and style-profile changes.
