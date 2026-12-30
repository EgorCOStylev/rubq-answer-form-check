"""Compatibility entry point; implementation lives in the package."""
from rubq_answer_form_check.pipeline.run_gpu import main


if __name__ == "__main__":
    raise SystemExit(main())
