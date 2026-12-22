"""evalclient.py -- co_eval.Evaluator bound to the surrogate's own Modal app."""
from __future__ import annotations

from surrogate3d import paths as P
from co_eval import Evaluator as _Evaluator, pack, unpack   # noqa: F401


class Evaluator(_Evaluator):
    def __init__(self, local=False, near_kfac=4.0, verbose=True, app=P.MODAL_APP):
        super().__init__(local=True, near_kfac=near_kfac, verbose=verbose)   # avoid binding codesign-bem
        self.local = local
        if not local:
            import modal
            self.fn = modal.Function.from_name(app, 'solve_joint')
