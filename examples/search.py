from arcloom.contracts import Context, Task
from arcloom_context import ContextPipeline, Use


records = [
    {"key": "returns", "content": "退货期限 30 天", "metadata": {"tenant_id": "lab"}},
    {"key": "private", "content": "退货期限 90 天", "metadata": {"tenant_id": "other"}},
    {"key": "shipping", "content": "物流", "metadata": {"tenant_id": "lab"}},
]
view = Context(Task("example", "退货期限"), (), ())
for method in ("keyword", "vector", "hybrid"):
    with ContextPipeline(
        limit=1200, reserve_output=120, providers=[Use("documents", {"records": records})],
        filters=[Use("permissions", {"tenant_id": "lab"})], retriever=Use(method, {"k": 1}),
    ) as pipeline:
        plan = pipeline.prepare(view, model=object(), run_id="r")
        assert plan.context.references == {"returns": "退货期限 30 天"}
        print(method, list(plan.context.references))
