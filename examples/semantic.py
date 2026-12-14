import sys

from arcloom_context_retrieval.index import Index, LocalEncoder

index = Index(LocalEncoder(sys.argv[1]))
for name, text in [("returns", "商品未拆封可以在三十天内办理退款。"),
                   ("shipping", "包裹已经出库，预计明天到达。"),
                   ("password", "忘记密码请使用邮箱找回账户。")]:
    index.put("lab", name, 1, text, ["alice"])
for question in ("不想要买来的东西，如何退钱？", "快递什么时候送到？", "无法登录怎么办？"):
    best = index.search("lab", "alice", question, k=1)[0]
    print(best.metadata["document"], round(best.metadata["relevance"], 4))
index.delete("lab", "returns", 1)
assert not any(hit.metadata["document"] == "returns"
               for hit in index.search("lab", "alice", "退款"))
assert not index.search("lab", "bob", "快递")
