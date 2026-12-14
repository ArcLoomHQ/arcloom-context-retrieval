# arcloom-context-retrieval

为上下文管线提供可分别安装和按名称选择的关键词、余弦向量和混合检索实现。

**Python 3.9+** · [版本 0.1.4](pyproject.toml) · [源码](src/) · [ArcLoom 内核](https://github.com/ArcLoomHQ/arcloom) · [Apache-2.0](LICENSE)

## 安装

在 [ArcLoomHQ](https://github.com/ArcLoomHQ) 下检出以下依赖仓库，与本仓库放在同一级目录。安装命令包含下方示例和测试所需的本地组件。

[arcloom](https://github.com/ArcLoomHQ/arcloom)、[arcloom-context](https://github.com/ArcLoomHQ/arcloom-context)

激活虚拟环境，在本仓库根目录执行。

```shell
python -m pip install ../arcloom ../arcloom-context .
```

## 快速开始

只保留命中关键词的文档。将以下代码保存到临时目录下的 `demo.py`，用当前环境执行 `python demo.py`。

```python
from arcloom.contracts import Context, Task
from arcloom_context import ContextItem
from arcloom_context_retrieval import KeywordRetriever

items = (ContextItem("one", "退货政策", "document"), ContextItem("two", "物流", "document"))
print([x.key for x in KeywordRetriever()(Context(Task("q", "退货"), (), ()), items)])
```

预期输出

```text
['one']
```

## 使用说明

若底层权限可变化，创建索引时提供 `authorize(tenant, user, document, version)`。检索、重排前、按范围读取和模型调度前都核对来源。即使本地派生索引尚未更新，撤权后也不交付对应片段。

索引查询会检验当前租户和读者，重排仅接触可见片段。片段编号由 document、version 和 start 组成。原文更新后，旧版范围不能再从当前索引读取；需保留旧稿时另用受控产物库。

### 可更新的本地索引

`arcloom_context_retrieval.index.Index` 按租户、文档和版本更新内存中的文本片段。先按读取权限筛候选，再运行重排。删除后保留版本水位，拒绝旧版本重新写入。只在受信任的应用入口更新数据，调用方负责验证写入身份。

可选本地模型使用 `python -m pip install ".[local]"`。按 [Xenova 转换版](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781) 的说明准备 tokenizer.json 和 onnx/model_quantized.onnx，将两份文件放在同一模型目录。运行 `python examples/semantic.py 模型目录`。模型来源为 [BAAI 中文 BGE](https://huggingface.co/BAAI/bge-small-zh-v1.5)，本仓库不分发权重。本地 CPU 上三条合成查询分别命中 returns、shipping、password，不能据此推断业务准确率。

独立安装的 ArcLoom 上下文检索器。依赖 `arcloom-context>=0.1.1,<0.2`，宿主 API 1。适合验证检索顺序和小型语料上的效果差异。运行以下命令验证三个检索入口。

```shell
python examples/search.py
```

示例通过已安装包的入口依次加载 `keyword`、`vector`、`hybrid`。三次都只保留 `returns`。把示例里的租户改成没有资料的名称，断言会失败。先检查权限过滤结果，再调检索阈值。

| 名称 | 评分 | 含义 |
| --- | --- | --- |
| keyword | 命中的不同查询词数 / 查询词数 | 中文连续双字，英文按单词，保留订单号中的连字符 |
| vector | 非负余弦相似度 | 默认将 1 到 3 个连续字符哈希到 512 维，适合离线跑通和复测。没有语义模型权重 |
| hybrid | `weight * vector + (1 - weight) * keyword` | 默认等权，可在 0 到 1 之间调节 |

传入 `Use("hybrid", {"k": 3, "weight": 0.7, "min_score": 0.25})`。先筛掉零分及低于阈值的候选，按分数取前 k 项，同分优先较早项。选中后提升优先级并维持原始顺序。检索仅针对 `document`、`retrieved`、`artifact` 的可选条目，可用 `sources` 调整。必需条目和其他来源不参与筛选。

### 接入自己的向量

```python
from arcloom.contracts import Context, Task
from arcloom_context import ContextItem
from arcloom_context_retrieval import VectorRetriever

vectors = {"退货": [1, 0], "退款": [2, 0], "物流": [0, 1]}
retrieve = VectorRetriever(k=1, embed=vectors.__getitem__)
items = (ContextItem("a", "退款", "document"), ContextItem("b", "物流", "document"))
assert retrieve(Context(Task("test", "退货"), (), ()), items)[0].key == "a"
```

这里的二维向量为手工测试数据。将 `embed` 换成接收字符串并返回等长有限数值序列的函数即可接入自己的模型。每次调用会对查询与每份候选计算向量，复杂度随候选数线性增加。远程向量服务会收到允许的文本，务必在检索前过滤，成本和超时由调用方管理。大量文档可在提供者中先按访问范围缩小集合。

### 开发自己的包

参照 [入口声明](pyproject.toml)、[实现](src/arcloom_context_retrieval/__init__.py) 与 [替换测试](tests/test_retrieval.py)。保留一个实现类即可，给自己的发行包、模块、入口取新名字，入口指向 `ContextPlugin("retriever", "你的入口名", "1", 你的类)`。在独立环境安装后用 `ContextPipeline(retriever="你的入口名", ...)` 验收。选择同组同名的多个包会明确报错。

设置共享配额时，按 `("embedding", 编码器名称)` 登记每次向量计算的固定费用。编码器没有 `name` 时使用类名。本地免费编码器显式登记零费用，离线建库在运行控制之外。

## 测试与验证

在仓库根目录运行[测试用例](tests/)。

```shell
python -m unittest discover -s tests -v
```

上面的快速示例和回归测试不需要远程模型凭据。提交问题时请附上 Python 版本、最小输入和预期结果，并删去本地凭据与用户数据。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)，SPDX 标识为 `Apache-2.0`。
