# Olive 代码学习教程

这份教程以本目录实际执行过的命令为例：

```bash
olive optimize \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --precision int4 \
  --output_path models/qwen
```

目标是理解 Olive 的运行方式和阅读代码的起点，而不是把 Olive 当成一个黑盒命令。

## 1. Olive 是什么

Olive 是一个**模型优化工作流编排器**。它不自己实现所有模型格式、量化算法和推理后端；它把这些能力组织成一串可配置的 `pass`，并管理：

1. 输入模型的加载（Hugging Face、PyTorch、ONNX 等）。
2. 每个 pass 的配置、依赖、顺序和中间产物缓存。
3. 目标硬件与执行提供者（CPU、CUDA、QNN、OpenVINO 等）。
4. 可选的评测、搜索和最终模型导出。

可以把一次运行抽象为：

```text
ModelHandler(input model)
  -> Pass A -> ModelHandler(intermediate model)
  -> Pass B -> ModelHandler(final model)
  -> output_dir
```

`ModelHandler` 是 Olive 对模型文件的统一描述，不等于模型权重本身。它知道模型在哪里、模型类型是什么、怎样加载，以及关联的 tokenizer/config 等文件。

## 2. 从命令行到工作流配置

### 入口

先阅读 [olive/cli/optimize.py](olive/cli/optimize.py)。`OptimizeCommand` 定义了 `olive optimize` 的参数，并把简短 CLI 参数翻译成完整 workflow 配置。

关键方法：

```python
def _get_run_config(self, tempdir: str) -> dict[str, Any]:
    config = deepcopy(TEMPLATE)
    config["input_model"] = get_input_model_config(self.args)
    config["passes"] = self._build_passes_config()
    self._add_data_config(config)
    self._update_system_config(config)
    return config
```

也就是说，`olive optimize` 是一个方便的“配置生成器”。更底层的 Olive API 实际运行的是一个 JSON/YAML workflow。

### 你的命令生成的配置

运行后，Olive 把真实配置保存到：

```text
.olive-cache/default_workflow/olive_config.json
```

其中最重要的部分是：

```json
{
  "input_model": {
    "type": "hfmodel",
    "config": {"model_path": "Qwen/Qwen2.5-0.5B-Instruct"}
  },
  "passes": {
    "gptq": [{"type": "gptq", "config": {"bits": 4, "sym": true}}],
    "model_builder": [{
      "type": "modelbuilder",
      "config": {
        "precision": "int4",
        "int4_block_size": 32,
        "int4_accuracy_level": 4,
        "int4_op_types_to_quantize": ["MatMul", "Gather"]
      }
    }]
  }
}
```

这个文件是理解“这一次到底跑了什么”的首选证据。不要只根据 README 推断，因为不同参数、模型类型、EP 会生成不同的 pass 链。

## 3. 一个 pass 到底是什么

`pass` 是一次模型变换。基础接口在 [olive/passes/olive_pass.py](olive/passes/olive_pass.py)：

```python
class Pass(ABC):
    def run(self, model: OliveModelHandler, output_model_path: str) -> OliveModelHandler:
        if not self._initialized:
            self._initialize()
        self._run_for_config(model, self.config, output_model_path)
        # 返回描述新产物位置和类型的 ModelHandler
```

一个 pass 必须回答四个问题：

1. 接受哪一种模型，如 `HfModelHandler` 或 `ONNXModelHandler`。
2. 要哪些配置项，例如 `bits`、`group_size`。
3. 如何把输入模型变成输出模型。
4. 输出模型在哪里，以及输出模型是什么类型。

所有非抽象的 `Pass` 子类会经由 `__init_subclass__` 自动注册到 `Pass.registry`。所以 workflow 的 `"type": "gptq"` 能找到 `Gptq` 类，而不必手写一张 if/else 映射表。

## 4. 你的 Qwen INT4 工作流

### Pass 1：GPTQ

源码：[olive/passes/pytorch/gptq.py](olive/passes/pytorch/gptq.py)。

实际缓存配置在：

```text
.olive-cache/default_workflow/runs/7a30fd35/run.json
```

包含：

```json
{"bits": 4, "group_size": 128, "sym": true, "damp_percent": 0.01}
```

GPTQ 是一种**权重量化**方法。它用少量校准输入统计每个线性层输入的二阶信息（代码中为 Hessian 近似 `H`），然后逐列量化权重，并把量化误差传播到尚未处理的列。核心位置：

```python
# olive/passes/pytorch/gptq.py
H = module.quant_info.data["H"]
W = module.weight.data.clone().float().to(H.device)
...
q = quantizer.fake_quantize(w.unsqueeze(1), active_scale, active_zp)
err1 = (w - q) / d
W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
```

这里的重点不是“把每个数直接截断成 4 bit”，而是利用校准数据选择 scale/zero point，并补偿已经发生的量化误差。

该 pass 的中间输出是：

```text
.olive-cache/default_workflow/runs/7a30fd35/models/model.safetensors
```

它仍是 Hugging Face/PyTorch 生态中的中间模型，不是最终 ONNX 文件。

### Pass 2：ModelBuilder

源码：[olive/passes/onnx/model_builder.py](olive/passes/onnx/model_builder.py)。

ModelBuilder 只接受 Hugging Face 模型，并调用 `onnxruntime-genai`：

```python
from onnxruntime_genai.models.builder import create_model

create_model(
    model_name=model_path,
    input_path=input_path,
    output_dir=str(output_model_filepath.parent),
    precision=precision,
    execution_provider=target_execution_provider,
    **extra_args,
)
```

因此，真正负责生成生成式 ONNX 图、KV cache 接口和 GenAI 元数据的是 `onnxruntime-genai`；Olive 的职责是准备输入、传递参数、缓存和接收输出。

此 pass 的缓存记录在：

```text
.olive-cache/default_workflow/runs/3f5cd6c5/run.json
```

它会以 `precision=int4`、`block_size=32` 对指定 ONNX 算子（这里是 `MatMul`、`Gather`）生成 INT4 表示。注意：GPTQ 和 ModelBuilder 都与 INT4 有关，前者优化 PyTorch 权重，后者构建目标 ONNX GenAI 包并应用其 ONNX 侧的 INT4 配置。精确的最终图结构应以 `model.onnx` 为准，不应仅从文件名推断。

## 5. 引擎如何运行这些 pass

工作流入口在 [olive/workflows/run/run.py](olive/workflows/run/run.py)。主流程是：

```python
run_config = RunConfig.parse_file_or_obj(run_config)
engine = run_config.engine.create_engine(package_config, workflow_id)
engine.set_input_passes_configs(run_config.passes)
return engine.run(run_config.input_model, accelerator_spec, ...)
```

引擎负责按照 workflow 中 pass 的顺序运行、给每个输出分配缓存 ID、复用已有缓存，并把最后一个模型复制/导出到 `output_dir`。

你的链路可写成：

```text
Qwen HF checkpoint
  | HfModelHandler
  v
Gptq pass
  | .olive-cache/.../runs/7a30fd35/models/model.safetensors
  v
ModelBuilder pass (onnxruntime-genai)
  | .olive-cache/.../runs/3f5cd6c5/models/model.onnx + model.onnx.data
  v
models/qwen/  (最终导出包)
```

## 6. 最终目录每个文件的作用

你的最终输出在 `models/qwen/`：

| 文件 | 用途 |
| --- | --- |
| `model.onnx` | 推理计算图：输入、算子、节点连接、输出定义。 |
| `model.onnx.data` | 外部权重数据。ONNX 图很大时常将张量独立存放。必须和 `model.onnx` 放在一起。 |
| `genai_config.json` | `onnxruntime-genai` 的生成式模型配置，例如输入/输出、KV cache、搜索配置。 |
| `config.json` | Hugging Face 模型架构配置。 |
| `tokenizer.json`、`tokenizer_config.json` | 把文本转换为 token ID，以及反向解码。 |
| `chat_template.jinja` | 把 `messages`（system/user/assistant）渲染为 Qwen 可理解的 prompt。 |
| `generation_config.json` | 生成时的默认参数。 |

`model.onnx` 和 `model.onnx.data` 合在一起才是模型；不能只复制前者。

## 7. 如何查看每一步，而不是只看最终结果

```bash
cd ~/nxp/Olive

# 本次 workflow 的完整配置
cat .olive-cache/default_workflow/olive_config.json

# 每个 pass 的实际展开参数
cat .olive-cache/default_workflow/runs/7a30fd35/run.json
cat .olive-cache/default_workflow/runs/3f5cd6c5/run.json

# 比较中间和最终文件大小
du -sh .olive-cache/default_workflow/runs/7a30fd35/models
du -sh .olive-cache/default_workflow/runs/3f5cd6c5/models
du -sh models/qwen
```

要重新执行并观察配置，最好在输出路径和缓存路径上使用新的目录，避免缓存命中掩盖某个 pass：

```bash
olive optimize \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --precision int4 \
  --output_path models/qwen-int4-rebuild \
  --log_level 1
```

不要删除已有 `.olive-cache` 来“强制重跑”，除非你确认其中没有还需要的实验记录。

## 8. 自定义工作流时从哪里开始

当 CLI 参数不够用时，写一个 workflow JSON/YAML，然后使用：

```bash
olive run --config my_workflow.json
```

建议阅读顺序：

1. [olive/cli/optimize.py](olive/cli/optimize.py)：学习 CLI 如何选择 pass。
2. [olive/workflows/run/run.py](olive/workflows/run/run.py)：学习配置如何变成 Engine。
3. [olive/passes/olive_pass.py](olive/passes/olive_pass.py)：学习 pass 的公共协议。
4. [olive/passes/pytorch/gptq.py](olive/passes/pytorch/gptq.py)：学习一个 PyTorch 量化 pass。
5. [olive/passes/onnx/model_builder.py](olive/passes/onnx/model_builder.py)：学习导出到 ONNX Runtime GenAI 的 pass。
6. [docs/source/how-to/configure-workflows/build-workflow.md](docs/source/how-to/configure-workflows/build-workflow.md)：再查配置字段的官方说明。

最有效的学习方式是每次只改一个配置，例如 `--block_size 64`，然后对比新的 `olive_config.json`、每个 `run.json`、模型体积、延迟和 EvalScope 分数。不要把“文件变小”直接当成优化成功；最终需要同时看质量、延迟、吞吐和内存。
